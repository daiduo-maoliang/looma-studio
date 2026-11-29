"""Offline, bounded local HTTP transport for Looma Studio’s four workspaces."""
from __future__ import annotations

import binascii
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
from importlib import import_module
import json
from pathlib import Path
import re
import threading
import time
import uuid

import cv2
import numpy as np

import xiyuan_mvp
from .errors import RegistrationError
from .builtin_demos import DEMOS, load_demo_pair
from . import web_settings
from .interactive_seam import UserBrushConstraints, prepare_brush_cache, stitch_with_user_brushes
from .web_codec import decode_b64 as _decode, encode_b64 as _encode
from .web_finish import finish_pair, gpano_crop, validated_finish
from .project_io import (
    MASK_NAMES, MAX_ARCHIVE_BYTES, MAX_IMAGE_BYTES, LoomaProject, _json, decode_image,
    load_looma_project, png_bytes, save_looma_project, validated_parameters,
)

MAX_BODY_BYTES = 68 << 20
SESSION_TTL_SECONDS = 1800
MAX_SESSIONS = 4
MAX_PATH_SAMPLES = 65536
WORKFLOWS = {"/api/auto-pro", "/api/multi-stitch", "/api/mosaic-2d", "/api/video-pano", "/api/audit"}
PAIR_ROUTES = {"/api/stitch", "/api/seam-brush", "/api/project/save", "/api/project/load",
               "/api/postprocess"}
ARTIFACT_ROUTE = re.compile(r"/api/(viewer|audit-cert|download)/([0-9a-f]{32})")
MAX_ARTIFACT_BYTES = 80 << 20
MAX_ARTIFACT_JOBS = 16


class ApiError(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message


def _png(array):
    return _encode(png_bytes(array))


def _fields(payload, required, optional=()):
    if not set(required) <= payload.keys() <= set(required) | set(optional):
        raise ApiError(400, "Missing or unsupported request fields")


@dataclass
class _Session:
    project: LoomaProject
    cache: object
    result: object
    before: str
    overlap: str
    identifier: str = field(default_factory=lambda: uuid.uuid4().hex)
    lock: threading.RLock = field(default_factory=threading.RLock)
    last_access: float = field(default_factory=time.monotonic)
    finished: np.ndarray | None = None
    finish_metrics: dict = field(default_factory=dict)

    @classmethod
    def start(cls, left, right, params, originals, saved=None):
        cache = prepare_brush_cache(left, right, registration=saved.registration if saved else None, **params)
        auto = stitch_with_user_brushes(cache)
        before = _png(auto.stitched_bgr)
        blend = auto.stitched_bgr.copy()
        both = (cache.mask_a != 0) & (cache.mask_b != 0)
        blend[both] = cv2.addWeighted(cache.canvas_a, .5, cache.canvas_b, .5, 0)[both]
        if saved is None:
            project = LoomaProject(left, right, cache.registration, parameters=params, source_bytes=originals)
            result = auto
        else:
            project = saved
            # Replay skips feature matching. Keep its historical observations
            # rather than dropping them on the next save. Never reflect arbitrary
            # user-supplied metadata fields through the response.
            for key in ("raw_keypoints_a", "raw_keypoints_b", "good_matches", "inliers",
                        "warp_inliers", "secondary_plane_inliers"):
                value = saved.metrics.get(key)
                if type(value) is int and value >= 0:
                    cache.metrics[key] = value
            ratio = saved.metrics.get("inlier_ratio")
            if type(ratio) in (int, float) and 0 <= ratio <= 1:
                cache.metrics["inlier_ratio"] = ratio
            if saved.metrics.get("feature_method") in ("SIFT", "ORB"):
                cache.metrics["feature_method"] = saved.metrics["feature_method"]
            result = stitch_with_user_brushes(cache, project.constraints)
        obj = cls(project, cache, result, before, _png(blend))
        recipe = project.finish
        obj.update(project.constraints, result)
        if recipe:
            obj.finish(recipe)
        return obj

    def update(self, brushes, result):
        # Hard ownership islands can have an arbitrarily intricate boundary.
        # Reject before converting to nested Python lists or mutating a live
        # session, not after building a potentially enormous JSON response.
        if max(len(result.old_path), len(result.new_path)) > MAX_PATH_SAMPLES:
            raise ApiError(400, "Boundary exceeds 65536 samples; simplify the brush mask")
        self.result = result
        self.project.constraints = brushes
        self.project.metrics = {**self.cache.metrics, **result.metrics}
        self.project.preview_bgr = result.stitched_bgr
        self.project.finish = {}
        self.finished, self.finish_metrics = None, {}

    def finish(self, recipe):
        # Always start from the last seam render, never from a previous grade.
        self.finished, self.finish_metrics = finish_pair(self.result.stitched_bgr, recipe)
        self.project.preview_bgr = self.finished
        self.project.finish = recipe

    def response(self):
        masks = {}
        empty = None
        for key in MASK_NAMES:
            arr = getattr(self.project.constraints, key + "_mask")
            if arr is None:
                if empty is None:
                    empty = _png(np.zeros(self.cache.mask_a.shape, np.uint8))
                masks[key] = empty
            else:
                masks[key] = _png(arr)
        finish = (dict(finished_b64=_png(self.finished), finish_metrics=self.finish_metrics)
                  if self.finished is not None else {})
        return dict(session_id=self.identifier, stitched_b64=_png(self.result.stitched_bgr),
                    before_b64=self.before, overlap_b64=self.overlap, masks=masks,
                    old_path=self.result.old_path.tolist(), new_path=self.result.new_path.tolist(),
                    metrics=self.project.metrics, parameters=self.project.parameters, **finish)


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, max_body_bytes):
        self.max_body_bytes = max_body_bytes
        # Probe once at startup; health polling never runs a render or loads models.
        self.modules = {}
        for name in ("pipeline", "local_flow_align", "smart_auto_pro", "sdxl_inpainting", "offline_sdxl_outpaint_v2",
                     "pano_quality_audit", "dynamic_ghost_cleaner", "layered_parallax", "video_panorama",
                     "hdr_exposure_fusion", "spherical_pano", "perf_engine", "seam_detail_enhancer",
                     "interactive_seam", "project_io", "lens_undistort", "extreme_matching",
                     "mosaic_2d", "upright_geometry", "smart_eraser", "pano_postprocess"):
            try:
                import_module("." + name, __package__)
            except (ImportError, OSError):
                self.modules[name] = False
            else:
                self.modules[name] = True
        self.modules["web_studio"] = Path(__file__).with_name("web_studio.html").is_file()
        self.sessions = OrderedDict()
        # Immutable encoded objects, not mutable arrays or client-chosen paths.
        self.artifacts = OrderedDict()
        self.artifact_bytes = 0
        self.cache_lock = threading.Lock()
        # Bound concurrent JSON/base64 decodes, CV allocations and archive reads.
        self.jobs = threading.BoundedSemaphore(2)
        self.connections = threading.BoundedSemaphore(24)
        super().__init__(address, StudioHandler)

    def process_request(self, request, client_address):
        # Idle clients waiting to send headers cannot spawn unlimited threads.
        if not self.connections.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()

    def prune(self):
        cutoff = time.monotonic() - SESSION_TTL_SECONDS
        while self.sessions and next(iter(self.sessions.values())).last_access < cutoff:
            self.sessions.popitem(last=False)
        while self.artifacts and next(iter(self.artifacts.values()))[0] < cutoff:
            self.drop_artifact()

    def drop_artifact(self):
        _, (_, _, size) = self.artifacts.popitem(last=False)
        self.artifact_bytes -= size

    def publish(self, assets):
        size = sum(len(v) for v in assets.values())
        if size > MAX_ARTIFACT_BYTES:
            raise ApiError(400, "Result exceeds Studio storage limit")
        identifier = uuid.uuid4().hex
        with self.cache_lock:
            self.prune()
            while (len(self.artifacts) >= MAX_ARTIFACT_JOBS
                   or self.artifact_bytes + size > MAX_ARTIFACT_BYTES):
                self.drop_artifact()
            self.artifacts[identifier] = (time.monotonic(), assets, size)
            self.artifact_bytes += size
        return identifier

    def artifact(self, sid, kind):
        if not isinstance(sid, str) or not re.fullmatch(r"[0-9a-f]{32}", sid):
            raise ApiError(404, "Unknown or expired result")
        with self.cache_lock:
            self.prune()
            entry = self.artifacts.get(sid)
            if entry is None or kind not in entry[1]:
                raise ApiError(404, "Unknown or expired result")
            _, assets, size = entry
            self.artifacts[sid] = (time.monotonic(), assets, size)
            self.artifacts.move_to_end(sid)
            return assets[kind]

    def audit_source(self, sid):
        try:
            s = self.lookup(sid)
        except ApiError:
            data = self.artifact(sid, "download")
            return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        with s.lock:
            # Recut/finish atomically replaces, never mutates, this raster.
            return s.finished if s.finished is not None else s.result.stitched_bgr

    def add(self, s):
        with self.cache_lock:
            self.prune()
            while len(self.sessions) >= MAX_SESSIONS:
                self.sessions.popitem(last=False)
            self.sessions[s.identifier] = s

    def lookup(self, sid):
        if not isinstance(sid, str) or len(sid) != 32:
            raise ApiError(404, "Unknown or expired session")
        with self.cache_lock:
            self.prune()
            s = self.sessions.get(sid)
            if s is None:
                raise ApiError(404, "Unknown or expired session")
            s.last_access = time.monotonic()
            self.sessions.move_to_end(sid)
            return s

    def server_close(self):
        super().server_close()
        with self.cache_lock:
            self.sessions.clear()
            self.artifacts.clear()
            self.artifact_bytes = 0


class StudioHandler(BaseHTTPRequestHandler):
    server_version = "LoomaStudio"
    sys_version = ""
    timeout = 20

    def log_message(self, format, *args):
        # No request targets, upload contents, project data or tokens in logs.
        pass

    def send_error(self, code, message=None, explain=None):
        # The stdlib default echoes malformed request lines to the client.
        self.close_connection = True
        self._reply(code, {"error": "Invalid HTTP request or unsupported method"})

    def _reply(self, status, body, content_type="application/json; charset=utf-8", *,
               frame=False, filename=None):
        if isinstance(body, dict):
            body = json.dumps(body, allow_nan=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "SAMEORIGIN" if frame else "DENY")
        if filename:
            self.send_header("Content-Disposition", f'inline; filename="{filename}"')
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                         "img-src 'self' blob: data:; connect-src 'self'; frame-src 'self'; "
                         "base-uri 'none'; form-action 'none'; frame-ancestors " +
                         ("'self'" if frame else "'none'"))
        self.end_headers()
        self.wfile.write(body)

    def _check_origin(self):
        # Accept the actual listener IP, not arbitrary Host names that resolve
        # to it (DNS rebinding). A browser POST must be same-origin.
        host = self.headers.get("Host", "").lower()
        ip, port = self.connection.getsockname()[:2]
        names = {ip}
        if ip.startswith("127."):
            names.add("localhost")
        allowed = {f"{name}:{port}" for name in names}
        if port == 80:
            allowed |= names
        if len(self.headers.get_all("Host", [])) != 1 or host not in allowed:
            raise ApiError(403, "Invalid HTTP host")
        origins = self.headers.get_all("Origin", [])
        if origins and origins != ["http://" + host]:
            raise ApiError(403, "Cross-origin access is not allowed")

    def do_GET(self):
        try:
            self._check_origin()
            if self.path == "/":
                self._reply(200, Path(__file__).with_name("web_studio.html").read_bytes(),
                            "text/html; charset=utf-8")
            elif self.path == "/api/demos":
                self._reply(200, {"demos": [asdict(item) for item in DEMOS]})
            elif self.path == "/api/export-preference":
                fmt = "PNG"
                if web_settings.trusted_local_request(self, write=False):
                    fmt = web_settings.engine_settings.preferences()["export_format"]
                self._reply(200, {"export_format": fmt})
            elif self.path == web_settings.ROOT:
                if not web_settings.trusted_local_request(self, write=False):
                    raise ApiError(403, "仅在本机回环地址开放设置。")
                self._reply(200, web_settings.public_snapshot(web_settings.engine_settings.snapshot()))
            elif self.path == "/api/health":
                with self.server.cache_lock:
                    self.server.prune()
                    count = len(self.server.sessions)
                ready = all(self.server.modules.values())
                self._reply(200 if ready else 503, dict(brand="Looma Studio", version=xiyuan_mvp.__version__, active_sessions=count,
                            studio_version="3.0", status="ok" if ready else "degraded", modules=self.server.modules))
            elif match := ARTIFACT_ROUTE.fullmatch(self.path):
                kind, sid = match.groups()
                data = self.server.artifact(sid, kind)
                mime, name = {"viewer": ("text/html; charset=utf-8", "viewer.html"),
                              "audit-cert": ("text/html; charset=utf-8", "quality-certificate.html"),
                              "download": ("image/png", "looma-panorama.png")}[kind]
                self._reply(200, data, mime, frame=kind == "viewer", filename=name)
            elif self.path == "/favicon.ico":
                self._reply(204, b"", "image/x-icon")
            else:
                raise ApiError(404, "Unknown route")
        except ApiError as exc:
            self._reply(exc.status, {"error": exc.message})
        except (ConnectionError, TimeoutError):
            pass
        except Exception:
            self._reply(500, {"error": "无法读取本机工作台信息。"})

    def _payload(self):
        if self.headers.get("Transfer-Encoding") is not None:
            raise ApiError(400, "Chunked request bodies are unsupported")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal() or len(lengths[0]) > 15:
            raise ApiError(400, "A valid Content-Length is required")
        n = int(lengths[0])
        limit = self.server.max_body_bytes
        if self.path in web_settings.ROUTES or self.path == "/api/demo":
            limit = min(limit, 32 * 1024)
        if n > limit:
            raise ApiError(413, "Request body too large")
        if self.headers.get_content_type() != "application/json":
            raise ApiError(415, "Expected application/json")
        raw = self.rfile.read(n)
        if len(raw) != n:
            raise ApiError(400, "Incomplete request")
        return _json(raw)

    def _run(self, payload):
        if self.path in web_settings.ROUTES:
            return web_settings.execute(self.path, payload)
        if self.path == "/api/demo":
            _fields(payload, ("id",))
            scene = payload["id"]
            if scene not in tuple(item.id for item in DEMOS):
                raise ApiError(400, "请选择内置示例。")
            left, right = load_demo_pair(scene)
            return dict(left_b64=_png(left), right_b64=_png(right),
                        parameters={"local_flow_align": scene == "brick", "hdr": scene == "hdr"})
        if self.path in WORKFLOWS:
            return self._workflow(payload)
        if self.path == "/api/postprocess":
            _fields(payload, ("session_id",), ("upright_mode", "color_preset", "intensity", "export_gpano"))
            sid = payload.pop("session_id")
            export = payload.pop("export_gpano", False)
            if type(export) is not bool:
                raise ValueError("Expected boolean GPano flag")
            recipe = validated_finish(payload)
            s = self.server.lookup(sid)
            with s.lock:
                s.finish(recipe)
                response = dict(session_id=sid, stitched_b64=_png(s.finished), metrics=s.finish_metrics)
                if export:
                    response["gpano_b64"] = _encode(gpano_crop(s.finished))
                return response
        elif self.path == "/api/stitch":
            _fields(payload, ("left_b64", "right_b64"), ("parameters",))
            params = validated_parameters(payload.get("parameters", {}))
            originals = tuple(_decode(payload[k], MAX_IMAGE_BYTES) for k in ("left_b64", "right_b64"))
            left, right = (decode_image(raw) for raw in originals)
            s = _Session.start(left, right, params, originals)
        elif self.path == "/api/project/load":
            _fields(payload, ("project_b64",))
            p = load_looma_project(io.BytesIO(_decode(payload["project_b64"], MAX_ARCHIVE_BYTES)))
            s = _Session.start(p.left_bgr, p.right_bgr, p.parameters, p.source_bytes, saved=p)
        elif self.path == "/api/project/save":
            _fields(payload, ("session_id",))
            s = self.server.lookup(payload["session_id"])
            with s.lock:
                buf = io.BytesIO()
                save_looma_project(buf, s.project)
                return dict(project_b64=_encode(buf.getvalue()))
        else:
            _fields(payload, ("session_id", "masks"))
            s = self.server.lookup(payload["session_id"])
            masks = payload["masks"]
            if not isinstance(masks, dict) or set(masks) - set(MASK_NAMES):
                raise ApiError(400, "Invalid brush layers")
            size = s.cache.mask_a.shape[1::-1]
            c = UserBrushConstraints(*(decode_image(_decode(masks[k], MAX_IMAGE_BYTES), mask=True, size=size)
                                       if k in masks else None for k in MASK_NAMES))
            with s.lock:
                result = stitch_with_user_brushes(s.cache, c)
                s.update(c, result)
                return s.response()
        response = s.response()
        self.server.add(s)
        return response

    def _workflow(self, payload):
        from .web_workflows import run_workflow
        source = None
        if self.path == "/api/audit" and "session_id" in payload:
            _fields(payload, ("session_id",))
            source = self.server.audit_source(payload["session_id"])
        result = run_workflow(self.path, payload, source=source)
        response = result.response
        assets = {}
        if result.image is not None:
            assets["download"] = png_bytes(result.image)
            response["stitched_b64"] = _encode(assets["download"])
        if result.viewer is not None:
            assets["viewer"] = result.viewer
        if result.certificate is not None:
            assets["audit-cert"] = result.certificate
        sid = response["job_id"] = self.server.publish(assets)
        for kind, field_name in (("viewer", "viewer_url"), ("audit-cert", "certificate_url"),
                                 ("download", "download_url")):
            if kind in assets:
                response[field_name] = f"/api/{kind}/{sid}"
        if result.image is not None:
            response["session_id"] = sid
        return response

    def do_POST(self):
        try:
            self._check_origin()
            if self.path in web_settings.ROUTES and not web_settings.trusted_local_request(self, write=True):
                raise ApiError(403, "请在本机工作台中更改设置。")
            if self.path not in PAIR_ROUTES | WORKFLOWS | web_settings.ROUTES | {"/api/demo"}:
                raise ApiError(404, "Unknown route")
            if not self.server.jobs.acquire(timeout=5):
                raise ApiError(429, "Studio is busy; retry shortly")
            try:
                # OpenCV's transparent acceleration setting is thread-local.
                # Embedders can start the server after cv2 was imported: keep
                # their other threads untouched but use CPU for every HTTP job.
                cv2.ocl.setUseOpenCL(False)
                response = self._run(self._payload())
                self._reply(200, response)
            finally:
                self.server.jobs.release()
        except ApiError as exc:
            self._reply(exc.status, {"error": exc.message})
        except (ValueError, TypeError, binascii.Error, RecursionError, RegistrationError, cv2.error):
            message = ("设置无效，请检查地址、模型或本机路径。" if self.path in web_settings.ROUTES
                       else "Invalid images, registration, masks or project data")
            self._reply(400, {"error": message})
        except (ConnectionError, TimeoutError):
            pass
        except Exception:
            # Never expose stack traces, machine paths or untrusted data.
            self._reply(500, {"error": "Studio could not complete the request"})


def create_server(host="127.0.0.1", port=8765, *, max_body_bytes=MAX_BODY_BYTES):
    """Construct a server; use port=0 and server_address for an ephemeral port."""
    if type(max_body_bytes) is not int or not 0 < max_body_bytes <= MAX_BODY_BYTES:
        raise ValueError("Invalid request body limit")
    return StudioServer((host, port), max_body_bytes)


def serve(host="127.0.0.1", port=8765):
    with create_server(host, port) as server:
        addr, actual = server.server_address
        print(f"Looma Studio: http://{addr}:{actual}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
