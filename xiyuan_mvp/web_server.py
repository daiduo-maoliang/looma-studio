"""Local-only by default: an in-memory, offline, two-frame Web Studio API."""
from __future__ import annotations

import base64
import binascii
from collections import OrderedDict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
from importlib import import_module
import json
from pathlib import Path
import threading
import time
import uuid

import cv2
import numpy as np

import xiyuan_mvp
from .errors import RegistrationError
from .interactive_seam import UserBrushConstraints, prepare_brush_cache, stitch_with_user_brushes
from .project_io import (
    MASK_NAMES, MAX_ARCHIVE_BYTES, MAX_IMAGE_BYTES, XiyuanProject, _json, decode_image,
    load_xiyuan_project, png_bytes, save_xiyuan_project, validated_parameters,
)

MAX_BODY_BYTES = 68 << 20
SESSION_TTL_SECONDS = 1800
MAX_SESSIONS = 4
MAX_PATH_SAMPLES = 65536


class ApiError(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message


def _encode(raw):
    return base64.b64encode(raw).decode("ascii")


def _decode(value, limit):
    if not isinstance(value, str) or not 0 < len(value) <= 4 * ((limit + 2) // 3):
        raise ValueError("Invalid base64 field size")
    raw = base64.b64decode(value, validate=True)
    if len(raw) > limit:
        raise ValueError("Decoded field too large")
    return raw


def _png(array):
    return _encode(png_bytes(array))


def _fields(payload, required, optional=()):
    if not set(required) <= payload.keys() <= set(required) | set(optional):
        raise ApiError(400, "Missing or unsupported request fields")


@dataclass
class _Session:
    project: XiyuanProject
    cache: object
    result: object
    before: str
    overlap: str
    identifier: str = field(default_factory=lambda: uuid.uuid4().hex)
    lock: threading.RLock = field(default_factory=threading.RLock)
    last_access: float = field(default_factory=time.monotonic)

    @classmethod
    def start(cls, left, right, params, originals, saved=None):
        cache = prepare_brush_cache(left, right, registration=saved.registration if saved else None, **params)
        auto = stitch_with_user_brushes(cache)
        before = _png(auto.stitched_bgr)
        blend = auto.stitched_bgr.copy()
        both = (cache.mask_a != 0) & (cache.mask_b != 0)
        blend[both] = cv2.addWeighted(cache.canvas_a, .5, cache.canvas_b, .5, 0)[both]
        if saved is None:
            project = XiyuanProject(left, right, cache.registration, parameters=params, source_bytes=originals)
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
        obj.update(project.constraints, result)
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
        return dict(session_id=self.identifier, stitched_b64=_png(self.result.stitched_bgr),
                    before_b64=self.before, overlap_b64=self.overlap, masks=masks,
                    old_path=self.result.old_path.tolist(), new_path=self.result.new_path.tolist(),
                    metrics=self.project.metrics)


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, max_body_bytes):
        self.max_body_bytes = max_body_bytes
        # Probe once at startup; health polling never runs a render or loads models.
        self.modules = {}
        for name in ("pipeline", "sdxl_inpainting", "pano_quality_audit", "dynamic_ghost_cleaner", "layered_parallax", "video_panorama",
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


class StudioHandler(BaseHTTPRequestHandler):
    server_version = "XiyuanStudio"
    sys_version = ""
    timeout = 20

    def log_message(self, format, *args):
        # No request targets, upload contents, project data or tokens in logs.
        pass

    def send_error(self, code, message=None, explain=None):
        # The stdlib default echoes malformed request lines to the client.
        self.close_connection = True
        self._reply(code, {"error": "Invalid HTTP request or unsupported method"})

    def _reply(self, status, body, content_type="application/json; charset=utf-8"):
        if isinstance(body, dict):
            body = json.dumps(body, allow_nan=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                         "img-src 'self' blob: data:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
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
            elif self.path == "/api/health":
                with self.server.cache_lock:
                    self.server.prune()
                    count = len(self.server.sessions)
                ready = all(self.server.modules.values())
                self._reply(200 if ready else 503, dict(version=xiyuan_mvp.__version__, active_sessions=count,
                            status="ok" if ready else "degraded", modules=self.server.modules))
            else:
                raise ApiError(404, "Unknown route")
        except ApiError as exc:
            self._reply(exc.status, {"error": exc.message})

    def _payload(self):
        if self.headers.get("Transfer-Encoding") is not None:
            raise ApiError(400, "Chunked request bodies are unsupported")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal() or len(lengths[0]) > 15:
            raise ApiError(400, "A valid Content-Length is required")
        n = int(lengths[0])
        if n > self.server.max_body_bytes:
            raise ApiError(413, "Request body too large")
        if self.headers.get_content_type() != "application/json":
            raise ApiError(415, "Expected application/json")
        raw = self.rfile.read(n)
        if len(raw) != n:
            raise ApiError(400, "Incomplete request")
        return _json(raw)

    def _run(self, payload):
        if self.path == "/api/stitch":
            _fields(payload, ("left_b64", "right_b64"), ("parameters",))
            params = validated_parameters(payload.get("parameters", {}))
            originals = tuple(_decode(payload[k], MAX_IMAGE_BYTES) for k in ("left_b64", "right_b64"))
            left, right = (decode_image(raw) for raw in originals)
            s = _Session.start(left, right, params, originals)
        elif self.path == "/api/project/load":
            _fields(payload, ("project_b64",))
            p = load_xiyuan_project(io.BytesIO(_decode(payload["project_b64"], MAX_ARCHIVE_BYTES)))
            s = _Session.start(p.left_bgr, p.right_bgr, p.parameters, p.source_bytes, saved=p)
        elif self.path == "/api/project/save":
            _fields(payload, ("session_id",))
            s = self.server.lookup(payload["session_id"])
            with s.lock:
                buf = io.BytesIO()
                save_xiyuan_project(buf, s.project)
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

    def do_POST(self):
        try:
            self._check_origin()
            if self.path not in ("/api/stitch", "/api/seam-brush", "/api/project/save", "/api/project/load"):
                raise ApiError(404, "Unknown route")
            if not self.server.jobs.acquire(timeout=5):
                raise ApiError(429, "Studio is busy; retry shortly")
            try:
                response = self._run(self._payload())
                self._reply(200, response)
            finally:
                self.server.jobs.release()
        except ApiError as exc:
            self._reply(exc.status, {"error": exc.message})
        except (ValueError, TypeError, binascii.Error, RecursionError, RegistrationError, cv2.error):
            self._reply(400, {"error": "Invalid images, registration, masks or project data"})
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
        print(f"Xiyuan Web Studio: http://{addr}:{actual}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
