"""Retrieve the pinned COMPLETE T4 output in checked HTTPS byte ranges. Use Kaggle CLI venv."""
import json
import re
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.order12.check_privacy import OUT, WORK, connect, read, require, retry, sha

RECEIPT = "order12-receipt.json"
ARCHIVE = "order12-results.zip"
BLOCK = 256 * 1024
MAX = 256 * 1024**2


def listing(api, slug, version):
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    req = ApiListKernelSessionOutputRequest()
    req.user_name, req.kernel_slug = slug.split("/")
    req.version_label = api._kernel_version_label(str(version))
    req.page_size = 200
    with api.build_kaggle_client() as svc:
        response = svc.kernels.kernels_api_client.list_kernel_session_output(req)
    urls = {f.file_name:f.url for f in response.files}
    require(set(urls) == {ARCHIVE, RECEIPT} and not response.next_page_token, "Unexpected output file list")
    require(all(urlsplit(v).scheme == "https" for v in urls.values()), "Invalid artifact transport")
    return urls


def get(url, limit, byte_range=None):
    import requests
    # Storage receives no Kaggle credentials, netrc, login cookies or auth headers.
    headers = {"Accept-Encoding": "identity"}
    if byte_range is not None:
        lo, hi, total = byte_range
        headers["Range"] = f"bytes={lo}-{hi}"
    with requests.Session() as client:
        client.trust_env = False
        with client.get(url, headers=headers, timeout=(15,30), stream=True) as resp:
            if byte_range is not None:
                require(resp.status_code == 206 and resp.headers.get("Content-Range") == f"bytes {lo}-{hi}/{total}",
                        "Unexpected range response")
            else:
                require(resp.status_code == 200, "Unexpected receipt response")
            data = bytearray()
            for block in resp.iter_content(65536):
                data.extend(block)
                require(len(data) <= limit, "Exceeded file/range size")
            if byte_range is not None:
                require(len(data)==limit, "Incomplete range")
            return bytes(data)


def download(api, sub, dst):
    version, slug = sub["version"], sub["kernel"]
    status = retry(lambda: api.kernels_status(f"{slug}/{version}"))
    require(str(status.status).split(".")[-1].upper()=="COMPLETE", "Pinned kernel version not COMPLETE")
    urls = retry(lambda: listing(api, slug, version))
    raw_receipt = retry(lambda: get(urls[RECEIPT], 16384))
    receipt = json.loads(raw_receipt)
    size, expected = receipt["size_bytes"], receipt["archive_sha256"]
    require(receipt["status"] == "complete" and receipt["manifest_sha256"] == sub["manifest_sha256"] and
            re.fullmatch("[0-9a-f]{64}",expected) and type(size) is int and 0 < size <= MAX, "Invalid receipt")
    dst.mkdir(parents=True, exist_ok=True)
    output = dst/ARCHIVE
    if not (output.is_file() and output.stat().st_size == size and sha(output)==expected):
        cache = WORK/"ranges"/f"v{version}-{expected}"
        cache.mkdir(parents=True, exist_ok=True)
        spans = list(range(0,size,BLOCK))
        for attempt in range(2):
            def fetch(lo):
                hi, part = min(size,lo+BLOCK)-1, cache/f"{lo}.chunk"
                if attempt==0 and part.is_file() and part.stat().st_size == hi-lo+1:
                    return
                def action():
                    try:
                        return get(urls[ARCHIVE],hi-lo+1,(lo,hi,size))
                    except Exception:
                        # A worker can refetch the pinned short-lived signed URL,
                        # without printing it or writing it into the cache.
                        new_url = listing(api,slug,version)[ARCHIVE]
                        return get(new_url,hi-lo+1,(lo,hi,size))
                buf = retry(action)
                tmp = part.with_suffix(".part")
                tmp.write_bytes(buf)
                tmp.replace(part)
            with ThreadPoolExecutor(max_workers=6) as pool:
                for i, _ in enumerate(pool.map(fetch,spans),1):
                    if i%16==0 or i==len(spans):
                        print(f"Ranges {i}/{len(spans)}", flush=True)
            assembled = dst/(ARCHIVE+".range-part")
            with assembled.open("wb") as out:
                for lo in spans:
                    with (cache/f"{lo}.chunk").open("rb") as src:
                        shutil.copyfileobj(src,out)
            if assembled.stat().st_size == size and sha(assembled) == expected:
                assembled.replace(output)
                break
        else:
            raise ValueError("Archive fingerprint mismatch")
    with zipfile.ZipFile(output) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) and sum(f.file_size for f in z.infolist()) <= MAX and
                all((dst/n).resolve().is_relative_to((dst/"results").resolve()) for n in names), "Unsafe archive")
        require(z.testzip() is None, "Corrupt archive")
        z.extractall(dst)
    state = read(dst/"results/run.json")
    require(state["status"] == "complete" and state["manifest_sha256"] == sub["manifest_sha256"] and
            state["inference_calls"]==54 and state["rows"]==24 and "T4" in state["device"], "Incomplete run")
    require(set(state["csv_sha256"])=={"new_hard_seam.csv","new_outpaint.csv"}, "Missing result CSVs")
    for f,h in state["csv_sha256"].items():
        require(f in {"new_hard_seam.csv","new_outpaint.csv"} and sha(dst/"results"/f)==h,"Damaged CSV")
    proof_tmp = dst/(RECEIPT+".range-part")
    proof_tmp.write_bytes(raw_receipt)
    proof_tmp.replace(dst/RECEIPT)
    print("Verified pinned T4 archive", version, size, expected, flush=True)


if __name__ == "__main__":
    try:
        download(connect(), read(OUT/"gpu-submission.json"), OUT/"kaggle-out")
    except Exception as exc:
        raise SystemExit("Range download failed (" + type(exc).__name__ + ")") from None
