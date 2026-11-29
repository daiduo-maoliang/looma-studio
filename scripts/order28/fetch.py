"""Verified range transport when a long Kaggle CLI storage transfer times out.

Run with the Kaggle CLI's SDK on sys.path. The SDK resolves signed URLs in
memory only; the unauthenticated HTTPS range reader never logs them.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import shutil
from urllib.parse import urlsplit

from scripts.order12.check_privacy import connect, retry
from scripts.order12.fetch_ranges import BLOCK, get
from scripts.order28.kaggle import KERNEL, RECORD, WORK, read, sha, unpack
from scripts.order28.gpu import MANIFEST_SHA, RUNTIME_SHA


def fetch():
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    rec = read(RECORD)
    assert rec["status"] == "COMPLETE" and rec["remote_metadata_verified"]
    api = connect()
    req = ApiListKernelSessionOutputRequest()
    req.user_name, req.kernel_slug = KERNEL.split("/")
    req.version_label = api._kernel_version_label(str(rec["version"]))
    req.page_size = 100
    def listing():
        with api.build_kaggle_client() as svc:
            return svc.kernels.kernels_api_client.list_kernel_session_output(req)
    response = retry(listing, attempts=3)
    urls = {f.file_name: f.url for f in response.files}
    filename, proof = "order28-native.zip", "order28-receipt.json"
    assert set(urls) == {filename, proof} and not response.next_page_token
    assert all(urlsplit(url).scheme == "https" for url in urls.values())
    raw = retry(lambda: get(urls[proof], 16384))
    receipt = json.loads(raw)
    size, fingerprint = receipt["size_bytes"], receipt["archive_sha256"]
    assert receipt["manifest_sha256"] == MANIFEST_SHA and receipt["runtime_sha256"] == RUNTIME_SHA
    assert re.fullmatch(r"[0-9a-f]{64}", fingerprint) and 0 < size < 96*2**20
    work = WORK/"download"
    parts = work/fingerprint
    parts.mkdir(parents=True, exist_ok=True)
    spans = range(0, size, BLOCK)

    def part(lo):
        hi = min(lo+BLOCK,size)-1
        dst = parts/str(lo)
        if not (dst.is_file() and dst.stat().st_size == hi-lo+1):
            data = retry(lambda: get(urls[filename], hi-lo+1, (lo,hi,size)), attempts=3)
            dst.with_suffix(".part").write_bytes(data)
            dst.with_suffix(".part").replace(dst)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(part, spans))
    temp = work/(filename+".tmp")
    with temp.open("wb") as target:
        for lo in spans:
            with (parts/str(lo)).open("rb") as src:
                shutil.copyfileobj(src,target)
    assert sha(temp) == fingerprint
    temp.replace(work/filename)
    (work/proof).write_bytes(raw)
    unpack()


if __name__ == "__main__":
    try:
        fetch()
    except Exception as exc:
        raise SystemExit("Verified transfer failed ("+type(exc).__name__+")") from None
