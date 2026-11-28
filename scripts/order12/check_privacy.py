"""Read remote Kaggle ACLs, dependencies and submitted code. Use the Kaggle CLI venv."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"outputs/order12-offline-sdxl-pro-20261128"
WORK = ROOT/".work/order12-kaggle"
DATA = "hunuunnn/xiyuan-order12-fixtures-20261128"
BUNDLE = "order12-fixtures.bundle"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(p):
    return json.loads(p.read_text("utf8"))


def write(p, data):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", "utf8")
    tmp.replace(p)


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def connect():
    # Never print auth configuration or SDK request objects.
    for key in tuple(os.environ):
        if key.upper() in {"HTTP_PROXY","HTTPS_PROXY","ALL_PROXY"}:
            os.environ.pop(key)
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api


def retry(func, attempts=6):
    for i in range(attempts):
        try:
            return func()
        except Exception as exc:
            if i == attempts-1:
                raise RuntimeError("Operation failed (" + type(exc).__name__ + ")") from None
            print("Retrying", type(exc).__name__, i+1, flush=True)
            time.sleep(min(8, i+2))


def check_dataset(api):
    rows = api.dataset_list(mine=True, search="Xiyuan Order12 Fixtures 20261128")
    found = next(d for d in rows if d.ref == DATA)
    require(found.is_private is True, "Dataset not private")
    resp = api.dataset_list_files(DATA, page_size=200)
    files = {v.name:int(v.total_bytes) for v in resp.files}
    require(files == {BUNDLE:(WORK/"upload"/BUNDLE).stat().st_size}, "Unexpected dataset contents")
    return dict(slug=DATA, is_private=True, version=found.current_version_number, remote_files=files)


def check_kernel(api, role):
    from kaggle.api.kaggle_api_extended import ApiGetKernelRequest
    metadata = read(WORK/role/"kernel-metadata.json")
    submission = read(OUT/(role+"-submission.json"))
    slug = metadata["id"]
    q = ApiGetKernelRequest()
    q.user_name, q.kernel_slug = slug.split("/")
    with api.build_kaggle_client() as svc:
        response = svc.kernels.kernels_api_client.get_kernel(q)
    m = response.metadata
    require(m.ref == slug and m.is_private is True and int(m.current_version_number) == submission["version"],
            role + " version/ACL mismatch")
    require(m.enable_gpu is metadata["enable_gpu"] and m.enable_internet is metadata["enable_internet"],
            role + " runtime permissions mismatch")
    # Kaggle may report a version suffix for pinned upstream inputs.
    def slugs(items):
        return {"/".join(x.split("/")[:2]) for x in (items or [])}
    require(slugs(m.dataset_data_sources) == set(metadata["dataset_sources"]) and
            slugs(m.kernel_data_sources) == set(metadata["kernel_sources"]), role + " upstream data source mismatch")
    nb = WORK/role/metadata["code_file"]
    require(sha(nb) == submission["notebook_sha256"], role + " changed local notebook")
    def sources(document):
        return ["".join(c["source"]) for c in document["cells"]]
    require(sources(json.loads(response.blob.source)) == sources(read(nb)), role + " submitted code mismatch")
    return dict(slug=slug, version=m.current_version_number, is_private=m.is_private,
                enable_gpu=m.enable_gpu, enable_internet=m.enable_internet, submitted_cells_match=True,
                notebook_sha256=submission["notebook_sha256"], dataset_sources=m.dataset_data_sources,
                kernel_sources=m.kernel_data_sources)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=("dataset","stage","gpu"), help="Read a single resource before the others exist")
    what = ap.parse_args().only
    api = connect()
    result = {}
    for role in ((what,) if what else ("dataset","stage","gpu")):
        result[role] = retry(lambda: check_dataset(api) if role == "dataset" else check_kernel(api, role))
    write(OUT/(("kaggle-privacy-"+what+".json") if what else "kaggle-privacy.json"), result)
    print("Verified private remote resources:", ", ".join(result), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit("Privacy verification failed (" + type(exc).__name__ + ")") from None
