"""Read back private resource flags from Kaggle. Never log raw SDK responses."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import zipfile

for k in list(os.environ):
    if k.upper() in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ.pop(k)
from kaggle.api.kaggle_api_extended import KaggleApi, ApiGetKernelRequest

def request(fn):
    for i in range(12):
        try:
            return fn()
        except (StopIteration, AssertionError):
            raise
        except Exception as exc:
            if i == 11:
                raise
            print("Retrying private metadata",type(exc).__name__,flush=True)
            time.sleep(min(12, i+2))

def main():
    ds="hunuunnn/xiyuan-order8-fixtures-20261128"
    kn="hunuunnn/xiyuan-order8-mega-20261128"
    root=Path(__file__).resolve().parents[2]
    out=root/"outputs/order8-mega-benchmark-20261128"
    api=KaggleApi()
    api.authenticate()
    found=next(d for d in request(lambda:api.dataset_list(mine=True,search="Xiyuan Order8 Fixtures 20261128")) if d.ref==ds)
    assert found.is_private is True
    with zipfile.ZipFile(root/".work/order8-kaggle-20261128/upload/fixtures.zip") as z:
        expected={i.filename:i.file_size for i in z.infolist()}
    remote={i.name:int(i.total_bytes) for i in request(lambda:api.dataset_list_files(ds,page_size=200)).files}
    assert expected==remote or remote=={"fixtures.zip":(root/".work/order8-kaggle-20261128/upload/fixtures.zip").stat().st_size}
    q=ApiGetKernelRequest()
    q.user_name,q.kernel_slug=kn.split("/")
    with api.build_kaggle_client() as k:
        response=request(lambda:k.kernels.kernels_api_client.get_kernel(q))
    meta=response.metadata
    assert meta.is_private is True and meta.ref==kn and ds in meta.dataset_data_sources
    # Parse both serialized notebooks: Kaggle normalizes whitespace and cell metadata.
    nb=json.loads(response.blob.source)
    src=json.loads((root/".work/order8-kaggle-20261128/notebook/order8.ipynb").read_text("utf8"))
    assert ["".join(c["source"]) for c in nb["cells"]]==["".join(c["source"]) for c in src["cells"]]
    receipt=dict(dataset=dict(slug=ds,is_private=found.is_private,version=found.current_version_number,
                              verified_members=len(expected)),
                 kernel=dict(slug=kn,is_private=meta.is_private,version=meta.current_version_number,
                             enable_gpu=meta.enable_gpu,submitted_cells_match=True))
    (out/"kaggle-privacy.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print("Verified remote private resources; versions",found.current_version_number,meta.current_version_number)

if __name__=="__main__":
    for i in range(8):
        try:
            main()
            break
        except Exception as e:
            print("Verification",type(e).__name__,"attempt",i+1,flush=True)
            if i==7:
                raise SystemExit(1)
            time.sleep(i+3)
