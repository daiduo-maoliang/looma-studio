"""Independent post-download checksum & cross-run audit; reads frozen PNGs, not model inputs."""
import csv
import hashlib
import json
from pathlib import Path

def get(p):
    return json.loads(p.read_text("utf-8-sig"))
def rows(p):
    with p.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def main():
    root=Path(__file__).resolve().parents[2]
    out=root/"outputs/order8-mega-benchmark-20261128"
    here=out/"kaggle-out/results"
    m=rows(here/"mega_metrics_12truth.csv")
    keys={("sdxl25" if r["method"]=="sdxl_inpaint_25" else "sd15" if r["method"]=="sd15_cfg_fixed" else r["method"],r["case_id"]):r
          for r in rows(root/"outputs/order5b-sdxl-eval-20261128/master_sdxl_comparison.csv") if r["group"]=="1"}
    deviations={k:[] for k in ("lpips","ssim","psnr","mae")}
    comparison=0
    for r in m:
        d=out/"fixtures/eval"/r["case_id"]
        assert r["reference_sha256"]==sha(d/"reference.png") and r["eval_sha256"]==sha(d/"score_mask.png")
        assert r["png_sha256"]==sha(d/(r["method"]+".png"))
        if r["group"]=="A":
            old=keys[r["method"],r["case_id"]]
            assert old["png_sha256"]==r["png_sha256"] and old["score_pixels"]==r["score_pixels"]
            for k,v in deviations.items():v.append(abs(float(r[k])-float(old[k])))
            comparison+=1
    assert comparison==24 and len(m)==72
    run=get(here/"run.json")
    assert run["csv_sha256"]==sha(here/"mega_metrics_12truth.csv") and run["manifest_sha256"]==sha(out/"kaggle-sealed.json")
    items=[get(p) for p in (here/"images").glob("*/*.json")]
    assert len(items)==run["generated"]
    audit=dict(unified_metrics_rows=len(m),matched_legacy_images=comparison,
               legacy_A_max_absolute_rescoring_deltas={k:max(v) for k,v in deviations.items()},
               new_diffusion={a:{"count":sum(x["method"]==a for x in items),
                   "peak_allocated_mib":max(x["peak_vram_mib"] for x in items if x["method"]==a)} for a in ("sdxl25","sd15")},
               protected_changes_new_diffusion=sum(x["protected_changed_pixels"] for x in items))
    (out/"kaggle-audit.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    print(json.dumps(audit))
if __name__=="__main__":
    main()
