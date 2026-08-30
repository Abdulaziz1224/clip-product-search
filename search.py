#!/usr/bin/env python3
"""Find the closest Uzum SKU(s) for a query image (or a folder of images).

Usage:
    .venv/bin/python search.py  <image-or-folder>  [<image-or-folder> ...]

Writes  match_results.csv  next to this script and prints a summary.
Env vars:
    TOPN=5            how many candidates per query
    PER_PRODUCT=1     1 = at most one hit per Uzum product; 0 = allow several
    DEVICE=cpu        keep cpu — MPS crashes on SigLIP
"""
import sys, os, json, csv
import numpy as np, torch, open_clip
np.seterr(all="ignore")   # the cosine matmul on normalized float32 trips harmless FP flags
from PIL import Image

ROOT        = os.environ.get("DATA_DIR") or os.path.dirname(os.path.abspath(__file__))
DEVICE      = os.environ.get("DEVICE", "cpu")
TOPN        = int(os.environ.get("TOPN", "5"))
PER_PRODUCT = os.environ.get("PER_PRODUCT", "1") != "0"
IMG_EXTS    = ("jpg", "jpeg", "png", "webp", "bmp", "gif", "tif", "tiff")

print(f"loading marqo-fashionSigLIP (device={DEVICE}) ...", file=sys.stderr)
model, preprocess = open_clip.create_model_from_pretrained("hf-hub:Marqo/marqo-fashionSigLIP")
model = model.to(DEVICE).eval()
embs = np.load(os.path.join(ROOT, "uzum_embeddings.npy"))
idx  = json.load(open(os.path.join(ROOT, "uzum_index_meta.json")))
files, meta = idx["files"], idx["meta"]
assert embs.shape[0] == len(files), "embeddings / index out of sync — rerun embed_index.py"

def embed(path):
    x = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        v = model.encode_image(x)
        v = v / v.norm(dim=-1, keepdim=True)
    return v.cpu().numpy().astype(np.float32)[0]

def search(path, topn=TOPN):
    sims = embs @ embed(path)                 # cosine sim, both sides L2-normalized
    out, seen = [], set()
    for j in np.argsort(-sims):
        m   = meta[files[j]]
        pid = m.get("productId")
        if PER_PRODUCT and pid in seen:
            continue
        seen.add(pid)
        out.append((float(sims[j]), files[j], m))
        if len(out) >= topn:
            break
    return out

def gather(args):
    paths = []
    for a in args:
        if os.path.isdir(a):
            for f in sorted(os.listdir(a)):
                if f.lower().rsplit(".", 1)[-1] in IMG_EXTS:
                    paths.append(os.path.join(a, f))
        elif os.path.isfile(a):
            paths.append(a)
        else:
            print("skip (not found):", a, file=sys.stderr)
    return paths

if __name__ == "__main__":
    paths = gather(sys.argv[1:])
    if not paths:
        sys.exit("give an image file or a folder of images")
    rows = []
    for p in paths:
        try:
            res = search(p)
        except Exception as e:
            print(f"{os.path.basename(p)}: ERROR {e}")
            continue
        print(f"\n{os.path.basename(p)}:")
        for rank, (score, fn, m) in enumerate(res, 1):
            sku   = m.get("skuId") or ",".join(m.get("skuIds", [])[:3])
            label = m.get("skuFullTitle") or ";".join(m.get("skuFullTitles", [])[:2]) or m.get("title") or ""
            print(f"  {rank}. {score:.3f}  pid={m.get('productId')}  sku={sku}  [{m.get('category')}]  {str(label)[:65]}")
            rows.append({
                "query": os.path.basename(p), "rank": rank, "score": round(score, 4),
                "match_file": fn, "kind": m.get("kind"), "productId": m.get("productId"),
                "skuId": m.get("skuId") or "", "skuIds": ",".join(m.get("skuIds", [])),
                "category": m.get("category"), "title": m.get("title"),
                "skuFullTitle": m.get("skuFullTitle") or ";".join(m.get("skuFullTitles", [])),
            })
    if rows:
        out = os.path.join(ROOT, "match_results.csv")
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"\nwrote {out}  ({len(rows)} rows, {len(paths)} queries)")
