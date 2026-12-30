import os, glob, json, csv, time, sys
import torch, open_clip, numpy as np
from PIL import Image

ROOT = os.environ.get("DATA_DIR") or os.path.dirname(os.path.abspath(__file__))
IMGDIR = os.path.join(ROOT, "images")
device = os.environ.get("DEVICE", "cpu")  # MPS crashes on SigLIP buffer asserts; CPU is reliable
print("device:", device)

print("loading Marqo/marqo-fashionSigLIP ...")
model, preprocess = open_clip.create_model_from_pretrained("hf-hub:Marqo/marqo-fashionSigLIP")
model = model.to(device).eval()

# ---- metadata from catalog csv ----
prod = {}   # productId -> {title, category, skus:[(skuId, skuFullTitle)]}
for r in csv.DictReader(open(os.path.join(ROOT, "catalog.csv"), encoding="utf-8-sig")):
    pid = r["productId"]
    d = prod.setdefault(pid, {"title": r["title"], "category": r["category"], "skus": []})
    d["skus"].append({"skuId": r["skuId"], "skuFullTitle": r["skuFullTitle"], "skuTitle": r["skuTitle"],
                      "barcode": r["barcode"], "price": r["price"], "status": r["status"],
                      "sku_image_file": r["sku_image_file"]})
sku2pid = {s["skuId"]: pid for pid, d in prod.items() for s in d["skus"]}

def meta_for(fname):
    stem = os.path.splitext(fname)[0]
    if stem.startswith("p"):
        pid = stem[1:]; d = prod.get(pid, {})
        return {"kind": "product", "productId": pid, "title": d.get("title"), "category": d.get("category"),
                "skuIds": [s["skuId"] for s in d.get("skus", [])],
                "skuFullTitles": [s["skuFullTitle"] for s in d.get("skus", [])]}
    if stem.startswith("s"):
        sid = stem[1:]; pid = sku2pid.get(sid); d = prod.get(pid, {})
        sk = next((s for s in d.get("skus", []) if s["skuId"] == sid), {})
        return {"kind": "sku", "productId": pid, "skuId": sid, "title": d.get("title"),
                "category": d.get("category"), "skuFullTitle": sk.get("skuFullTitle"),
                "barcode": sk.get("barcode"), "price": sk.get("price"), "status": sk.get("status")}
    return {"kind": "?", }

files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(IMGDIR, "*")) if not p.endswith(".json"))
print(f"{len(files)} images to embed")

B = 32
t0 = time.time()
kept, parts = [], []
for i in range(0, len(files), B):
    names, ims = [], []
    for fn in files[i:i+B]:
        try:
            ims.append(preprocess(Image.open(os.path.join(IMGDIR, fn)).convert("RGB")))
            names.append(fn)
        except Exception as e:
            print("  skipped bad image", fn, e)
    if ims:
        with torch.no_grad():
            v = model.encode_image(torch.stack(ims).to(device))
            v = v / v.norm(dim=-1, keepdim=True)
        parts.append(v.cpu().numpy().astype(np.float32))
        kept += names
    if (i // B) % 8 == 0: print(f"  {min(i+B, len(files))}/{len(files)}  ({time.time()-t0:.0f}s)")
if not kept:
    sys.exit(f"no readable images in {IMGDIR}")
files, embs = kept, np.concatenate(parts)
out_dim = embs.shape[1]
print(f"embedded {len(files)} images, dim={out_dim}, {time.time()-t0:.0f}s")

np.save(os.path.join(ROOT, "embeddings.npy"), embs)
json.dump({"files": files, "dim": int(out_dim), "model": "hf-hub:Marqo/marqo-fashionSigLIP",
           "meta": {fn: meta_for(fn) for fn in files}},
          open(os.path.join(ROOT, "index_meta.json"), "w"), ensure_ascii=False)
print("saved embeddings.npy + index_meta.json")
