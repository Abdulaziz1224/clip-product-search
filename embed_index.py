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
for r in csv.DictReader(open(os.path.join(ROOT, "uzum_catalog.csv"), encoding="utf-8-sig")):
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

embs = np.zeros((len(files), 1024), dtype=np.float32)   # fashionSigLIP dim = 1024 (ViT-B-16-SigLIP)... will resize after first batch if different
B = 32
t0 = time.time()
out_dim = None
done = 0
i = 0
while i < len(files):
    chunk = files[i:i+B]
    ims = []
    for fn in chunk:
        try:
            ims.append(preprocess(Image.open(os.path.join(IMGDIR, fn)).convert("RGB")))
        except Exception as e:
            print("  bad image", fn, e); ims.append(torch.zeros_like(preprocess(Image.new("RGB",(224,224)))))
    x = torch.stack(ims).to(device)
    with torch.no_grad():
        v = model.encode_image(x)
        v = v / v.norm(dim=-1, keepdim=True)
    v = v.cpu().numpy().astype(np.float32)
    if out_dim is None:
        out_dim = v.shape[1]
        if out_dim != embs.shape[1]:
            embs = np.zeros((len(files), out_dim), dtype=np.float32)
    embs[i:i+len(chunk)] = v
    i += len(chunk); done += len(chunk)
    if done % 256 < B: print(f"  {done}/{len(files)}  ({time.time()-t0:.0f}s)")
print(f"embedded {len(files)} images, dim={out_dim}, {time.time()-t0:.0f}s")

np.save(os.path.join(ROOT, "uzum_embeddings.npy"), embs)
json.dump({"files": files, "dim": int(out_dim), "model": "hf-hub:Marqo/marqo-fashionSigLIP",
           "meta": {fn: meta_for(fn) for fn in files}},
          open(os.path.join(ROOT, "uzum_index_meta.json"), "w"), ensure_ascii=False)
print("saved uzum_embeddings.npy + uzum_index_meta.json")
