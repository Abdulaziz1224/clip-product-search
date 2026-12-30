#!/usr/bin/env python3
"""HTTP API + tiny web UI for the product-photo → SKU matcher.

Run locally:   DATA_DIR=./data .venv/bin/python server.py
In Docker:     docker compose up -d --build

Env:
    DATA_DIR=./data  folder holding embeddings.npy, index_meta.json, images/
    DEVICE=cpu       keep cpu (no GPU in Docker; MPS crashes on SigLIP anyway)
    TOPN=8           default number of candidates
    PORT=8000

Endpoints:
    GET  /            drag-and-drop web UI
    POST /search      multipart 'file' (+ optional 'topn', 'per_product') -> JSON results
    POST /reload      reload the index from disk (after re-running embed_index.py)
    GET  /healthz     {"ok": true, ...}
    GET  /images/...  the catalog images (static)
"""
import os, io, json, time
import numpy as np, torch, open_clip
np.seterr(all="ignore")
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

DATA_DIR = os.environ.get("DATA_DIR", os.path.dirname(os.path.abspath(__file__)))
DEVICE   = os.environ.get("DEVICE", "cpu")
TOPN_DEF = int(os.environ.get("TOPN", "8"))
EMB_PATH = os.path.join(DATA_DIR, "embeddings.npy")
IDX_PATH = os.path.join(DATA_DIR, "index_meta.json")
IMG_DIR  = os.path.join(DATA_DIR, "images")

print(f"[server] DATA_DIR={DATA_DIR} DEVICE={DEVICE}", flush=True)
print("[server] loading marqo-fashionSigLIP ...", flush=True)
_model, _preprocess = open_clip.create_model_from_pretrained("hf-hub:Marqo/marqo-fashionSigLIP")
_model = _model.to(DEVICE).eval()

class Index:
    embs = None; files = None; meta = None; loaded_at = None
    def load(self):
        self.embs = np.load(EMB_PATH)
        idx = json.load(open(IDX_PATH))
        self.files, self.meta = idx["files"], idx["meta"]
        assert self.embs.shape[0] == len(self.files), "embeddings/index out of sync — rerun embed_index.py"
        self.loaded_at = time.time()
        print(f"[server] index loaded: {len(self.files)} images, dim={self.embs.shape[1]}", flush=True)

IDX = Index()
try:
    IDX.load()
except Exception as e:
    print(f"[server] WARNING: could not load index ({e}); /search will fail until you build it + /reload", flush=True)

def embed_bytes(data: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(data)).convert("RGB")
    x = _preprocess(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        v = _model.encode_image(x)
        v = v / v.norm(dim=-1, keepdim=True)
    return v.cpu().numpy().astype(np.float32)[0]

def do_search(data: bytes, topn: int, per_product: bool):
    if IDX.embs is None:
        raise HTTPException(503, "index not loaded — run embed_index.py then POST /reload")
    sims = IDX.embs @ embed_bytes(data)
    out, seen = [], set()
    for j in np.argsort(-sims):
        m = IDX.meta[IDX.files[j]]; pid = m.get("productId")
        if per_product and pid in seen:
            continue
        seen.add(pid)
        out.append({
            "rank": len(out) + 1,
            "score": round(float(sims[j]), 4),
            "match_file": IDX.files[j],
            "image_url": f"/images/{IDX.files[j]}",
            "kind": m.get("kind"),
            "productId": m.get("productId"),
            "skuId": m.get("skuId"),
            "skuIds": m.get("skuIds"),
            "skuFullTitle": m.get("skuFullTitle"),
            "skuFullTitles": m.get("skuFullTitles"),
            "category": m.get("category"),
            "title": m.get("title"),
            "barcode": m.get("barcode"),
            "price": m.get("price"),
            "status": m.get("status"),
        })
        if len(out) >= topn:
            break
    return out

app = FastAPI(title="Photo → SKU search")
if os.path.isdir(IMG_DIR):
    app.mount("/images", StaticFiles(directory=IMG_DIR), name="images")

@app.get("/healthz")
def healthz():
    return {"ok": IDX.embs is not None,
            "images": (len(IDX.files) if IDX.files else 0),
            "dim": (int(IDX.embs.shape[1]) if IDX.embs is not None else None),
            "device": DEVICE, "data_dir": DATA_DIR,
            "index_loaded_at": IDX.loaded_at}

@app.post("/reload")
def reload_index():
    IDX.load()
    return {"ok": True, "images": len(IDX.files)}

@app.post("/search")
def search(file: UploadFile = File(...), topn: int = Form(TOPN_DEF), per_product: int = Form(1)):
    data = file.file.read()
    if not data:
        raise HTTPException(400, "empty upload")
    try:
        results = do_search(data, max(1, min(int(topn), 50)), bool(int(per_product)))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"could not process image: {e}")
    return JSONResponse({"query": file.filename, "count": len(results), "results": results})

@app.get("/", response_class=HTMLResponse)
def ui():
    return """<!doctype html><meta charset=utf-8><title>Photo → SKU</title>
<style>
 body{font:15px/1.4 -apple-system,Segoe UI,Roboto,sans-serif;margin:24px;max-width:980px}
 h1{font-size:18px} #drop{border:2px dashed #aaa;border-radius:12px;padding:34px;text-align:center;color:#666;cursor:pointer}
 #drop.over{border-color:#3b82f6;background:#eff6ff;color:#3b82f6}
 .row{display:flex;gap:16px;align-items:flex-start;margin:14px 0;padding:10px;border:1px solid #eee;border-radius:10px}
 .row img{width:140px;height:140px;object-fit:contain;background:#fafafa;border:1px solid #eee;border-radius:8px}
 .score{font-weight:700} .s-hi{color:#15803d} .s-mid{color:#b45309} .s-lo{color:#999}
 code{background:#f3f4f6;padding:1px 5px;border-radius:4px} small{color:#888}
 #q{max-width:240px;max-height:240px;border:1px solid #ddd;border-radius:8px;margin:10px 0}
</style>
<h1>Product photo → SKU search <small>(marqo-fashionSigLIP)</small></h1>
<div id=drop>Drop a product photo here, or click to pick one</div>
<input id=f type=file accept="image/*" hidden>
<div id=out></div>
<script>
const drop=document.getElementById('drop'),f=document.getElementById('f'),out=document.getElementById('out');
drop.onclick=()=>f.click();
['dragover','dragenter'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.add('over')}));
['dragleave','drop'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.remove('over')}));
drop.addEventListener('drop',ev=>{if(ev.dataTransfer.files[0])go(ev.dataTransfer.files[0])});
f.onchange=()=>{if(f.files[0])go(f.files[0])};
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';');
function cls(s){return s>=0.92?'s-hi':s>=0.80?'s-mid':'s-lo'}
async function go(file){
 out.innerHTML='<p>searching…</p>';
 const fd=new FormData();fd.append('file',file);fd.append('topn',8);
 let r;try{r=await fetch('/search',{method:'POST',body:fd});}catch(e){out.innerHTML='<p style=color:red>'+e+'</p>';return}
 if(!r.ok){out.innerHTML='<p style=color:red>'+r.status+' '+esc(await r.text())+'</p>';return}
 const d=await r.json();
 const url=URL.createObjectURL(file);
 let h='<img id=q src="'+url+'"><p><b>'+d.count+'</b> candidates for <code>'+esc(d.query||'image')+'</code>'
   +' &nbsp;<small>≥0.92 ≈ same product · 0.80–0.92 = check it · &lt;0.80 = different</small></p>';
 for(const x of d.results){
  const sku=x.skuId||(x.skuIds||[]).slice(0,4).join(', ')||'';
  const title=x.skuFullTitle||(x.skuFullTitles||[]).slice(0,2).join('; ')||x.title||'';
  h+='<div class=row><img src="'+esc(x.image_url)+'" loading=lazy>'
   +'<div><div><span class="score '+cls(x.score)+'">'+x.score.toFixed(3)+'</span> &nbsp;#'+x.rank+'</div>'
   +'<div>productId <code>'+esc(x.productId)+'</code>'+(sku?' &nbsp; skuId <code>'+esc(sku)+'</code>':'')+'</div>'
   +'<div><small>'+esc((x.category||'')+(x.barcode?' · barcode '+x.barcode:'')+(x.price?' · '+x.price:'')+(x.status?' · '+x.status:''))+'</small></div>'
   +'<div>'+esc(title)+'</div></div></div>';
 }
 out.innerHTML=h;
}
</script>"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
