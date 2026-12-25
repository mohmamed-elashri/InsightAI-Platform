from pathlib import Path
from calibrate import decode
from clauses import topic_scores,refine,demo_predict
import numpy as np
import json, io, os, threading, zipfile
from typing import Literal
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from inference import SingleModelInference, preprocess_dataframe, ASPECTS
from openpyxl import load_workbook

app = FastAPI(title="InsightAI | Arabic review analytics")
root = Path(__file__).parent
torch.set_num_threads(4)
lock = threading.Lock()
models = {}
paths = {"MARBERT":"MARBERT","CAMeLBERT-Mix":"bert-base-arabic-camelbert-mix"}
meta = {k:json.loads((root/f"checkpoints/{k}_best.json").read_text()) for k in paths}

config=json.loads((root/"evaluation.json").read_text())

def has_checkpoint(name: str) -> bool:
    if os.environ.get("INSIGHTAI_DEMO_MODE", "").lower() in ("1", "true", "yes"):
        return False
    return (root / f"checkpoints/{name}_best.pt").exists()

@app.get("/health")
def health():
    available = [k for k in paths if has_checkpoint(k)]
    return {
        "status": "ok",
        "mode": "full" if available else "demo",
        "available_checkpoints": available,
    }

@app.get("/evaluation")
def evaluation():
    return config

class Review(BaseModel):
    text: str = Field(min_length=1,max_length=2000)
    rating: int = Field(default=3,ge=1,le=5)
    expected: dict[str, Literal["positive","negative","neutral"]] | None = None

class Batch(BaseModel):
    reviews: list[Review] = Field(min_length=1,max_length=500)
    model: Literal["MARBERT","CAMeLBERT-Mix","both","optimized","compare","hybrid","audit"]="hybrid"

@app.get("/")
def home():
    return FileResponse(root/"dashboard.html")

@app.get("/sample")
def sample():
    return FileResponse(root/"sample.csv",filename="sample.csv")

@app.get("/metrics")
def metrics():
    return meta

@app.post("/import")
async def upload(request: Request):
    buf=bytearray()
    async for piece in request.stream():
        buf.extend(piece)
        if len(buf)>3000000:
            raise HTTPException(413,"Max 3 MB")
    try:
        raw=io.BytesIO(buf)
        if zipfile.is_zipfile(raw):
            with zipfile.ZipFile(raw) as z:
                if sum(i.file_size for i in z.infolist())>20000000:
                    raise ValueError()
            book=load_workbook(raw,read_only=True,data_only=True)
            rows=book.active.iter_rows(values_only=True,max_row=502,max_col=12)
            df=pd.DataFrame(list(rows),columns=None)
            df=df.loc[:,df.iloc[0].notna()].copy()
            df.columns=df.iloc[0]
            if not df.columns.is_unique:
                raise ValueError()
            df=df.iloc[1:].dropna(how="all").fillna("")
            book.close()
        else:
            df=pd.read_csv(io.BytesIO(buf),keep_default_na=False,nrows=501)
        if len(df)>500 or not len(df):
            raise ValueError()
        return [Review(text=str(r["review_text"]).strip(),rating=r.get("star_rating") or 3,
                expected=json.loads(r["expected"]) if r.get("expected") else None)
                for r in df.to_dict("records")]
    except Exception:
        raise HTTPException(422,"Check review_text, star_rating (1–5), expected JSON and row count (1–500)")

@app.post("/analyze")
def analyze(batch: Batch):
    if any(not r.text.strip() or set(r.expected or {})-set(ASPECTS) for r in batch.reviews):
        raise HTTPException(422,"Invalid review or aspect")
    df=preprocess_dataframe(pd.DataFrame([dict(review_id=i,review_text=r.text,star_rating=r.rating)
                    for i,r in enumerate(batch.reviews)]))
    out={}
    evidence=[]
    mode=batch.model
    if mode in ("hybrid","audit"):
        out["InsightAI Pro"]=[]
    with lock:
        target_models = list(paths) if batch.model in ("both","compare","audit") else ["MARBERT" if batch.model in ("optimized","hybrid") else batch.model]
        for k in target_models:
            if not has_checkpoint(k):
                demo_preds = []
                demo_ev = []
                for r in batch.reviews:
                    p, ev = demo_predict(r.text, r.rating)
                    demo_preds.append(p)
                    demo_ev.append(ev)
                if k == "MARBERT" and batch.model in ("optimized","compare","hybrid","audit"):
                    out["InsightAI"] = demo_preds
                    if mode in ("hybrid","audit"):
                        out["InsightAI Pro"] = demo_preds
                        evidence = demo_ev
                    if batch.model in ("optimized","hybrid"):
                        continue
                out[k] = demo_preds
                continue
            if k not in models:
                local_dir = root/paths[k]
                hf_source = str(local_dir) if local_dir.exists() else meta[k]["hf_path"]
                runner=SingleModelInference({"hf_path":hf_source},
                    str(root/f"checkpoints/{k}_best.pt"),meta[k]["best_threshold"],device="cpu")
                runner.load()
                models[k]=runner
            if k=="MARBERT" and batch.model in ("optimized","compare","hybrid","audit"):
                out["InsightAI"]=[]
                for i in range(0,len(df),8):
                    a,s=models[k].predict_batch(df.clean_text.iloc[i:i+8].tolist())
                    if mode in ("hybrid","audit"):
                        texts=df.review_text.iloc[i:i+8].tolist()
                        prior=np.stack([topic_scores(x) for x in texts])
                        blended=(a+prior)/2
                        for text,guess,probs in zip(texts,decode(blended,s,.65,.5),blended):
                            revised,spans=refine(text,guess)
                            use=len(spans)>1
                            final=revised if use else guess
                            out["InsightAI Pro"].append(final)
                            evidence.append(dict(scores={k:round(float(probs[ASPECTS.index(k)]),3) for k in final},
                                spans=spans if use else [],fallback=bool(not use and max(probs)<.65)))
                    out["InsightAI"].extend(decode(a,s,config["threshold"],config["margin"]))
                if batch.model in ("optimized","hybrid"):
                    continue
            preds=models[k].predict_dataframe(df,batch_size=8)
            out[k]=[p["aspect_sentiments"] for p in preds]
    if mode=="hybrid":
        del out["InsightAI"]
    if mode in ("hybrid","audit"):
        return {"predictions":out,"evidence":evidence}
    return out

