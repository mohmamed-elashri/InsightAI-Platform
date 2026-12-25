from lab_server import app,root,Batch,lock,FileResponse,HTTPException,predict_lab
from gpu_predict import predict_gpu
from fastapi.responses import HTMLResponse
from pathlib import Path
import json

@app.get('/gpu',response_class=HTMLResponse)
def gpu_page():
    page=(root/'dashboard.html').read_text(encoding='utf8')
    return page.replace("location.port==='8769'","true").replace("/lab-results","/gpu-results").replace("'/lab'","'/gpu-predict'").replace('value="lab">InsightAI Lab','value="lab">InsightAI GPU').replace('قارن Lab وPro','قارن GPU وLab').replace('Compare Lab and Pro','Compare GPU and Lab').replace("InsightAI Lab · ","InsightAI GPU · ").replace("InsightAI · Review Studio","InsightAI · CUDA Studio").replace("$('model').value=selected","$('model').value=selected==='audit'?'labCompare':selected")

@app.get('/gpu-results')
def gpu_results():
    p = root/'benchmarks/cuda_metrics.json'
    return FileResponse(p if p.exists() else root/'lab/cuda/metrics.json')

@app.post('/gpu-predict')
def compare_cuda(batch:Batch):
    texts=[r.text.strip() for r in batch.reviews]
    if not all(texts):raise HTTPException(422,'Empty review')
    with lock:
        result={'InsightAI GPU':predict_gpu(texts)}
        if batch.model=='audit':
            result['InsightAI Lab']=predict_lab(texts)
    return result
