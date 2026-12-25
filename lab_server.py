from app import app,root,Batch,analyze,lock,FileResponse,HTTPException
from lab_predict import predict_lab
@app.post('/lab')
def lab(batch:Batch):
    texts=[r.text.strip() for r in batch.reviews]
    if not all(texts):raise HTTPException(422,'Empty review')
    with lock:
        predictions=predict_lab(texts)
    response={'InsightAI Lab':predictions}
    if batch.model=='audit':
        response.update(analyze(batch.model_copy(update={'model':'hybrid'}))['predictions'])
    return response
@app.get('/fresh')
def fresh():
    return FileResponse(root/'fresh.csv',filename='fresh.csv')
@app.get('/lab-results')
def results():
    return FileResponse(root/'lab_report.json')
