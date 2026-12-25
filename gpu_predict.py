from train_cuda import FullModel,root,torch,AutoTokenizer,Path,json,np,decode,topic_scores,validation,evaluate
from cleaning import clean_text
from functools import lru_cache
import csv

@lru_cache(maxsize=1)
def trained():
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    model=FullModel()
    model.load_state_dict(torch.load(root/'best.pt',mmap=True,map_location='cpu',weights_only=True))
    return model.eval().cuda(),AutoTokenizer.from_pretrained('MARBERT'),json.loads((root/'best.json').read_text())

@torch.inference_mode()
def predict_gpu(texts):
    model,tok,cfg=trained()
    results=[]
    for idx in range(0,len(texts),12):
        batch=texts[idx:idx+12]
        tokens=tok([clean_text(x) for x in batch],padding=True,max_length=256,truncation=True,return_tensors='pt').to('cuda')
        a,s=model(tokens.input_ids,tokens.attention_mask)
        w=cfg['weight']
        scores=(1-w)*a.sigmoid().cpu().numpy()+w*np.stack([topic_scores(t) for t in batch])
        results+=decode(scores,s.softmax(-1).cpu().numpy(),cfg['threshold'],cfg['gap'])
    return results

def benchmark():
    texts,gold=validation()
    report=json.loads(Path('lab_report.json').read_text())
    for name in ('internal','fresh','challenge'):
        if name=='internal':
            x,y=texts[310:],gold[310:]
        else:
            rows=list(csv.DictReader(open(name+'.csv',encoding='utf-8-sig')))
            x=[r['review_text'] for r in rows]
            y=[json.loads(r['expected']) for r in rows]
        pred=predict_gpu(x)
        stats=evaluate(y,pred)
        print(name,stats,flush=True)
        report[name]['InsightAI GPU']=stats
        if name=='internal':
            slices={}
            for k in (1,2,3):
                ids=[i for i,g in enumerate(y) if min(len(g),3)==k]
                slices[str(k)]=evaluate([y[i] for i in ids],[pred[i] for i in ids])
            (root/'by_aspects.json').write_text(json.dumps(slices,indent=2))
        else:
            with open(root/(name+'_gpu.csv'),'w',encoding='utf-8-sig',newline='') as f:
                writer=csv.writer(f)
                writer.writerow(['review_text','expected','gpu_prediction','exact'])
                for text,g,p in zip(x,y,pred):
                    writer.writerow([text,json.dumps(g),json.dumps(p),int(g==p)])
    (root/'metrics.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':benchmark()

