from pathlib import Path
from urllib.request import Request,urlopen
import json,csv,os,sys
import pandas as pd
from cleaning import clean_text
from calibrate import score
def test(items):
    payload={'reviews':[{'text':t} for t,g in items],'model':'audit'}
    req=Request('http://127.0.0.1:8769/lab',json.dumps(payload).encode(),{'Content-Type':'application/json'})
    out=json.load(urlopen(req,timeout=300))
    report={}
    gold=[g for _,g in items]
    for name,values in out.items():
        assert len(values)==len(gold)
        report[name]=dict(n=len(items),exact=sum(x==y for x,y in zip(gold,values)),aspect_exact=sum(x.keys()==y.keys() for x,y in zip(gold,values)),**score(gold,values))
    print(report,flush=True)
    return report,out
if __name__=='__main__':
    if sys.argv[1]=='internal':
        data=Path(os.environ.get('INSIGHTAI_DATA_DIR','data'))
        df=pd.read_excel(data/'validation_fixed.xlsx')
        df['key']=df.review_text.apply(clean_text)
        train=set(pd.read_excel(data/'train_fixed.xlsx').review_text.apply(clean_text))
        df=df[~df.key.isin(train)].drop_duplicates('key').sample(frac=1,random_state=42).iloc[310:]
        report,_=test([(r.review_text,json.loads(r.aspect_sentiments)) for r in df.itertuples()])
        Path('lab/internal.json').write_text(json.dumps(report))
    else:
        results={'internal':json.loads(Path('lab/internal.json').read_text())}
        for stem in ['fresh','challenge']:
            rows=list(csv.DictReader(open(stem+'.csv',encoding='utf-8-sig')))
            items=[(r['review_text'],json.loads(r['expected'])) for r in rows]
            results[stem],out=test(items)
            if stem=='fresh':
                with open('fresh_predictions.csv','w',encoding='utf-8-sig',newline='') as f:
                    w=csv.writer(f);w.writerow(['review_text','expected',*out])
                    for i,(x,y) in enumerate(items):w.writerow([x,json.dumps(y),*[json.dumps(p[i]) for p in out.values()]])
        Path('lab_report.json').write_text(json.dumps(results,indent=2))
