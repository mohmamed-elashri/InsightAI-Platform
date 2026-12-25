import numpy as np
import json
from pathlib import Path
ASPECTS='food service price cleanliness delivery ambiance app_experience general none'.split()
SENTIMENTS=['positive','negative','neutral']

def decode(a,s,threshold,margin):
    selected=(a>=threshold)&(a>=a.max(1,keepdims=True)-margin)
    selected[np.arange(len(a)),a.argmax(1)]=True
    selected[:,-1]&=~selected[:,:-1].any(1)
    labels=s.argmax(2)
    return [{ASPECTS[j]:SENTIMENTS[labels[i,j]] for j in np.flatnonzero(row)} for i,row in enumerate(selected)]

def score(gold,pred):
    tp=sum(len(g.items()&p.items()) for g,p in zip(gold,pred))
    count=sum(map(len,pred))
    actual=sum(map(len,gold))
    return dict(precision=tp/count,recall=tp/actual,f1=2*tp/(count+actual),extra=sum(len(p.keys()-g.keys()) for p,g in zip(pred,gold)))

if __name__=='__main__':
    import sys
    datasets=[np.load(k+'.npz') for k in ['MARBERT','CAMeLBERT-Mix'] if Path(k+'.npz').exists()]
    d=datasets[0]
    gold=list(map(json.loads,d['gold']))
    n=len(gold)*2//3
    assert all(np.array_equal(d['gold'],z['gold']) for z in datasets)
    print(n,len(gold)-n)
    for z in datasets:
        print(score(gold[:n],list(map(json.loads,z['old'][:n]))),np.percentile(z['a'],[5,50,75,90,95]))
    best=[]
    for w in ([1,.75,.5,.25,0] if len(datasets)>1 else [1]):
        a=w*d['a']+(1-w)*datasets[-1]['a']
        s=w*d['s']+(1-w)*datasets[-1]['s']
        opts=[]
        for th in [.5,.6,.65,.7,.75,.8,.85,.9,.95]:
            for gap in [1,.25,.15,.1,.05]:
                pred=decode(a[:n],s[:n],th,gap)
                opts.append((score(gold[:n],pred)['f1'],w,th,gap))
        best.append(max(opts))
        print(max(opts))
    if '--report' in sys.argv:
        _,w,th,gap=max(best)
        a=w*d['a']+(1-w)*datasets[-1]['a']
        s=w*d['s']+(1-w)*datasets[-1]['s']
        report=dict(tune=n,comparison=len(gold)-n,weight=w,threshold=th,margin=gap,
            original=score(gold[n:],list(map(json.loads,d['old'][n:]))),
            improved=score(gold[n:],decode(a[n:],s[n:],th,gap)))
        print(report)
        Path('evaluation.json').write_text(json.dumps(report,indent=2))
