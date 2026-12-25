from pathlib import Path
from clauses import refine
from calibrate import decode,score
from cleaning import clean_text
import sys,json,numpy as np,pandas as pd
data=Path(sys.argv[1])
df=pd.read_excel(data/'validation_fixed.xlsx')
df['key']=df.review_text.apply(clean_text)
train=set(pd.read_excel(data/'train_fixed.xlsx').review_text.apply(clean_text))
df=df[~df.key.isin(train)].drop_duplicates('key').sample(frac=1,random_state=42)
d=np.load('MARBERT.npz')
assert list(d['gold'])==list(df.aspect_sentiments)
gold=list(map(json.loads,d['gold']))
base=decode(d['a'],d['s'],.65,.15)
new=[refine(x,y)[0] for x,y in zip(df.review_text,base)]
print('changed',sum(x!=y for x,y in zip(base,new)))
for subset in [range(310),range(310,len(df))]:
    for group in [list(subset),[i for i in subset if {'positive','negative'}<=set(gold[i].values())]]:
        print(len(group))
        if group:
            for pred in [base,new]:
                print(score([gold[i] for i in group],[pred[i] for i in group]))
from clauses import topic_scores
prior=np.stack([topic_scores(x) for x in df.review_text])
opts=[]
for w in [0,.1,.2,.3,.4,.5]:
    candidates=[]
    for th in [.55,.6,.65,.7,.75,.8]:
        for margin in [.1,.15,.2,.3,.5]:
            guesses=decode((1-w)*d['a'][:310]+w*prior[:310],d['s'][:310],th,margin)
            candidates.append((score(gold[:310],guesses)['f1'],w,th,margin))
    opts.append(max(candidates))
print(opts)
_,w,th,margin=max(opts)
pred=decode((1-w)*d['a']+w*prior,d['s'],th,margin)
mixed=[refine(x,y)[0] if len(refine(x,y)[1])>1 else y for x,y in zip(df.review_text,pred)]
for p in (pred,mixed):
    print(score(gold[310:],p[310:]))
