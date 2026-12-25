from smoke import post
from calibrate import score
import pandas as pd,json,sys
from pathlib import Path
from cleaning import clean_text
data=Path(sys.argv[1])
df=pd.read_excel(data/'validation_fixed.xlsx')
df['key']=df.review_text.apply(clean_text)
train=set(pd.read_excel(data/'train_fixed.xlsx').review_text.apply(clean_text))
df=df[~df.key.isin(train)].drop_duplicates('key').sample(frac=1,random_state=42).iloc[310:]
reviews=[dict(text=r.review_text,rating=int(r.star_rating)) for r in df.itertuples()]
print(len(reviews),max(len(r['text']) for r in reviews),flush=True)
gold=list(map(json.loads,df.aspect_sentiments))
for m in ['hybrid','optimized']:
    out=post('analyze',json.dumps(dict(reviews=reviews,model=m)).encode(),'application/json')
    if m=="hybrid": out=out["predictions"]
    print(m,score(gold,list(out.values())[0]),flush=True)
