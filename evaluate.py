from app import *
import numpy as np
import sys
data=Path(sys.argv[1])
df=preprocess_dataframe(pd.read_excel(data/'validation_fixed.xlsx'))
train=set(preprocess_dataframe(pd.read_excel(data/'train_fixed.xlsx')).clean_text)
df=df[~df.clean_text.isin(train)].drop_duplicates('clean_text').sample(frac=1,random_state=42).reset_index(drop=True)
print(len(df),flush=True)
for k in paths:
    runner=SingleModelInference({"hf_path":str(root/paths[k])},str(root/f"checkpoints/{k}_best.pt"),meta[k]["best_threshold"],device="cpu")
    runner.load()
    a=[];s=[];old=[]
    for i in range(0,len(df),8):
        part=df.iloc[i:i+8]
        x,y=runner.predict_batch(part.clean_text.tolist())
        a.extend(x);s.extend(y)
        original=runner.predict_batch
        runner.predict_batch=lambda *args,**kwargs:(x,y)
        old.extend(p["aspect_sentiments"] for p in runner.predict_dataframe(part.drop(columns=['platform','business_category'])))
        runner.predict_batch=original
    np.savez(k+'.npz',a=a,s=s,old=[json.dumps(z) for z in old],gold=df.aspect_sentiments.to_numpy(dtype=str),rating=df.star_rating.to_numpy(dtype=float))
    print(k,flush=True)
