"""Train a small clause polarity classifier using only consistently labeled training rows."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
from clauses import normalize
def build():
    return make_pipeline(TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),sublinear_tf=True,min_df=2),
                         LogisticRegression(C=7,class_weight='balanced',max_iter=500))
if __name__=='__main__':
    df=pd.read_excel(Path(sys.argv[1])/'train_fixed.xlsx')
    samples={}
    for text,labels in zip(df.review_text,df.aspect_sentiments):
        key=normalize(text)
        if key:
            samples.setdefault(key,set()).update(json.loads(labels).values())
    pairs=[(k,int('positive' in v)) for k,v in samples.items() if len(v)==1 and 'neutral' not in v]
    X,y=zip(*pairs)
    pipe=build()
    pred=cross_val_predict(pipe,X,y,cv=StratifiedKFold(5,shuffle=True,random_state=42))
    stats={'samples':len(y),'macro_f1':f1_score(y,pred,average='macro')}
    print(stats)
    pipe.fit(X,y)
    vec,clf=pipe.steps[0][1],pipe.steps[1][1]
    from scipy.special import expit
    assert np.allclose(expit(vec.transform(X)@clf.coef_[0]+clf.intercept_[0]),pipe.predict_proba(X)[:,1])
    np.savez_compressed('polarity.npz',terms=vec.get_feature_names_out().astype(str),idf=vec.idf_,weights=clf.coef_[0],bias=clf.intercept_[0])
    Path('polarity.json').write_text(json.dumps(stats,indent=2))
