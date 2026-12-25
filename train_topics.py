import json,sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from clauses import normalize
from calibrate import ASPECTS
df=pd.read_excel(Path(sys.argv[1])/'train_fixed.xlsx')
texts=[normalize(x) for x in df.review_text]
vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),sublinear_tf=True,min_df=2)
X=vec.fit_transform(texts)
labels=[json.loads(s) for s in df.aspect_sentiments]
models=[LogisticRegression(C=8,max_iter=500,class_weight='balanced').fit(X,[int(k in v) for v in labels]) for k in ASPECTS]
np.savez_compressed('topics.npz',terms=vec.get_feature_names_out().astype(str),idf=vec.idf_,weights=np.stack([m.coef_[0] for m in models],axis=1),bias=np.array([m.intercept_[0] for m in models]))
from clauses import topic_scores
assert np.allclose(np.stack([topic_scores(x) for x in texts]),np.column_stack([m.predict_proba(X)[:,1] for m in models]))
