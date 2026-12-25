import torch, json, random, sys, time, os
from pathlib import Path
from cleaning import clean_text
import pandas as pd
from model import ASPECTS,SENTIMENTS,ABSAModel,AutoTokenizer
torch.set_num_threads(6)
path=Path('lab')
def prepare():
    folder=Path(os.environ.get('INSIGHTAI_DATA_DIR','data'))
    def read(split):
        df=pd.read_excel(folder/(split+'_fixed.xlsx'))
        df['text']=df.review_text.apply(clean_text)
        df['labels']=df.aspect_sentiments.apply(json.loads)
        assert all(set(a)==set(b) and set(a)<=set(ASPECTS) and set(a.values())<=set(SENTIMENTS) for a,b in zip(df.labels,df.aspects.apply(json.loads)))
        return df
    train=read('train'); val=read('validation')
    conflicts=train.groupby('text').aspect_sentiments.nunique()
    train=train[~train.text.isin(conflicts[conflicts>1].index)&(train.text!='')].drop_duplicates('text')
    val=val[~val.text.isin(train.text)].drop_duplicates('text').sample(frac=1,random_state=42)
    assert len(val)==465
    dev=pd.read_csv('development.csv')
    dev=dev.groupby('category').sample(n=54,random_state=23)
    aux=list(zip(dev.review_text,dev.expected.apply(json.loads)))
    for k,nouns in zip(ASPECTS[:7],['الوجبات,المشروبات','خدمة الزباين,الاستقبال','الأسعار,قائمة الأسعار','نظافة المطعم,التعقيم','الشحن,التوصيل','الجو,الديكور','الأبلكيشن,البرنامج']):
        for noun in nouns.split(','):
            for q in ['عندي استفسار عن {}','محتاج معلومات عن {} لو سمحت','مين أسأله عن {}؟','ممكن تفاصيل {}']:
                aux.append((q.format(noun),{k:'neutral'}))
    seen=set(train.text)|set(val.text)
    records=[(x,y,'train') for x,y in zip(train.text,train.labels)]
    for x,y in aux:
        key=clean_text(x)
        if key and key not in seen:
            records.append((key,y,'aux'));seen.add(key)
    records.extend((x,y,'val') for x,y in zip(val.text,val.labels))
    print('counts',len(train),len(records)-len(train)-len(val),len(val),'conflicts',sum(conflicts>1),flush=True)
    return records
def load():
    net=ABSAModel('MARBERT',freeze_layers=0)
    net.load_state_dict(torch.load('checkpoints/MARBERT_best.pt',map_location='cpu',weights_only=True,mmap=True))
    return net.eval()
if __name__=='__main__':
    rows=prepare()
    net=load()
    tok=AutoTokenizer.from_pretrained('MARBERT')
    enc=tok([x for x,y,z in rows],max_length=256,truncation=True,padding=False)
    order=sorted(range(len(rows)),key=lambda i:len(enc['input_ids'][i]))
    last=net.encoder.encoder.layer[-1]
    saved=[]
    hook=last.register_forward_pre_hook(lambda m,args:saved.append(args[0].detach()))
    cache=[None]*len(rows)
    start=time.time()
    with torch.no_grad():
        for j in range(0,len(rows),16):
            ids=order[j:j+16]
            inputs=tok.pad([{'input_ids':enc['input_ids'][i]} for i in ids],return_tensors='pt')
            a,s=net(inputs.input_ids,inputs.attention_mask)
            h=saved.pop()
            for i,idx in enumerate(ids):
                n=len(enc['input_ids'][idx])
                cache[idx]=h[i,:n].half().clone()
            if j%320==0:print(j,round(time.time()-start,1),flush=True)
    torch.save(dict(h=cache,gold=[y for x,y,z in rows],split=[z for x,y,z in rows]),path/'features.pt')
    print('cached',time.time()-start)
