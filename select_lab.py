from train_lab import *
from clauses import topic_scores,refine
from shutil import copyfile
def evaluate(gold,guesses):
    return dict(n=len(gold),exact=sum(x==y for x,y in zip(gold,guesses)),aspects_exact=sum(x.keys()==y.keys() for x,y in zip(gold,guesses)),**score(gold,guesses))
def validation():
    folder=Path(os.environ.get('INSIGHTAI_DATA_DIR','data'))
    df=pd.read_excel(folder/'validation_fixed.xlsx')
    df['key']=df.review_text.apply(clean_text)
    train=set(pd.read_excel(folder/'train_fixed.xlsx').review_text.apply(clean_text))
    df=df[~df.key.isin(train)].drop_duplicates('key').sample(frac=1,random_state=42)
    return df.review_text.tolist(),list(map(json.loads,df.aspect_sentiments))
def select():
    texts,gold=validation()
    prior=np.stack([topic_scores(t) for t in texts])
    original=np.load('MARBERT.npz')
    assert list(map(json.loads,original['gold']))==gold
    best=(-1,None)
    for epoch in range(5):
        d=np.load(path/f'e{epoch}.npz')
        opt=[]
        for weight in [0,.25,.5]:
            a=d['a'][:310]*(1-weight)+prior[:310]*weight
            for th in [.3,.4,.5,.6,.7]:
                for gap in [.25,.5,1.]:
                    p=decode(a,d['s'][:310],th,gap)
                    m=evaluate(gold[:310],p)
                    q=.5*(m['f1']+m['exact']/310)
                    opt.append(q)
                    if q>best[0]:
                        best=(q,dict(epoch=epoch,weight=weight,threshold=th,gap=gap,dev=m))
        print(epoch,max(opt))
    cfg=best[1]
    print(cfg)
    copyfile(path/('e%d.pt'%cfg['epoch']),'checkpoints/InsightLab.pt')
    Path('lab_config.json').write_text(json.dumps(cfg,indent=2))
    d=np.load(path/('e%d.npz'%cfg['epoch']))
    w=cfg['weight']
    pred=decode(d['a']*(1-w)+prior*w,d['s'],cfg['threshold'],cfg['gap'])
    pro=decode((original['a']+prior)*.5,original['s'],.65,.5)
    for i,x in enumerate(texts):
        y,spans=refine(x,pro[i])
        if len(spans)>1:pro[i]=y
    report={}
    for name,ids in [('all',range(310,465)),('single',[i for i in range(310,465) if len(gold[i])==1]),('multi',[i for i in range(310,465) if len(gold[i])>1])]:
        report[name]={k:evaluate([gold[i] for i in ids],[p[i] for i in ids]) for k,p in [('Pro',pro),('Lab',pred)]}
        print(name,report[name])
    Path('lab_internal.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':select()
