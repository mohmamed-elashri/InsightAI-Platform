from train_lab import TwoStage,load,torch,AutoTokenizer,Path,json,np,clean_text,decode
from clauses import topic_scores
from functools import lru_cache
@lru_cache(maxsize=1)
def init_lab():
    cfg=json.loads(Path('lab_config.json').read_text())
    net=load()
    stage=TwoStage(net)
    stage.load_state_dict(torch.load('checkpoints/InsightLab.pt',map_location='cpu',mmap=True,weights_only=True))
    net.encoder.encoder.layer=net.encoder.encoder.layer[:-1]
    return AutoTokenizer.from_pretrained('MARBERT'),net.encoder.eval(),stage.eval(),cfg

@torch.inference_mode()
def predict_lab(texts):
    tok,enc,stage,cfg=init_lab()
    result=[]
    for i in range(0,len(texts),16):
        batch=texts[i:i+16]
        inp=tok([clean_text(x) for x in batch],return_tensors='pt',max_length=256,truncation=True,padding=True)
        h=enc(**inp).last_hidden_state
        a,s=stage(h,inp.attention_mask.bool())
        w=cfg['weight']
        probs=a.sigmoid().numpy()*(1-w)+w*np.stack([topic_scores(x) for x in batch])
        result.extend(decode(probs,s.softmax(-1).numpy(),cfg['threshold'],cfg['gap']))
    return result
