from train_lab import TwoStage,torch,nn,F,prepare,load,AutoTokenizer,ASPECTS,SENTIMENTS,Path,np,json,random,time,decode,score
from clauses import topic_scores
from select_lab import validation,evaluate
import math,os
root=Path('lab/cuda')
root.mkdir(parents=True,exist_ok=True)

class FullModel(nn.Module):
    def __init__(self):
        super().__init__()
        base=load()
        self.stage=TwoStage(base)
        self.encoder=base.encoder
        self.encoder.encoder.layer=self.encoder.encoder.layer[:-1]
        self.encoder.pooler=None
        assert len(self.encoder.encoder.layer)==11
    def forward(self,ids,mask):
        h=self.encoder(input_ids=ids,attention_mask=mask).last_hidden_state
        return self.stage(h,mask.bool())

def tune(a,s,prior,gold):
    best=-1
    for w in [0,.25,.5]:
        blended=a*(1-w)+prior*w
        for th in [.3,.4,.5,.6,.7]:
            for gap in [.25,.5,1.]:
                pred=decode(blended,s,th,gap)
                m=evaluate(gold,pred)
                quality=.5*(m['f1']+m['exact']/len(gold))
                if quality>best:
                    best=quality
                    cfg=dict(weight=w,threshold=th,gap=gap,dev=m,selection_score=quality)
    return cfg

def train():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required. No CPU training fallback.')
    device='cuda:0'
    print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0),torch.cuda.get_device_capability(),flush=True)
    torch.manual_seed(42);random.seed(42)
    assert torch.cuda.is_bf16_supported()
    test=torch.randn(256,256,device=device,dtype=torch.bfloat16)
    print('cuda matmul',float((test@test.T).float().mean()))
    rows=prepare()
    val=next(i for i,r in enumerate(rows) if r[2]=='val')
    raw,gold=validation()
    assert gold==[x[1] for x in rows[val:]]
    prior=np.stack([topic_scores(x) for x in raw[:310]])
    tok=AutoTokenizer.from_pretrained('MARBERT')
    enc=tok([x for x,_,_ in rows[:val+310]],max_length=256,truncation=True,padding=False)
    lengths=[len(x) for x in enc['input_ids']]
    labels=torch.tensor([[SENTIMENTS.index(g[k]) if k in g else -100 for k in ASPECTS] for _,g,_ in rows],device=device)
    def batch(ids):
        pad=(max(lengths[i] for i in ids)+7)//8*8
        tokens=torch.tensor([enc['input_ids'][i]+[tok.pad_token_id]*(pad-lengths[i]) for i in ids],device=device)
        return tokens,tokens.ne(tok.pad_token_id).long()
    net=FullModel().to(device)
    assert all(p.is_cuda for p in net.parameters())
    groups=[(net.encoder.embeddings,2e-6)]
    groups.extend((layer,4e-6 if i<6 else 8e-6) for i,layer in enumerate(net.encoder.encoder.layer))
    stage=net.stage
    groups.extend([(stage.block,1.2e-5),(stage.shared,3e-5),(stage.detect,1.5e-4),(stage.sent,1e-4),(stage.query,4e-4),(stage.local,4e-4)])
    params=[dict(params=list(module.parameters()),lr=lr) for module,lr in groups]
    assert {id(p) for par in params for p in par['params']}=={id(p) for p in net.parameters()}
    print('Trainable',sum(p.numel() for p in net.parameters()),flush=True)
    opt=torch.optim.AdamW(params,weight_decay=.01,fused=True)
    epochs=5
    bs=int(os.environ.get('GPU_BS','12'))
    accum=max(1,24//bs)
    updates=epochs*math.ceil(val/(bs*accum))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:min(1.,(step+1)/(.08*updates),max(.1,(updates-step)/(.92*updates))))
    weights=torch.tensor([1.,1.,1.8],device=device)
    start=time.time()
    best=-1
    stats=[]
    for epoch in range(epochs):
        net.train()
        order=sorted(range(val),key=lambda i:lengths[i]+random.random()*12)
        blocks=[order[i:i+bs*accum] for i in range(0,val,bs*accum)]
        random.shuffle(blocks)
        losses=[]
        for k,block in enumerate(blocks):
            opt.zero_grad(set_to_none=True)
            for j in range(0,len(block),bs):
                ids=block[j:j+bs]
                y=labels[ids]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    a,s=net(*batch(ids))
                    loss=(2*F.binary_cross_entropy_with_logits(a,(y!=-100).float())+
                          F.cross_entropy(s.flatten(0,1),y.flatten(),weight=weights,ignore_index=-100))
                (loss*len(ids)/len(block)).backward()
                losses.append(loss.detach())
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            if k==0:
                layers=list(net.encoder.encoder.layer)+[stage.block]
                assert all(layer.attention.self.query.weight.grad is not None for layer in layers)
                print('12 CUDA gradient checks passed',flush=True)
            opt.step();sched.step()
            if k%30==0:
                print('epoch',epoch+1,'update',k+1,'peak MiB',int(torch.cuda.max_memory_allocated()/2**20),'seconds',round(time.time()-start),flush=True)
        net.eval()
        with torch.inference_mode():
            a,s=zip(*(net(*batch(list(range(i,min(i+bs,val+310))))) for i in range(val,val+310,bs)))
            cfg=tune(torch.cat(a).sigmoid().cpu().numpy(),torch.cat(s).softmax(-1).cpu().numpy(),prior,gold[:310])
        cfg.update(epoch=epoch+1,train_loss=float(torch.stack(losses).mean()),seconds=round(time.time()-start,1),peak_MiB=int(torch.cuda.max_memory_allocated()/2**20),gpu=torch.cuda.get_device_name())
        stats.append(cfg)
        print(json.dumps(cfg),flush=True)
        if cfg['selection_score']>best:
            best=cfg['selection_score']
            torch.save(net.state_dict(),root/'pending.pt')
            os.replace(root/'pending.pt',root/'best.pt')
            (root/'best.json').write_text(json.dumps(cfg,indent=2))
        (root/'history.json').write_text(json.dumps(stats,indent=2))
    print('Completed',flush=True)
if __name__=='__main__':train()

