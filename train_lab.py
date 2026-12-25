from prepare_lab import *
import numpy as np
from torch import nn
import torch.nn.functional as F
from calibrate import decode,score

class TwoStage(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.block=net.encoder.encoder.layer[-1]
        self.shared=net.shared
        self.detect=net.aspect_head
        self.sent=net.sentiment_heads
        self.query=nn.Linear(768,9,bias=False)
        self.local=nn.Sequential(nn.Linear(768,96),nn.GELU(),nn.Dropout(.15),nn.Linear(96,3))
        self.drop=nn.Dropout(.12)
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)
    def forward(self,h,mask):
        penalty=(~mask).float()*-10000.
        h=self.block(h,attention_mask=penalty[:,None,None,:])
        pooled=(h*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
        shared=self.drop(self.shared(torch.cat((h[:,0],pooled),1)))
        aspects=self.detect(shared)
        scores=self.query(h).transpose(1,2)+penalty[:,None,:]
        context=torch.bmm(scores.softmax(2),h)
        sent=torch.stack([head(shared) for head in self.sent],dim=1)+self.local(context)
        return aspects,sent

def collate(xs):
    h=nn.utils.rnn.pad_sequence(xs,batch_first=True).float()
    return h,torch.arange(h.size(1))[None,:]<torch.tensor([len(x) for x in xs])[:,None]

def train():
    random.seed(42);torch.manual_seed(42)
    data=torch.load(path/'features.pt',weights_only=True,mmap=True)
    h=data['h'];gold=data['gold']
    val=data['split'].index('val')
    labels=torch.tensor([[SENTIMENTS.index(g[k]) if k in g else -100 for k in ASPECTS] for g in gold])
    model=TwoStage(load())
    groups=[{'params':m.parameters(),'lr':lr} for m,lr in [(model.block,1.2e-5),(model.shared,4e-5),(model.detect,1.8e-4),(model.sent,1e-4),(model.query,5e-4),(model.local,5e-4)]]
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    t=time.time()
    for epoch in range(5):
        model.train()
        order=sorted(range(val),key=lambda i:len(h[i])+random.random()*18)
        batches=[order[j:j+24] for j in range(0,len(order),24)]
        random.shuffle(batches)
        losses=[]
        for ids in batches:
            opt.zero_grad(set_to_none=True)
            a,s=model(*collate([h[i] for i in ids]))
            y=labels[ids]
            det=F.binary_cross_entropy_with_logits(a,(y!=-100).float())
            pol=F.cross_entropy(s.flatten(0,1),y.flatten(),weight=torch.tensor([1.,1.,1.8]),ignore_index=-100)
            loss=det*2+pol
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            a,s=zip(*(model(*collate(h[j:j+16])) for j in range(val,len(h),16)))
            a=torch.cat(a).sigmoid().numpy();s=torch.cat(s).softmax(-1).numpy()
            np.savez(path/f'e{epoch}.npz',a=a,s=s)
            torch.save(model.state_dict(),path/f'e{epoch}.pt')
            pp=decode(a[:310],s[:310],.5,1.)
            print(epoch,round(np.mean(losses),3),score(gold[val:val+310],pp),sum(x==y for x,y in zip(gold[val:],pp)),round(time.time()-t,1),flush=True)
if __name__=='__main__':train()
