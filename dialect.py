import json,re
from pathlib import Path
from clauses import normalize,topic_of,POS,NEG
CUES=json.loads(Path(__file__).with_name('expressions.json').read_text(encoding='utf8'))
EXTRA={'معامله':'service','اسلوب':'service','طاقم':'service','سيرفيس':'service','مذاق':'food','فراخ':'food','سندوتش':'food','ساندوتش':'food','شاورما':'food','كفته':'food','مكرونه':'food','ابليكيشن':'app_experience','ابليكيشنز':'app_experience','تكلفه':'price','حمام':'cleanliness','دليفري':'delivery'}
def aspect(w):
    w=w.removeprefix('و').removeprefix('ال')
    return topic_of(w) or EXTRA.get(w)
def explain(text):
    if len(text.split())>30 or re.search(r'🙃|😂|🤣|يا سلام|يا سلا|برافو|شكرا جدا|احلي حاجه|هو ده|مش بس|يا ريت|ياريت|\?',text):
        return []
    spans=[]
    for clause in re.split(r'[,،؛;.!؟\n]+|\s+(?:بس|لكن|ولكن|انما|إنما|مع ان|رغم ان|و|but)\s+',text,flags=re.I):
        current=[]
        for w in clause.split():
            n=normalize(w)
            if len(current)>1 and n.startswith('و') and aspect(n[1:]):
                spans.append(' '.join(current));current=[]
            current.append(w)
        if current:spans.append(' '.join(current))
    out={}
    for span in spans:
        words=normalize(span).split()
        kinds={aspect(w) for w in words}-{None}
        if 'price' in kinds and ('سعر' in words or 'السعر' in words) and words[0] in ['سعر','السعر']:
            kinds={'price'}
        if len(kinds)!=1 or not 2<=len(words)<=10:return []
        k=kinds.pop()
        if k in out:return []
        hits=set()
        for i,w in enumerate(words):
            cue=next((p for n in [3,2,1] if (p:=' '.join(words[i:i+n])) in CUES),None)
            if not cue and w not in POS|NEG:continue
            neg=words[max(0,i-2):i]
            flipped=any(v in ['مش','مو','غير','ليس','ما','not','ولا','مشكلته'] for v in neg)
            positive=CUES[cue]=='positive' if cue else w in POS
            if flipped and not positive:return []
            hits.add(positive!=flipped)
        if len(hits)!=1:return []
        out[k]=dict(topic=k,span=span,source='cue',sentiment='positive' if hits.pop() else 'negative')
    return list(out.values())

def enhance(text,base,evidence):
    spans=explain(text)
    pred={x['topic']:x['sentiment'] for x in spans}
    if spans:
        return pred,dict(spans=spans,scores={},fallback=False)
    if re.search(r'🙃|😂|🤣|يا سلام|برافو|يا سلا',text):
        return base,dict(evidence,fallback=True)
    return base,evidence
