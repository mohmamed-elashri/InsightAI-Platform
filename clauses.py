import re, math
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np

def normalize(text):
    text=re.sub('[ً-ْـٰ]','',str(text).lower()).translate(str.maketrans('أإآىة','ااايه'))
    return ' '.join(re.findall('[ء-يa-z]+',text))

@lru_cache(maxsize=1)
def weights():
    p=Path(__file__).with_name('polarity.npz')
    if not p.exists():
        return {},0.0
    with np.load(p,allow_pickle=False) as d:
        return dict(zip(d['terms'],zip(d['idf'],d['weights']))),float(d['bias'])

def polarity(text):
    terms,bias=weights()
    counts=Counter()
    for word in normalize(text).split():
        w=' '+word+' '
        for n in range(2,min(5,len(w))+1):
            counts.update(w[i:i+n] for i in range(len(w)-n+1))
    vals=[((1+math.log(c))*terms[k][0],terms[k][1]) for k,c in counts.items() if k in terms]
    return 1/(1+math.exp(-bias-sum(x*y for x,y in vals)/(math.sqrt(sum(x*x for x,y in vals)) or 1)))

TOPICS={
 'food':'اكل اكله اكلهم اكلهم طعم طعمه طعمها بيتزا برجر سندوتش وجبه قهوه فراخ لحمه مشروبات food taste pizza',
 'service':'خدمه تعامل موظفين جرسون ويتر طاقم استقبال ستاف service staff',
 'price':'سعر اسعار سعره سعرها تكلفه price prices',
 'delivery':'توصيل دليفري ديليفري شحن مندوب delivery',
 'cleanliness':'نظافه نظيف نظيفه نضيف نضيفه وسخ وسخه متسخ clean dirty',
 'ambiance':'اجواء جو ديكور قعده موسيقي اضاءة ambiance atmosphere',
 'app_experience':'تطبيق ابلكيشن برنامج app application'}
LOOKUP={normalize(w):k for k,v in TOPICS.items() for w in v.split()}
POS=set(normalize('جيد جيده ممتاز ممتازة رائع رائعة تحفة جميل جميلة لذيذ لذيذة حلو حلوة سريع سريعة كويس كويسة محترم محترمة مناسب مناسبة معقول معقولة رخيص رخيصة نضيف نضيفة نظيف نظيفة great good fast').split())
NEG=set(normalize('سيئ سيء سيئة وحش وحشة زبالة بطيء بطئ بطيئة بطيئ بطيئه غالي غالية غاليه مبالغ اتأخر متأخر متأخرة وسخ وسخة سيئه رديء رديئة bad slow expensive').split())
def topic_of(w):
    for form in (w,w.removeprefix('و'),w.removeprefix('و').removeprefix('ال')):
        if form in LOOKUP:
            return LOOKUP[form]

def refine(text,base):
    # Only override short reviews with explicit, unambiguous aspect anchors.
    if len(text.split())>32:
        return base,[]
    pieces=re.split(r'[,،؛;.!؟\n]+|\s+(?:بس|لكن|ولكن|انما|إنما|but|و)\s+',text,flags=re.I)
    parts=[]
    for piece in pieces:
        current=[]
        for word in piece.split():
            norm=normalize(word)
            if len(current)>=2 and norm.startswith('و') and topic_of(norm[1:]):
                parts.append(' '.join(current))
                current=[]
            current.append(word)
        if current:
            parts.append(' '.join(current))
    overrides={}
    evidence=[]
    for part in parts:
        words=normalize(part).split()
        topics={topic_of(w) for w in words}-{None}
        if len(topics)!=1 or len(words)>12:
            return base,[]
        k=topics.pop()
        votes=set()
        for i,w in enumerate(words):
            if w in POS|NEG:
                negated=any(x in {'مش','مو','غير','ليس','مشّ','not','مافيش','مفيش'} for x in words[max(0,i-2):i])
                votes.add((w in POS)!=negated)
        prob=polarity(part)
        if len(votes)>1 or k in overrides:
            return base,[]
        if votes:
            pos=votes.pop()
            source='cue'
        elif len(parts)>1 and abs(prob-.5)>.32 and len(words)>1:
            pos=prob>.5
            source='classifier'
        else:
            return base,[]
        overrides[k]='positive' if pos else 'negative'
        evidence.append(dict(topic=k,span=part,source=source,sentiment=overrides[k]))
    if not overrides:
        return base,[]
    return overrides,evidence

@lru_cache(maxsize=1)
def topic_weights():
    p=Path(__file__).with_name('topics.npz')
    if not p.exists():
        return None
    with np.load(p,allow_pickle=False) as d:
        return dict(zip(d['terms'],zip(d['idf'],d['weights']))),d['bias']

ASPECT_ORDER=('food','service','price','cleanliness','delivery','ambiance','app_experience','general','none')

def topic_scores(text):
    loaded=topic_weights()
    if loaded is None:
        words=normalize(text).split()
        hits={topic_of(w) for w in words}-{None}
        scores=np.full(len(ASPECT_ORDER),0.08,dtype=np.float32)
        for h in hits:
            if h in ASPECT_ORDER:
                scores[ASPECT_ORDER.index(h)]=0.85
        if not hits:
            scores[ASPECT_ORDER.index('general')]=0.65
        return scores
    terms,bias=loaded
    counts=Counter()
    for word in normalize(text).split():
        w=' '+word+' '
        for n in range(2,min(5,len(w))+1):
            counts.update(w[i:i+n] for i in range(len(w)-n+1))
    vals=[((1+math.log(c))*terms[k][0],terms[k][1]) for k,c in counts.items() if k in terms]
    logits=bias+sum(x*y for x,y in vals)/(math.sqrt(sum(x*x for x,y in vals)) or 1)
    return 1/(1+np.exp(-logits))

def demo_predict(text,rating=3):
    """Lightweight Arabic lexicon + clause-level fallback when neural .pt weights are absent."""
    revised,spans=refine(text,{})
    if revised:
        probs=topic_scores(text)
        return revised,dict(
            scores={k:round(float(probs[ASPECT_ORDER.index(k)]),3) for k in revised},
            spans=spans,
            fallback=False,
            mode='demo'
        )
    words=normalize(text).split()
    hits=[topic_of(w) for w in words]
    topics=[]
    for t in hits:
        if t and t not in topics:
            topics.append(t)
    pos_votes=0
    neg_votes=0
    for i,w in enumerate(words):
        if w in POS|NEG:
            negated=any(x in {'مش','مو','غير','ليس','مشّ','not','مافيش','مفيش'} for x in words[max(0,i-2):i])
            is_pos=(w in POS)!=negated
            if is_pos:
                pos_votes+=1
            else:
                neg_votes+=1
    if pos_votes>neg_votes:
        sent='positive'
    elif neg_votes>pos_votes:
        sent='negative'
    elif rating>=4:
        sent='positive'
    elif rating<=2:
        sent='negative'
    else:
        sent='neutral'
    chosen=topics if topics else ['general']
    pred={k:sent for k in chosen}
    probs=topic_scores(text)
    return pred,dict(
        scores={k:round(float(probs[ASPECT_ORDER.index(k)]),3) for k in pred},
        spans=[],
        fallback=not bool(topics),
        mode='demo'
    )
