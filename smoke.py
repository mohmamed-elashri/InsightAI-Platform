import json
from pathlib import Path
from urllib.request import Request, urlopen

def post(path, data, mime):
    req=Request("http://127.0.0.1:8767/"+path,data,{"Content-Type":mime})
    with urlopen(req,timeout=180) as response:
        return json.load(response)

if __name__=="__main__":
    rows=post("import",Path("sample.csv").read_bytes(),"text/csv")
    assert len(rows)==6
    out=post("analyze",json.dumps(dict(reviews=rows,model="compare")).encode(),"application/json")
    assert set(out)=={"InsightAI","MARBERT","CAMeLBERT-Mix"}
    for model,pred in out.items():
        assert len(pred)==len(rows)
        pairs=[(r["expected"],p) for r,p in zip(rows,pred)]
        hits=sum(len(a.items() & b.items()) for a,b in pairs)
        print(model,format(2*hits/sum(len(a)+len(b) for a,b in pairs),".1%"))