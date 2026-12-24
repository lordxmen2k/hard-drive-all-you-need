import re, json, numpy as np
from lexicon.bond import salt, rotl

vocab=json.load(open("data/qa_vocab.json")); stoi={w:i for i,w in enumerate(vocab)}
marks=np.load("data/qa_marks.npy"); tr=np.load("data/qa_tr.npy"); V=len(vocab)
uni=np.bincount(tr,minlength=V).astype(np.float64)+1.0; P0=uni/uni.sum()
tf={k:np.load(f"data/qa_fwd{k}.npz") for k in range(1,6)}
trv={k:np.load(f"data/qa_rev{k}.npz") for k in range(5,9)}

def bond(ids):
    k=len(ids); b=np.uint64(salt(k))
    for i,w in enumerate(reversed(ids)):
        b = b ^ np.uint64(rotl(np.uint64(marks[w]), i))
    return b

def lookup(tab, key):
    U=tab['U']; i=int(np.searchsorted(U,key))
    if i>=len(U) or U[i]!=key: return None
    s=int(tab['kstart'][i]); e=s+int(tab['klen'][i])
    return tab['kw'][s:e], tab['kc'][s:e], float(tab['tot'][i])

def apply_quorum(p, w, c, tot):
    D=np.where(c==1,0.75,np.where(c==2,1.0,1.5))
    p*=float(D.sum())/tot
    np.add.at(p, w, np.maximum(c-D,0)/tot)
    return p

def p_fwd(ctx):
    p=P0.copy()
    for r in range(1,min(5,len(ctx))+1):
        res=lookup(tf[r], bond(ctx[-r:]))
        if res: p=apply_quorum(p, *res)
    return p

def p_rev(ctx):
    k=len(ctx)
    if k not in trv: return None
    res=lookup(trv[k], bond(ctx))
    if not res: return None
    p=P0.copy(); return apply_quorum(p, *res)

def top(p, skip=("the","a","an","of",".",",",";","?","!",":","is","and","in","to","(")):
    p=p.copy()
    for s in skip:
        if s in stoi: p[stoi[s]]=0
    i=int(np.argmax(p)); return vocab[i], float(p[i]/max(p.sum(),1e-12))

CAP=set("paris rome tokyo beijing london berlin madrid lisbon moscow cairo nairobi ottawa canberra brasilia buenos mexico delhi kabul algiers bogota caracas havana copenhagen tallinn accra athens budapest tehran kingston vilnius valletta lusaka harare dodoma kampala kigali bamako niamey dakar abuja luanda maputo windhoek gaborone maseru mbabane kathmandu thimphu dhaka colombo male islamabad riyadh doha kuwait manama muscat sanaa amman beirut damascus baghdad ankara tirana skopje podgorica sarajevo zagreb ljubljana bratislava warsaw prague vienna bern brussels amsterdam luxembourg dublin reykjavik oslo stockholm helsinki".split())
COU=set("afghanistan algeria argentina australia austria bahrain bangladesh belgium bosnia botswana brazil bulgaria cambodia cameroon canada chad chile china colombia croatia cuba cyprus denmark ecuador egypt estonia ethiopia fiji finland france georgia germany ghana greece hungary iceland india indonesia iran iraq ireland israel italy jamaica japan jordan kazakhstan kenya kuwait laos latvia lebanon lithuania luxembourg madagascar malawi malaysia mali malta mexico moldova mongolia morocco mozambique myanmar namibia nepal netherlands nigeria norway oman pakistan panama paraguay peru philippines poland portugal qatar romania russia rwanda senegal serbia singapore slovakia slovenia somalia spain sudan sweden switzerland syria taiwan tajikistan tanzania thailand togo tunisia turkey uganda ukraine uruguay uzbekistan vanuatu venezuela vietnam yemen zambia zimbabwe".split())
low=open("data/simplewiki_lead.txt").read().lower()
pairs={}
for m in re.finditer(r"(?:^|\.\s|\s)the capital (?:city )?of ([a-z]+) is ([a-z]+)", low):
    e,a=m.group(1),m.group(2)
    if e in COU and a in CAP: pairs.setdefault((e,a), "the capital of %s is %s"%(e,a))
for m in re.finditer(r"([a-z]+) is the capital (?:city |and largest city |and most populous city |and biggest city )?of ([a-z]+)", low):
    a,e=m.group(1),m.group(2)
    if e in COU and a in CAP: pairs.setdefault((e,a), "%s is the capital ... of %s"%(a,e))
print("QA pairs:", len(pairs), sorted(pairs))
R="capital"
def probes(e):
    out={}
    out["fwd:the capital of E is"]=["the",R,"of",e,"is"]
    out["rev:is the capital of E"]=list(reversed(["is","the",R,"of",e]))
    out["rev:is the capital city of E"]=list(reversed(["is","the",R,"city","of",e]))
    out["rev:is the capital and largest city of E"]=list(reversed(["is","the",R,"and","largest","city","of",e]))
    out["rev:is the capital and biggest city of E"]=list(reversed(["is","the",R,"and","biggest","city","of",e]))
    out["rev:is the capital and most populous city of E"]=list(reversed(["is","the",R,"and","most","populous","city","of",e]))
    return out
def ids(ws):
    return [stoi.get(w,0) for w in ws]
res=[]; ok=0; ab=0
for (e,a),frame in sorted(pairs.items()):
    best=None
    for name,pr in probes(e).items():
        seq=ids(pr)
        if name.startswith("fwd"): p=p_fwd(seq); name_ok=True
        else: p=p_rev(seq)
        if p is None: continue
        w,s=top(p)
        if best is None or s>best[2]: best=(w,s,name)
    if best is None: best=("?",0.0,"none")
    right = best[0]==a
    ok+=right
    if not right and best[1]<0.2: ab+=1
    res.append((e,a,best[0],best[1],best[2],right))
    print("%-13s exp %-10s got %-12s %.2f  %s"%(e,a,best[0],best[1],best[2]))
print("correct",ok,"of",len(res),"; abstain-if-threshold .2 would save:",ab)
