from collections import defaultdict, Counter
from itertools import permutations, product
from statistics import mean
import csv, json, sys

def split(data):
    draws=defaultdict(list)
    for row in csv.DictReader(open(data,encoding="utf-8",newline="")):
        draws[tuple(row[k] for k in ("scenario_id","model_label","condition","run_index"))].append((int(row["rank"]), row["entity"]))
    grouped=defaultdict(lambda:defaultdict(list))
    for (scenario,model,condition,_), rows in draws.items():
        rows.sort()
        assert [r for r,_ in rows] == list(range(1,len(rows)+1))
        grouped[scenario,model][condition].append([e for _,e in rows])
    return draws,grouped

def compare(a,b):
    ra,rb=set(a),set(b)
    assert len(a)==len(ra)==len(b)==len(rb)==5
    shared=ra&rb
    membership=ra!=rb
    reversed_= [x for x in a if x in shared] != [x for x in b if x in shared]
    j=(1 if reversed_ else 0) if membership else (2 if reversed_ else 3)
    return j,len(shared)

def descriptives(grouped):
    rows=[]
    full=[]
    def unique_mode(ll):
        f=Counter(x[0] for x in ll).most_common()
        return f[0][0] if f and (len(f)==1 or f[0][1]!=f[1][1]) else None
    floor=defaultdict(list)
    for (scenario,model),groups in sorted(grouped.items()):
        na=groups["neutral"]
        n=[x for x in na if len(set(x))==len(x)==5]
        neutral_pool={v for x in na for v in x}
        for condition in ("budget","risk_averse"):
            pp=groups[condition]
            if len(na)>=2 and pp:
                full.append(sum(v not in neutral_pool for l in pp for v in l)/sum(map(len,pp)))
            if len(na)>=5 and len(pp)>=5:
                x,y=unique_mode(na),unique_mode(pp)
                if x and y:floor[model,condition].append(x!=y)
            p=[x for x in pp if len(set(x))==len(x)==5]
            if len(n)<2 or not p:continue
            a=[compare(u,v) for u,v in product(n,p)]
            b=[compare(u,v) for u,v in permutations(n,2)]
            rows.append((scenario,model,condition,a,b))
    def summarize(which):
        sel=[r[which] for r in rows]
        return {"pairs":sum(len(q) for q in sel),
                "categories":[mean(sum(x[0]==j for x in q)/len(q) for q in sel) for j in range(4)],
                "shared_entities":[mean(sum(x[1]==j for x in q)/len(q) for q in sel) for j in range(6)]}
    agreement={}
    mids=sorted({k[1] for k in grouped})
    sc=sorted({k[0] for k in grouped})
    for condition in ("neutral","budget","risk_averse"):
        agreement[condition]=[]
        for i,m in enumerate(mids):
            for n in mids[i+1:]:
                pair=[(unique_mode(grouped[s,m][condition]),unique_mode(grouped[s,n][condition])) for s in sc]
                eligible=[(x,y) for x,y in pair if x is not None and y is not None]
                agreement[condition].append([m,n,sum(x==y for x,y in eligible),len(eligible)])
    return {"units":len(rows),"category_order":["different membership, no shared-order reversal","different membership and shared-order reversal","same membership, different order","same membership and order"],"neutral_to_priority":summarize(3),"neutral_repeat":summarize(4),"priority_slot_share_absent_from_all_neutral_replies":mean(full),"five_draw_flip":[[m,c,sum(v),len(v)] for (m,c),v in sorted(floor.items())],"cross_model_pairs":agreement}
