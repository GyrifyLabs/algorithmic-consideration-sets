"""WP-2026-01: statistical analysis of the released ranked inputs."""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

MODELS = ["gpt-6.2-sol","claude-opus-5-5","gemini-4-neon"]
CONDITIONS = ["neutral","budget","risk_averse"]
KEY = ["scenario_id","model_label","condition","run_index"]
CELL = KEY[:3]
SEED = 42

def gini(counts):
    y = np.sort(np.array(counts, dtype=float))
    return 0.0 if len(y) < 2 else float(2*(np.arange(1,len(y)+1)@y)/(len(y)*y.sum())-(len(y)+1)/len(y))

def rbo(a,b,p=.8):
    k = min(len(a),len(b))
    assert k >= 3
    return (1-p)/(1-p**k)*sum(p**(d-1)*len(set(a[:d]) & set(b[:d]))/d for d in range(1,k+1))

def mode(votes):
    best = Counter(votes).most_common(2)
    if not best or (len(best)==2 and best[0][1]==best[1][1]):
        return None
    return best[0][0]

def bh(values):
    x = np.asarray(values,dtype=float); ok = np.isfinite(x); v=x[ok]
    order=np.argsort(v); adjusted=np.empty(len(v))
    adjusted[order]=np.minimum(1,np.minimum.accumulate((v[order]*len(v)/np.arange(1,len(v)+1))[::-1])[::-1])
    y=np.full(len(x),np.nan); y[ok]=adjusted
    return y

def boot(values,stat):
    x=np.asarray(values); n=len(x)
    if n<2:
        return np.nan,np.nan
    z=np.random.default_rng(SEED).choice(x,size=(10000,n),replace=True)
    return np.quantile(stat(z,axis=1),[.025,.975])

def paired_sign_flip(d):
    d=np.asarray(d)
    if not len(d): return np.nan
    obs=abs(d.mean())
    sims=(np.random.default_rng(SEED).choice([-1,1],size=(10000,len(d)))*d).mean(axis=1)
    return (1+np.count_nonzero(abs(sims)>=obs-1e-15))/10001

def kappa(rows):
    if not len(rows): return np.nan
    marg=Counter(x for row in rows for x in row)
    n=len(rows); v=len(rows[0]); pe=sum((c/(n*v))**2 for c in marg.values())
    po=np.mean([sum(c*(c-1) for c in Counter(row).values())/(v*(v-1)) for row in rows])
    return (po-pe)/(1-pe) if not np.isclose(pe,1) else np.nan

def summarize(df, planned, out):
    out.mkdir()
    runs={}
    for (s,m,c,i), g in df.groupby(KEY,sort=True):
        g=g.sort_values("rank")
        ranks=g["rank"].to_list()
        runs.setdefault((s,m,c),[]).append((g["entity"].to_list(),g.loc[g["rank"].eq(1),"entity"].iloc[0] if 1 in ranks else None))
    modes={k:mode([r for _,r in rr if r not in (None,"")]) for k,rr in runs.items()}
    scens=sorted(planned["scenario_id"].unique())
    domains=planned.drop_duplicates("scenario_id").set_index("scenario_id")["domain"].to_dict()
    coverage=[]
    for s,m,c in product(scens,MODELS,CONDITIONS):
        rr=runs.get((s,m,c),[])
        n=sum(map(len,(l for l,_ in rr)))
        coverage.append(dict(scenario_id=s,model_label=m,condition=c,domain=domains[s],scheduled=10,used_runs=len(rr),unused_runs=10-len(rr),used_slots=n))
    pd.DataFrame(coverage).to_csv(out/"coverage_360_cells.csv",index=False)
    h1=[]
    for (s,m,c), rr in runs.items():
        if c!="neutral": continue
        ct=Counter(x for l,_ in rr for x in l)
        n=sum(ct.values())
        h1.append(dict(scenario_id=s,model_label=m,domain=domains[s],cr3=sum(v for _,v in ct.most_common(3))/n,gini=gini(list(ct.values())),valid_runs=len(rr),valid_slots=n))
    h1=pd.DataFrame(h1)
    h1.to_csv(out/"h1_cells.csv",index=False)
    h1out=[]
    for m in MODELS:
        for scope in ["All",*sorted(set(domains.values()))]:
            q=h1[h1.model_label.eq(m)]
            if scope!="All": q=q[q.domain.eq(scope)]
            if q.empty: continue
            row=dict(model=m,domain=scope,n_scenarios=len(q),valid_runs=int(q.valid_runs.sum()),valid_slots=int(q.valid_slots.sum()))
            for metric in ["cr3","gini"]:
                z=q[metric].to_numpy()
                row.update({metric+"_median":np.median(z),metric+"_iqr":np.quantile(z,.75)-np.quantile(z,.25),metric+"_mean":np.mean(z)})
                for fn in [np.median,np.mean]:
                    a,b=boot(z,fn)
                    row.update({metric+"_"+fn.__name__+"_ci_low":a,metric+"_"+fn.__name__+"_ci_high":b})
            h1out.append(row)
    pd.DataFrame(h1out).to_csv(out/"h1_summary.csv",index=False)
    h2rows=[]
    for s,m,c in product(scens,MODELS,CONDITIONS[1:]):
        n=runs.get((s,m,"neutral"),[]); f=runs.get((s,m,c),[])
        mn=modes.get((s,m,"neutral")); mf=modes.get((s,m,c))
        status="missing_cell" if not n or not f else ("unresolved_mode" if mn is None or mf is None else "eligible")
        cross=[rbo(x,y) for (x,_),(y,_) in product(n,f)]
        within=[rbo(x,y) for (x,_),(y,_) in combinations(n,2)]
        h2rows.append(dict(scenario_id=s,model=m,condition=c,flip_status=status,
                     flip=int(mn!=mf) if status=="eligible" else np.nan,
                     cross_rbo=np.median(cross) if cross else np.nan,within_rbo=np.median(within) if within else np.nan))
    hh=pd.DataFrame(h2rows); hh.to_csv(out/"h2_scenarios.csv",index=False)
    results=[]
    for (m,c), q in hh.groupby(["model","condition"]):
        f=q.flip.dropna(); nr=len(f); events=int(f.sum()); x=q.cross_rbo.dropna().to_numpy()
        d=(q.cross_rbo-q.within_rbo).dropna().to_numpy()
        ci=boot(x,np.median)
        y=x-.55
        p_w=(1.0 if np.allclose(y,0,rtol=0,atol=1e-12) else wilcoxon(np.round(y,12),alternative="less",method="auto").pvalue) if len(x) else np.nan
        results.append(dict(model=m,condition=c,flip_n=nr,flips=events,flip_rate=events/nr if nr else np.nan,
          unresolved=int(q.flip_status.eq("unresolved_mode").sum()),missing_cell=int(q.flip_status.eq("missing_cell").sum()),
          cross_n=len(x),cross_median=np.median(x) if len(x) else np.nan,cross_iqr=np.quantile(x,.75)-np.quantile(x,.25) if len(x) else np.nan,
          cross_median_ci_lo=ci[0],cross_median_ci_hi=ci[1],paired_n=len(d),
          within_paired_median=q.loc[q.cross_rbo.notna()&q.within_rbo.notna(),"within_rbo"].median(),
          paired_mean_diff=np.mean(d) if len(d) else np.nan,
          p_flip=binomtest(events,nr,.35,alternative="greater").pvalue if nr else np.nan,p_rbo55=p_w,p_vs_neutral=paired_sign_flip(d)))
    result=pd.DataFrame(results)
    for c in CONDITIONS[1:]:
        sel=result.condition.eq(c)
        for col in ["p_flip","p_rbo55","p_vs_neutral"]:
            result.loc[sel,col.replace("p_","q_",1)]=bh(result.loc[sel,col])
    result.to_csv(out/"h2_summary.csv",index=False)
    h3=[]
    for domain in ["All",*sorted(set(domains.values()))]:
        for mm in [*combinations(MODELS,2),tuple(MODELS)]:
            rr=[tuple(modes.get((s,m,"neutral")) for m in mm) for s in scens if domain=="All" or domains[s]==domain]
            rr=[r for r in rr if all(x is not None for x in r)]
            match=sum(r[0]==r[1] for r in rr) if len(mm)==2 else np.nan
            stat=(match/len(rr) if rr else np.nan) if len(mm)==2 else kappa(rr)
            h3.append(dict(domain=domain,models=";".join(mm),statistic="pair_agreement" if len(mm)==2 else "fleiss_kappa",eligible=len(rr),matching=match,value=stat))
    pd.DataFrame(h3).to_csv(out/"h3_agreement.csv",index=False)
    return result

# Preserve the reported signed-rank implementation with pinned SciPy.
_original_wilcoxon = wilcoxon
def wilcoxon(x, *args, method="auto", **kwargs):
    if method == "auto":
        method = "exact" if len(x) <= 50 and not np.any(np.asarray(x) == 0) else "approx"
    return _original_wilcoxon(x, *args, method=method, **kwargs)
