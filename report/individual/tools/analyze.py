"""Phân tích phụ cho báo cáo (không phải tệp given). Chạy từ src/av:  python ../../report/individual/tools/analyze.py
Gói (wrap) solution.associate / oru_reupdate để đếm; không sửa tệp nào."""
import sys, collections, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '../')
from av_lab import solution as S
from av_lab import tracker as T
from av_lab.experiments import make_env
TUN=[432060, 76062, 950192, 822291]
base=dict(sigma_a=8.0, r_scale=3.0)
# (a) candidates per confirmed track row in stage-1 / any cost call
orig_assoc=S.associate
rec=[]
def spy(cost, method="hungarian", max_cost=S.INF_COST/2):
    C=np.asarray(cost)
    if C.size: rec.append(C.copy())
    return orig_assoc(cost, method, max_cost)
S.associate=spy
for dens in ("normal","dense"):
    rec.clear(); diff=0; tot=0
    for s in TUN:
        T.run(make_env(s,dens), T.Config(**base, byte=False))
    cand=np.concatenate([(C<S.INF_COST/2).sum(1) for C in rec])
    cand=cand[cand>0]
    # greedy vs hungarian disagreement
    for C in rec:
        g=orig_assoc(C,"greedy",9.21)[0]; h=orig_assoc(C,"hungarian",9.21)[0]
        tot+=1; diff+= (g!=h)
    multi_col=np.concatenate([(C<S.INF_COST/2).sum(0) for C in rec])
    print(dens,"rows with >=1 cand:",len(cand),"mean cand",cand.mean().round(3),"frac rows >1 cand",(cand>1).mean().round(3),
          "| frames where greedy!=hungarian",diff,"/",tot, "| dets with >1 track in gate frac",(multi_col[multi_col>0]>1).mean().round(3))
S.associate=orig_assoc
# (b) ORU trigger gaps under C-chosen
cfg=dict(base,n_init=1,max_age=10)
orig_oru=S.oru_reupdate; gaps=[]
def spy2(*a,**k):
    gaps.append(a[4]); return orig_oru(*a,**k)
S.oru_reupdate=spy2
for dens in ("normal",):
    for s in TUN: T.run(make_env(s,dens), T.Config(**cfg, oru=True))
print("ORU calls",len(gaps),collections.Counter(gaps).most_common())
S.oru_reupdate=orig_oru
# (c) example event seed 432060 t 2.0..2.6 actors 17 18
env=make_env(432060,"normal"); outs,_=T.run(env,T.Config(**cfg))
gt=env.ground_truth(); ids=list(gt["ids"])
for k in range(19,27):
    row=[]
    for a in (17,18):
        if a in ids:
            i=ids.index(a); row.append(f"gt{a}=({gt['pos'][k,i,0]:.1f},{gt['pos'][k,i,1]:.1f}) sc={bool(gt['scorable'][k,i])}")
    trs=[f"T{o[0]}=({o[1][0]:.1f},{o[1][1]:.1f})" for o in outs[k] if o[0] in (6,7)]
    print(f"t={k*env.dt:.1f}"," ".join(row)," ".join(trs))
