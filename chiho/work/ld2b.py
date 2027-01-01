# LD2b（検証計画）：新しい形の1着の見込みを t 乗して、レースの中で足して1に直す。t は期間の外で決める
import sys, json, numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E
A=E.A0; g=A.groupby(E.K); A=A[(g['勝'].transform('sum')>=1)&(g['3着内'].transform('sum')>=3)&(A['n']>=5)&(g['馬番'].transform('size')==A['n'])&A[R.COL].notna().all(axis=1).groupby([A[k] for k in E.K]).transform('all')]; OUT={}
for nm,sel,t2 in (('値',A['まとまり']=='5',True),('値（外の場）',A['まとまり']!='5',False)):
    s=E.Set(A[sel]); c=[s.D[x].to_numpy(float) for x in R.COL]; n=len(s.D); pc=np.empty(n); pn=np.empty(n); T={}
    best=lambda p,m:float(minimize_scalar(lambda t:-np.log(np.clip(s.n1(np.clip(p,1e-9,1)**t)[(s.y1>0)&m],1e-9,1)).mean(),bounds=(.7,1.3),method='bounded').x)
    for tr,te in (('A','B'),('B','A')): x,y,_=R.run(s,c,s.per==tr,None,t2); T[tr]=best(x,s.per==tr); k=s.per==te; pc[k]=x[k]; pn[k]=s.n1(np.clip(x,1e-9,1)**T[tr])[k]
    d=s.L1(pn)-s.L1(pc); r=[s.ci(d,p) for p in 'AB']; x,y,_=R.run(s,c,np.ones(n,bool),None,t2); OUT[nm]=round(best(x,np.ones(n,bool)),4); ok=all(a[2]<0 for a in r)
    print('##',nm,'t（期間ごと）',{k:round(v,3) for k,v in T.items()},'全部',OUT[nm],'決めごと：','通る' if ok else '通らない')
    for p,a in zip('AB',r):
        k=s.per==p; f=lambda q:' '.join(f'{(s.y1[k&(b==i)].mean()-q[k&(b==i)].mean())*100:+.1f}' for b in [np.digitize(q,[.05,.1,.2,.3,.4,.5,.6])] for i in range(8)); print(f'  {p} 1着 差{a[0]:+.5f}({a[1]:+.5f}〜{a[2]:+.5f}) 帯ごとの実際−見込み 前 {f(pc)} ／ 後 {f(pn)}')
json.dump(OUT,open('/tmp/ld2b.json','w'),ensure_ascii=False)
