# 入れる形（全部の場で学ぶ＋LD2c）を、今の本番の形とくらべたまとめ。今の形は ld2_eval.py の値（/tmp/ld2_q.npz・/tmp/ld2_D.pkl）。どちらも期間の外で決めた直し＋騎手のずれ（KZ5）まで
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E
s=E.Set(pd.read_pickle('/tmp/ld2_D.pkl')); z=np.load('/tmp/ld2_q.npz'); now=(z['now1'],z['now3']); O={}
for nm,co in (('V1',R.COL),('V4',['p1_V4','p3_V4','h_V1','mg_V1'])):
    c=[s.D[x].to_numpy(float) for x in co]; p=np.empty(len(s.D)); q=np.empty(len(s.D))
    for tr,te in (('A','B'),('B','A')): x,y,_=R.run(s,c,s.per==tr,None,True); k=s.per==te; p[k]=x[k]; q[k]=y[k]
    O[nm]=(p,E.jfix(s,q)); s.cmp(f'入れる形（{"年1回" if nm=="V1" else "3か月ごと"}の学び） と 今の形',O[nm],now)
c0=s.cand(now[1],now[0]); c1=s.cand(O['V4'][1],O['V4'][0]); cp=s.cand(1/(s.pp+.01),1/(s.pp+.01)); print('## 6年まとめて（今→入れる形・3か月ごと／人気順）',' '.join(f'{n} {c0[:,i].mean()*100:.1f}→{c1[:,i].mean()*100:.1f}／{cp[:,i].mean()*100:.1f}' for i,n in enumerate(E.CN)),s.N)
y=s.D['年'].to_numpy()[np.r_[0,np.flatnonzero(np.diff(s.G))+1]]; d=s.L3(O['V4'][1])-s.L3(now[1]); print('年ごとの3着内の差',{int(k):round(float(d[y==k].mean()),5) for k in np.unique(y)}); print('年ごとの 順1・2のワイド（今→入れる形）',{int(k):(round(c0[y==k][:,0].mean()*100,1),round(c1[y==k][:,0].mean()*100,1)) for k in np.unique(y)})
