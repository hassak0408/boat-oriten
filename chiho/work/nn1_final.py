# 今朝までの本番の形 → 全部の場で学ぶ形（LD2c）→ NN も混ぜる形（NN1）を、同じレースでならべる（5場。直しは期間の外で決めた値＋騎手のずれ KZ5 まで）
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E
D=pd.read_pickle('/tmp/ld2_D.pkl'); z=np.load('/tmp/ld2_q.npz'); D['_1']=z['now1']; D['_3']=z['now3']; B=E.rd('nk_nn1_pred'); B['馬番']=E.num(B['馬番']); D=D.merge(B[E.K+['馬番','p1_NN','p3_NN']],on=E.K+['馬番'],how='left'); s=E.Set(D); now=(s.D['_1'].to_numpy(),s.D['_3'].to_numpy()); print('NN の無い馬',int(s.D['p1_NN'].isna().sum())); O={}
for nm,co in (('全部の場',R.COL),('NN入り',R.COL+['p1_NN','p3_NN'])):
    c=[s.D[x].to_numpy(float) for x in co]; p=np.empty(len(s.D)); q=np.empty(len(s.D))
    for tr,te in (('A','B'),('B','A')): x,y,_=R.run(s,c,s.per==tr,None,True); k=s.per==te; p[k]=x[k]; q[k]=y[k]
    O[nm]=(p,E.jfix(s,q))
s.cmp('NN入り と 今朝までの形',O['NN入り'],now); pop=(1/(s.pp+.01),)*2; T={k:s.cand(v[1],v[0]) for k,v in {'今朝まで':now,**O,'人気順':pop}.items()}
for t,m in (('6年',np.ones(s.N,bool)),('A',s.rp=='A'),('B',s.rp=='B')): print('##',t,int(m.sum()),'レース'); [print('  ',n,' → '.join(f'{k} {v[m][:,i].mean()*100:.2f}' for k,v in T.items())) for i,n in enumerate(E.CN)]
