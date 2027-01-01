# LD3 の答え合わせ（検証計画 LD3。結果を見る前に置いた）：昔のレース（2006〜2016年）も学ぶ V6a・V6b を、V1（nk_ld2_pred。今の分だけ）とくらべる。順を学ぶモデルの形
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import ld2_eval as E
B=E.rd('nk_ld3_pred'); B['馬番']=E.num(B['馬番']); D=E.A0.merge(B[E.K+['馬番','p1_V6a','p3_V6a','p1_V6b','p3_V6b']],on=E.K+['馬番'],how='inner'); g=D.groupby(E.K)
D=D[(g['勝'].transform('sum')>=1)&(g['3着内'].transform('sum')>=3)&(D['n']>=5)&(g['馬番'].transform('size')==D['n'])]; print('年ごとの頭',D.groupby('年').size().to_dict()); f=lambda s,v:(s.D[f'p1_{v}'].to_numpy(float),s.D[f'p3_{v}'].to_numpy(float))
s=E.Set(D[D['まとまり']=='5'])
for v,t in (('V6a','同じ重み'),('V6b','昔の分は重み半分')): s.cmp(f'【決めごと】5場：昔の分も学ぶ（{t}） と V1',f(s,v),f(s,'V1'))
for nm,gs in (('外の場まとめて',['1','2','3','4']),('名古屋・金沢',['1']),('佐賀・高知',['2']),('門別',['3']),('南関東',['4'])):
    t=E.Set(D[D['まとまり'].isin(gs)])
    for v in ('V6a','V6b'): t.cmp(f'{nm}：{v} と V1（数字だけ）',f(t,v),f(t,'V1'))
y=s.D['年'].to_numpy()[np.r_[0,np.flatnonzero(np.diff(s.G))+1]]
for v in ('V6a','V6b'): d=s.L3(f(s,v)[1])-s.L3(f(s,'V1')[1]); print('年ごと 5場 3着内の差',v,{int(k):round(float(d[y==k].mean()),5) for k in np.unique(y)})
