# SQ1 の下ごしらえのくらべ（検証計画 SQ1。結果を見る前に置いた）：2020年だけ。1着 ∝ 木CJ^a×NN^g、3着内 ∝ 3着内用の重みの木CJ^c×NN^k（木は中央の成績入り。nk_cj20 の組1）。NN を NA（名前・引き戻し1。中央の成績入り）／過去の走りを読む NN／両方 に替える。重みは奇数の日と偶数の日で互いに決めて当てる
import glob, sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import nn31_eval as Q
D=Q.D
for f in [f'{Q.S}/data/exp/nk_cj20_pred_1.csv.gz']+sorted(glob.glob(f'{Q.S}/data/exp/nk_sq1_pred_*.csv.gz')): X=Q.rd(f); D=D.merge(X[Q.K+[c for c in X if c.startswith('p')]],on=Q.K,how='left')
new=[c[3:] for c in D if c.startswith('p3_走')]
for c in new+['NA','木CJ','W5木CJ']: Q.L1[c]=np.log(np.clip(D[f'p1_{c}'].to_numpy(float),1e-9,1)); Q.L3[c]=np.log(np.clip(D[f'p3_{c}'].to_numpy(float),1e-6,1))
r=lambda ns:(lambda a,b:(a[0][0],b[0][1],a[1][0],b[1][1]))(Q.fit(['木CJ']+ns),Q.fit(['W5木CJ']+ns)); z=r(['NA']); print('今の候補（NA）',[round(v,5) for v in z]); O={}
for c in new:
    for t,ns in ((c,[c]),(c+' と NA',[c,'NA'])): v=r(ns); O[t]=sum(v[:2]); print(f'{t}：1着 {v[0]-z[0]:+.5f} 3着内 {v[1]-z[1]:+.5f} 合計 {sum(v[:2])-sum(z[:2]):+.5f} ｜ 5場 1着 {v[2]-z[2]:+.5f} 3着内 {v[3]-z[3]:+.5f}')
if O: b=min(O,key=O.get); d=O[b]-sum(z[:2]); print('いちばん良い',b,round(d,5),'→','6年分を試す' if d<=-.0005 else 'やめる（0.0005 に届かない）')
