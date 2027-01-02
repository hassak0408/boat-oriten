# CJ2 の下ごしらえのくらべ（検証計画 CJ2。結果を見る前に置いた）：2020年だけ。1着 ∝ 木^a×NN^g、3着内 ∝ 3着内用の重みの木^c×NN^k（NN は 名前・引き戻し1。nk_nn31_pred）。木を、中央の成績なし・26種類（CJ）・37種類（CJ2）に替える。重みは奇数の日と偶数の日で互いに決めて当てる
import glob, sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import nn31_eval as Q
D=Q.D
for f in [f'{Q.S}/data/exp/nk_nn32_pred_1.csv.gz']+sorted(glob.glob(f'{Q.S}/data/exp/nk_cj20_pred_*.csv.gz')): X=Q.rd(f); D=D.merge(X[Q.K+[c for c in X if c.startswith('p')]+[c for c in ('来かた','戦目') if c in X and c not in D]],on=Q.K,how='left')
for c in [c[3:] for c in D if c.startswith('p3_') and c[3:] not in Q.NM]: Q.L1[c]=np.log(np.clip(D[f'p1_{c}'].to_numpy(float),1e-9,1)); Q.L3[c]=np.log(np.clip(D[f'p3_{c}'].to_numpy(float),1e-6,1))
n='名前・引き戻し1'; O={}
for t,a,b in (('なし','木','木・5着まで軽く'),('CJ（26種類）','木CJ','W5木CJ'),('CJ2（37種類）','木CJ2','W5木CJ2')):
    if f'p1_{a}' not in D: continue
    x=Q.fit([a,n]); y=Q.fit([b,n]); O[t]=(x[0][0],y[0][1],x[1][0],y[1][1]); z=O['なし']; print(f'{t}：1着 {O[t][0]:.5f}（{O[t][0]-z[0]:+.5f}） 3着内 {O[t][1]:.5f}（{O[t][1]-z[1]:+.5f}） 合計の差 {sum(O[t][:2])-sum(z[:2]):+.5f} ｜ 5場 1着 {O[t][2]-z[2]:+.5f} 3着内 {O[t][3]-z[3]:+.5f}')
if 'CJ2（37種類）' in O and 'CJ（26種類）' in O: d=sum(O['CJ2（37種類）'][:2])-sum(O['CJ（26種類）'][:2]); print('CJ2 と CJ の合計の差',round(d,5),'→','足す候補（0.0005 以上よい）' if d<=-.0005 else '足さない')
