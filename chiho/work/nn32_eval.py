# T3 の選び方（検証計画 T3 の決め直し。結果を見る前に置いた）：2020年だけ。3着内の式（3着内 ∝ 順の木^c×NN^k）の元を、着の重みを替えて学んだ物に替えて、3着内の当て分けをくらべる。重みは奇数の日で決めて偶数の日に、偶数の日で決めて奇数の日に当てる（nn31_eval.py の fit）
import glob, sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import nn31_eval as Q
D=Q.D
for f in sorted(glob.glob(f'{Q.S}/data/exp/nk_nn32_pred_*.csv.gz')): X=Q.rd(f); D=D.merge(X[Q.K+[c for c in X if c.startswith('p')]],on=Q.K,how='left')
assert (D[Q.K].values==Q.D[Q.K].values).all(); NEW=[c[3:] for c in D if c.startswith('p3_') and c[3:] not in Q.NM]
for c in NEW: Q.L1[c]=np.log(np.clip(D[f'p1_{c}'].to_numpy(float),1e-9,1)); Q.L3[c]=np.log(np.clip(D[f'p3_{c}'].to_numpy(float),1e-6,1))
b=Q.fit(['木','NN1と同じ']); print('今の形（木＋NN1）',[round(v,5) for v in b[0]],'5場',[round(v,5) for v in b[1]]); show=lambda t,x:print(f'{t}：3着内 {x[0][1]:.5f}（{x[0][1]-b[0][1]:+.5f}） 5場 {x[1][1]:.5f}（{x[1][1]-b[1][1]:+.5f}） ｜ 1着 {x[0][0]-b[0][0]:+.5f} 5場 {x[1][0]-b[1][0]:+.5f}',x[2][0][1],x[2][2][1])
print('== 木だけ替える'); R={}
for c in NEW:
    if c.startswith('木'): x=Q.fit([c,'NN1と同じ']); show(c,x); R[c]=x[0][1]
t=min(R,key=R.get) if R else '木'; print('いちばん良い木',t); print('== NN だけ替える（木は今のまま）'); R={}
for c in [n for n in Q.NM if n!='木']+NEW:
    if not c.startswith('木'): x=Q.fit(['木',c]); show(c,x); R[c]=x[0][1]
n=min(R,key=R.get); print('いちばん良い NN',n); print('== 木（いちばん良い物）と NN の両方'); R={}
for c in [n for n in Q.NM if n!='木']+NEW:
    if not c.startswith('木'): x=Q.fit([t,c]); show(f'{t}＋{c}',x); R[c]=x[0][1]
print('いちばん良い組み合わせ',t,min(R,key=R.get))
