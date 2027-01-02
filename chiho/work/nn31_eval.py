# NN3 の下ごしらえの2回目のくらべ（検証計画 NN3。結果を見る前に置いた）：2020年だけ。本番の作りに近い形（1着 ∝ 木^a×NN^g、3着内 ∝ 木^c×NN^k）で、重みは 2020年の奇数の日で決めて偶数の日に、偶数の日で決めて奇数の日に当てる。5場と外の場で重みは別
# (イ) NN をその作りに替える、(ハ) NN1 と同じ形 と その作りの両方を掛ける（数字だけ）。選ぶのは (イ) の 1着＋3着内 の合計がいちばん小さい物
import glob, sys, numpy as np, pandas as pd
from scipy.optimize import minimize
S='/home/claude/chiho-keiba'; K=['まとまり','競馬場','競走年月日','レース番号','馬番']; rd=lambda f:pd.read_csv(f,dtype={k:str for k in K[:4]})
FS=sorted(glob.glob(f'{S}/data/exp/nk_nn31_pred_*.csv.gz')); D=rd(FS[0])
for f in FS[1:]: X=rd(f); D=D.merge(X[K+[c for c in X if c.startswith('p')]],on=K,how='inner')
g=D.groupby(K[1:4]); D=D[(g['勝'].transform('sum')>=1)&(g['3着内'].transform('sum')>=3)&(D['n']>=5)].sort_values(K[1:]).reset_index(drop=True); G=D.groupby(K[1:4],sort=False).ngroup().to_numpy(); N=G.max()+1; n=np.bincount(G); m3=np.minimum(3,n)[G]; y1=D['勝'].to_numpy()==1; y3=(D['3着内'].to_numpy()>0).astype(float); five=(D['まとまり']=='5').to_numpy(); odd=pd.factorize(D['競走年月日'],sort=True)[0]%2==1
gs=lambda v:np.bincount(G,v,N)[G]; st=np.r_[0,np.flatnonzero(np.diff(G))+1]
def n3(v):
    for _ in range(3): v=np.clip(v*m3/gs(v),1e-4,.97)
    return v
L1={}; L3={}; NM=[c[3:] for c in D if c.startswith('p1_')]
for c in NM: L1[c]=np.log(np.clip(D[f'p1_{c}'].to_numpy(float),1e-9,1)); L3[c]=np.log(np.clip(D[f'p3_{c}'].to_numpy(float),1e-6,1))
def p1(w,cs): z=sum(a*L1[c] for a,c in zip(w,cs)); e=np.exp(z-np.maximum.reduceat(z,st)[G]); return e/gs(e)
def p3(w,cs): return n3(np.exp(sum(a*L3[c] for a,c in zip(w,cs))))
def fit(cs):
    """期間の外で決めた重みで、1着（レースごと）と3着内（1頭ごと）の当て分け。返すのは 全部・5場 の2つずつと、重み"""
    a=np.zeros(len(D)); b=np.zeros(len(D)); W=[]
    for sel in (five,~five):
        for tr in (odd,~odd):
            m=sel&tr; t=sel&~tr; x0=[.7]+[.3]*(len(cs)-1); o=dict(method='Nelder-Mead',options=dict(xatol=1e-3,fatol=1e-7,maxiter=600))
            r=minimize(lambda w:-np.log(np.clip(p1(w,cs),1e-9,1))[y1&m].mean(),x0,**o).x; q=minimize(lambda w:-(lambda v:(y3*np.log(v)+(1-y3)*np.log(1-v))[m].mean())(p3(w,cs)),x0,**o).x; a[t]=p1(r,cs)[t]; b[t]=p3(q,cs)[t]; W.append((np.round(r,2).tolist(),np.round(q,2).tolist()))
    f=lambda m:(-np.log(np.clip(a[m&y1],1e-9,1)).mean(),-(y3*np.log(b)+(1-y3)*np.log(1-b))[m].mean()); return f(np.ones(len(D),bool)),f(five),W
if __name__=='__main__':
    print('レース',N,'作り',len(NM)-1); R={}; b=fit(['木']); print(f'木だけ 1着{b[0][0]:.5f} 3着内{b[0][1]:.5f} 5場 {b[1][0]:.5f} {b[1][1]:.5f}')
    for c in NM:
        if c=='木': continue
        x=fit(['木',c]); R[c]=sum(x[0]); h=fit(['木','NN1と同じ',c]) if c!='NN1と同じ' else x; print(f'{c}：(イ) 合計{sum(x[0]):.5f} 木との差 1着{x[0][0]-b[0][0]:+.5f} 3着内{x[0][1]-b[0][1]:+.5f} 5場 {x[1][0]-b[1][0]:+.5f} {x[1][1]-b[1][1]:+.5f} ｜ (ハ) 合計{sum(h[0]):.5f} 1着{h[0][0]-b[0][0]:+.5f} 3着内{h[0][1]-b[0][1]:+.5f} 5場 {h[1][0]-b[1][0]:+.5f} {h[1][1]-b[1][1]:+.5f}')
    z=min(R,key=R.get); print('いちばん小さい作り',z,round(R[z],5),'NN1と同じ形との差',round(R[z]-R['NN1と同じ'],5))
