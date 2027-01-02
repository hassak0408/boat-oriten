# 地方：確定の単勝オッズにAIの1着の見込みを足すと、勝ち馬の当て分けが良くなるか（数字だけ。中央の jk_mix.py と同じ目安）。2026年3〜11月の確定オッズ（data/odds）のあるレース。
# AIの形ごと：木だけ（1/1 まで）・木＋NN（1/2 の朝の本番）・CJ1（中央の成績入り）・名前（全部入れた形。見込みがそろっていれば）・走り（同じく）。AIの見込みは2025年までで学んだ物、あとの直しの値は 2021〜23年で決めた物＝どちらも期間の外。
# 合わせた見込み ∝ オッズの見込み^a×AI^b。重みは前半（3〜7月）・後半（8〜11月）の片方で決めてもう片方に当てる。使い方：cd /tmp/scr && python3 -I -W ignore omix.py
import glob, os, sys, numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E, nn1_eval as N1
S=E.S; num=E.num; K=E.K
def odds():
    O=pd.concat([X[X['賭式']=='単勝'] for f in sorted(glob.glob(f'{S}/data/odds/2026*/*_odds.csv.gz')) for X in [pd.read_csv(f,dtype=str)]],ignore_index=True); O['馬番']=num(O['番号1']); O['o']=num(O['オッズ']); O['_v']=O['競馬場'].str.strip(); O['_r']=num(O['レース番号']); O=O[(O['o']>0)&O['馬番'].notna()]; return O.drop_duplicates(['_v','競走年月日','_r','馬番'],keep='last')[['_v','競走年月日','_r','馬番','o']]
def pays():
    P=pd.concat([pd.read_csv(f,dtype=str) for f in sorted(glob.glob(f'{S}/data_all/race/2026*/*payback*.csv.gz'))],ignore_index=True); P['_v']=P['競馬場'].str.strip(); P['_r']=num(P['レース番号']); P['馬番']=num(P['単勝組番']); P['払']=num(P['単勝払戻金（円）'].str.replace(',','')); return P.dropna(subset=['馬番','払']).drop_duplicates(['_v','競走年月日','_r'])[['_v','競走年月日','_r','馬番','払']]
def mix(X,cols):
    """X はレース順の表。返すのは 期間の外で決めた重みの見込みと、重み"""
    G=X.groupby(['競走年月日','_v','_r'],sort=False).ngroup().to_numpy(); N=G.max()+1; st=np.r_[0,np.flatnonzero(np.diff(G))+1]; y=X['勝'].to_numpy()==1; n1=lambda v:v/np.bincount(G,v,N)[G]; Z=np.column_stack([np.log(n1(1/X['o'].to_numpy()))]+[np.log(np.clip(n1(X[c].to_numpy(float)),1e-9,1)) for c in cols]); h=(X['競走年月日']<='20260731').to_numpy(); P=lambda w:(lambda z:n1(np.exp(z-np.maximum.reduceat(z,st)[G])))(Z@w); p=np.empty(len(X)); W=[]
    for t in (h,~h): w=minimize(lambda w:-np.log(np.clip(P(w)[y&t],1e-9,1)).mean(),np.r_[.8,np.full(len(cols),.2)],method='Nelder-Mead',options=dict(maxiter=600,xatol=1e-4,fatol=1e-8)).x; p[~t]=P(w)[~t]; W.append(np.round(w,2).tolist())
    return p,-np.log(np.clip(p[y],1e-9,1)),X['競走年月日'].to_numpy()[y],W
if __name__=='__main__':
    D=N1.D; F={'木だけ（1/1 まで）':('木',R.KATA['木']),'木＋NN（1/2 の本番）':('NN',R.KATA['NN']),'CJ1（中央の成績入り）':('CJ',None)}; ok=lambda f:len(glob.glob(f'{S}/data/exp/{f}_202[1-6].csv.gz'))==6
    for f,c in (('nk_ld3_pred',['p1_V6b','p3_V6b']),('nk_nn2_pred',['p1_NNo','p3_NNo']),('nk_cj1_pred',['p1_V1c','p3_V1c','p1_V6c','p3_V6c']))+((('nk_fin1_pred',['p3_V1f','p1_NAof','p3_NAof']),('nk_fin2_pred',['p3_V6f','p1_NAnf','p3_NAnf'])) if ok('nk_fin1_pred') and ok('nk_fin2_pred') else ())+((('nk_sq6p1_pred',['p1_SQo','p3_SQo']),('nk_sq6p2_pred',['p1_SQn','p3_SQn'])) if ok('nk_sq6p1_pred') and ok('nk_sq6p2_pred') else ()): B=E.rd(f); B['馬番']=num(B['馬番']); D=D.merge(B[K+['馬番']+c],on=K+['馬番'],how='inner')
    if 'p1_NAof' in D: F['名前（CJ1＋名前＋3着内用）']=('名前',R.KATA['名前'])
    if 'p1_SQo' in D and '走り' in R.KATA: F['走り（過去の走りも読む）']=('走り',R.KATA['走り'])
    OD=odds(); PY=pays(); rng=np.random.default_rng(77)
    for nm,sel,t2,i in (('5場',D['まとまり']=='5',True,3),('外の場（南関東も）',D['まとまり']!='5',False,4)):
        s=E.Set(D[sel]); X=s.D[['競走年月日','競馬場','レース番号','馬番','勝','n','年','人気']].copy(); A=s.per=='A'
        for k,(t,z) in F.items():
            c=(['p1_V1c','p3_V1c'] if t2 else ['p1_V6c','p3_V6c'])+['h_V1','mg_V1']+(['p1_NNo','p3_NNo'] if t2 else ['p1_NN','p3_NN']) if z is None else z[i]; X[t]=R.run(s,[s.D[x].to_numpy(float) for x in c],A,None,t2,(z+(('NN','名前のNN'),))[7] if z else ('NN','名前のNN'))[0]
        X=X[X['年']==2026]; X['_v']=X['競馬場'].str.strip(); X['_r']=num(X['レース番号']); X=X.merge(OD,on=['_v','競走年月日','_r','馬番'],how='left').merge(PY.assign(当=1),on=['_v','競走年月日','_r','馬番'],how='left'); g=X.groupby(['競走年月日','_v','_r']); X=X[(g['勝'].transform('sum')==1)&(g['o'].transform('count')==X['n'])&(g['当'].transform('sum')==1)].sort_values(['競走年月日','_v','_r','馬番']).reset_index(drop=True)
        if not len(X): print(nm,'オッズのあるレースが無い'); continue
        b,lb,day,W=mix(X,[]); u,ix=np.unique(day,return_inverse=True); M=rng.multinomial(len(u),np.ones(len(u))/len(u),size=2000); m=np.bincount(ix); print(f'== {nm} {len(lb)}レース {X["競走年月日"].min()}〜{X["競走年月日"].max()} 確定オッズだけ {lb.mean():.5f} 重み {W}'); pay=X['払'].fillna(0).to_numpy()
        for k,(t,_) in F.items():
            p,l,_,W=mix(X,[t]); d=l-lb; r=(M@np.bincount(ix,d))/(M@m); ev=p*X['o'].to_numpy(); q=ev>=1; print(f'  ＋{k} 重み {W} 差 {d.mean():+.5f}（{np.percentile(r,2.5):+.5f}〜{np.percentile(r,97.5):+.5f}） 見込み×オッズ1以上 {q.sum()}点 戻り{pay[q].mean() if q.any() else 0:.0f}%')
