# NN1 の答え合わせ（検証計画 NN1。結果を見る前に置いた）：今日入れた形（全部の場で学ぶ・LD2c）に、ニューラルネットの見込み（nk_nn1_pred）を混ぜた形を、本番の作り（値は期間の外で決める）でくらべる
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E
B=E.rd('nk_nn1_pred'); B['馬番']=E.num(B['馬番']); D=E.A0.merge(B[E.K+['馬番','p1_NN','p3_NN']],on=E.K+['馬番'],how='inner'); C=R.COL+['p1_NN','p3_NN']; g=D.groupby(E.K)
D=D[(g['勝'].transform('sum')>=1)&(g['3着内'].transform('sum')>=3)&(D['n']>=5)&(g['馬番'].transform('size')==D['n'])&D[C].notna().all(axis=1).groupby([D[k] for k in E.K]).transform('all')]; print('年ごとの頭',D.groupby('年').size().to_dict())
def cross(s,cols,t2,show=''):
    c=[s.D[x].to_numpy(float) for x in cols]; p=np.empty(len(s.D)); q=np.empty(len(s.D))
    for tr,te in (('A','B'),('B','A')):
        x,y,V=R.run(s,c,s.per==tr,None,t2); k=s.per==te; p[k]=x[k]; q[k]=y[k]
        if show: print('  ',show,tr,'で決めた値',{k:V[k] for k in ('a','b','c','着差のモデル','NN','名前のNN') if k in V})
    return p,q
if __name__=='__main__':
    O={}
    for nm,sel,t2 in (('5場',D['まとまり']=='5',True),('外の場',D['まとまり']!='5',False)):
        s=E.Set(D[sel]); now=cross(s,R.COL,t2); new=cross(s,C,t2,nm); s.cmp(f'【決めごと】{nm}：NN を混ぜた形 と 今日入れた形（本番の作り）',new,now); raw=lambda v:(s.D[f'p1_{v}'].to_numpy(float),s.D[f'p3_{v}'].to_numpy(float)); s.cmp(f'{nm}：NN だけ と 木だけ（数字だけ）',raw('NN'),raw('V1'))
        y=s.D['年'].to_numpy()[np.r_[0,np.flatnonzero(np.diff(s.G))+1]]; d=s.L3(new[1])-s.L3(now[1]); print('  年ごとの3着内の差',{int(k):round(float(d[y==k].mean()),5) for k in np.unique(y)}); v=s.D['競馬場'].str.strip().to_numpy()[np.r_[0,np.flatnonzero(np.diff(s.G))+1]]; print('  場ごとの3着内の差（A／B）',{k:tuple(round(float(d[(v==k)&(s.rp==p)].mean()),5) for p in 'AB') for k in np.unique(v)})
