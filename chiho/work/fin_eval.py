# 全部入れた形の最後の確かめ（検証計画 CJ1 の終わり。結果を見る前に置いた）：1/2 の朝の本番（木 V1＋NN1）・「昔」の形（LD3b・NN2）と、全部入れた形（中央の成績入りの順の木、3着内用の重みの木、名前も覚える NN。zen_refit の「名前」）をくらべる。値は期間の外で決める。5場は騎手のずれの直し（KZ5）まで
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E, nn1_eval as N1, t3_eval as T
def rc(s,cols,t2,keys=('NN','名前のNN'),show=''):
    c=[s.D[x].to_numpy(float) for x in cols]; p=np.empty(len(s.D)); q=np.empty(len(s.D))
    for tr,te in (('A','B'),('B','A')):
        x,y,V=R.run(s,c,s.per==tr,None,t2,keys); k=s.per==te; p[k]=x[k]; q[k]=y[k]
        if show: print('  ',show,tr,'で決めた値',{k:V[k] for k in ('a','b','c','着差のモデル','NN','名前のNN') if k in V})
    return p,q
if __name__=='__main__':
    D=N1.D
    for f,c in (('nk_ld3_pred',['p1_V6b','p3_V6b']),('nk_nn2_pred',['p1_NNo','p3_NNo'])): B=E.rd(f); B['馬番']=E.num(B['馬番']); D=D.merge(B[E.K+['馬番']+c],on=E.K+['馬番'],how='inner')
    K=R.KATA['名前']
    for f,c in K[2]: B=E.rd(f); B['馬番']=E.num(B['馬番']); D=D.merge(B[E.K+['馬番']+list(c)],on=E.K+['馬番'],how='inner')
    D=T.jkey(D); print('年ごとの頭',D.groupby('年').size().to_dict()); sm=E.num(D['戦目']); D['中初']=((sm==1)&D['来かた'].isin(['中央','外（芝なし）'])).astype(int); D['初']=((sm==1)&(D['来かた']=='デビュー')).astype(int)
    for nm,sel,t2,i in (('5場',D['まとまり']=='5',True,3),('外の場',D['まとまり']!='5',False,4)):
        s=E.Set(D[sel]); fin=(lambda o:(o[0],E.jfix(s,o[1]))) if t2 else (lambda o:o); new=fin(rc(s,K[i],t2,K[7],nm)); a=fin(rc(s,R.KATA['NN'][i],t2)); b=fin(rc(s,R.KATA['昔'][i],t2)); s.cmp(f'【決めごと】{nm}：全部入れた形 と 1/2 の朝の本番',new,a); s.cmp(f'【決めごと】{nm}：全部入れた形 と 「昔」の形',new,b)
        f=np.r_[0,np.flatnonzero(np.diff(s.G))+1]; y=s.D['年'].to_numpy()[f]; vn=s.D['_v'].to_numpy()[f]; d=s.L3(new[1])-s.L3(a[1]); print('  年ごとの3着内の差（1/2 の朝と）',{int(k):round(float(d[y==k].mean()),5) for k in np.unique(y)},'場ごと（A／B）',{k:tuple(round(float(d[(vn==k)&(s.rp==p)].mean()),5) for p in 'AB') for k in np.unique(vn)})
        k=np.bincount(s.G,s.D['中初'].to_numpy())[s.G]; b0=np.bincount(s.G,s.D['初'].to_numpy())[s.G]
        for t,m in (('中央から初戦の馬が1頭以上（初出走3頭以上を除く）',(k>=1)&(b0<3)),('中央から初戦の馬が2頭以上',(k>=2)&(b0<3)),('初出走3頭以上',b0>=3)): u=E.Set(s.D[m]); u.cmp(f'{nm}：{t}（数字だけ。1/2 の朝と）',(new[0][m],new[1][m]),(a[0][m],a[1][m]))
