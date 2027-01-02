# PD1 の答え合わせ（検証計画 PD1。結果を見る前に置いた）：今の本番（木 V1＋NN）の木と NN を、血統・馬主・牧場の材料を足した物に替える。値は期間の外で決める
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E, nn1_eval as N1
B=E.rd('nk_pd1_pred'); B['馬番']=E.num(B['馬番']); D=N1.D.merge(B[E.K+['馬番','全走','p1_V1p','p3_V1p','p1_NNp','p3_NNp']],on=E.K+['馬番'],how='inner'); print('年ごとの頭',D.groupby('年').size().to_dict())
for nm,sel,t2 in (('5場',D['まとまり']=='5',True),('外の場',D['まとまり']!='5',False)):
    s=E.Set(D[sel]); hm=['h_V1','mg_V1']; f=lambda t,n,show='':N1.cross(s,[f'p1_{t}',f'p3_{t}']+hm+[f'p1_{n}',f'p3_{n}'],t2,show); now=f('V1','NN'); new=f('V1p','NNp',nm); s.cmp(f'【決めごと】{nm}：血統・馬主・牧場を足した形 と 今の本番',new,now); s.cmp(f'{nm}：木だけに足す（数字だけ）',f('V1p','NN'),now); s.cmp(f'{nm}：NNだけに足す（数字だけ）',f('V1','NNp'),now)
    y=s.D['年'].to_numpy()[np.r_[0,np.flatnonzero(np.diff(s.G))+1]]; d=s.L3(new[1])-s.L3(now[1]); print('  年ごとの3着内の差',{int(k):round(float(d[y==k].mean()),5) for k in np.unique(y)}); hit=np.bincount(s.G,s.D['全走'].to_numpy()<=2)[s.G]>0; t=E.Set(s.D[hit]); t.cmp(f'{nm}：走数2回までの馬のいるレース（数字だけ）',(new[0][hit],new[1][hit]),(now[0][hit],now[1][hit]))
