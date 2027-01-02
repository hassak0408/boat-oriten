# LD3b（検証計画）：今の本番の作り（木 V1＋NN）の、順を学ぶモデルだけを V6b（昔のレースも重み半分で学ぶ）に替える。値は期間の外で決める
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E, nn1_eval as N1
B=E.rd('nk_ld3_pred'); B['馬番']=E.num(B['馬番']); D=N1.D.merge(B[E.K+['馬番','p1_V6b','p3_V6b']],on=E.K+['馬番'],how='inner'); NN=['p1_NN','p3_NN']; C0=R.COL+NN; C1=['p1_V6b','p3_V6b','h_V1','mg_V1']+NN; print('年ごとの頭',D.groupby('年').size().to_dict())
for nm,sel,t2 in (('5場',D['まとまり']=='5',True),('外の場',D['まとまり']!='5',False)):
    s=E.Set(D[sel]); now=N1.cross(s,C0,t2); new=N1.cross(s,C1,t2,nm); s.cmp(f'【決めごと】{nm}：昔のレースも学ぶ（木だけ） と 今の本番（NN 入り）',new,now); y=s.D['年'].to_numpy()[np.r_[0,np.flatnonzero(np.diff(s.G))+1]]; d=s.L3(new[1])-s.L3(now[1]); print('  年ごとの3着内の差',{int(k):round(float(d[y==k].mean()),5) for k in np.unique(y)})
