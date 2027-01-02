# T3 の答え合わせ（検証計画 T3。結果を見る前に置いた）：今の本番（5場＝木 V1＋昔の分も学ぶ NN、外の場＝木 V6b＋NN）の、3着内の元に使う順の木だけを、1〜3着を同じ重み（1・1・1）で学んだ物（V1e・V6e）に替える。1着は今のまま。本番の作り・値は期間の外で決める。5場は騎手のずれの直し（KZ5）まで
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E, nn1_eval as N1
def load():
    D=N1.D
    for f,c in (('nk_ld3_pred',['p1_V6b','p3_V6b']),('nk_nn2_pred',['p1_NNo','p3_NNo']),('nk_t3_pred',['p1_V1e','p3_V1e','p1_V6e','p3_V6e'])): B=E.rd(f); B['馬番']=E.num(B['馬番']); D=D.merge(B[E.K+['馬番']+c],on=E.K+['馬番'],how='inner')
    return D
def jkey(D):      # KZ5 の騎手の鍵（騎手×地域）
    J=pd.read_pickle('/tmp/all_h.pkl'); J['_v']=J['場'].astype(str).str.strip(); J['_r']=E.num(J['レース番号']); J['馬番']=E.num(J['馬番']); J['_d']=J['日'].astype(str); J['騎鍵']=J['騎手名'].astype(str).str.strip()+'|'+J['騎手所属'].astype(str).str.strip()
    D['_v']=D['競馬場'].str.strip(); D['_r']=E.num(D['レース番号']); D['_d']=D['競走年月日'].astype(str); D=D.merge(J[['_v','_d','_r','馬番','騎鍵']].drop_duplicates(['_v','_d','_r','馬番']),on=['_v','_d','_r','馬番'],how='left'); D['騎鍵']=D['騎鍵'].fillna('無')+'|'+D['_v'].map({'盛岡':'岩手','水沢':'岩手','園田':'兵庫','姫路':'兵庫','笠松':'笠松'}).fillna('外'); return D
if __name__=='__main__':
    D=jkey(load()); print('年ごとの頭',D.groupby('年').size().to_dict())
    for nm,sel,t2,v,e,a in (('5場',D['まとまり']=='5',True,'V1','V1e','NNo'),('外の場',D['まとまり']!='5',False,'V6b','V6e','NN')):
        s=E.Set(D[sel]); fin=(lambda o:(o[0],E.jfix(s,o[1]))) if t2 else (lambda o:o); hm=['h_V1','mg_V1']; n=[f'p1_{a}',f'p3_{a}']; raw=lambda k:(s.D[f'p1_{k}'].to_numpy(float),s.D[f'p3_{k}'].to_numpy(float)); s.cmp(f'{nm}：順の木だけ、重み 1・1・1 と 1・0.5・0.25（数字だけ）',raw(e),raw(v))
        now=fin(N1.cross(s,[f'p1_{v}',f'p3_{v}']+hm+n,t2)); new=fin(N1.cross(s,[f'p1_{v}',f'p3_{e}']+hm+n,t2,nm)); s.cmp(f'【決めごと】{nm}：3着内の元の木だけ 1・1・1 に替える と 今',new,now)
        f=np.r_[0,np.flatnonzero(np.diff(s.G))+1]; y=s.D['年'].to_numpy()[f]; vn=s.D['_v'].to_numpy()[f]; d=s.L3(new[1])-s.L3(now[1]); print('  年ごとの3着内の差',{int(k):round(float(d[y==k].mean()),5) for k in np.unique(y)},'場ごと（A／B）',{k:tuple(round(float(d[(vn==k)&(s.rp==p)].mean()),5) for p in 'AB') for k in np.unique(vn)})
