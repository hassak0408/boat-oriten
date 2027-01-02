# NN3 の答え合わせ（検証計画 NN3。結果を見る前に置いた）：今の本番（5場＝木 V1＋昔の分も学ぶ NN、外の場＝木 V6b＋NN）の NN を、(イ) 名前も覚える NN（NN3）に替える、(ロ) 2つの平均に替える、(ハ) 2つを別々の重みで両方掛ける。本番の作り・値は期間の外で決める。
# 5場は、騎手のずれの直し（KZ5）まで掛けた形でくらべる（騎手の名前と重なるため）
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E, nn1_eval as N1
D=N1.D
for f,c in (('nk_ld3_pred',['p1_V6b','p3_V6b']),('nk_nn2_pred',['p1_NNo','p3_NNo']),('nk_nn3_pred',['p1_NAn','p3_NAn','p1_NAo','p3_NAo'])): B=E.rd(f); B['馬番']=E.num(B['馬番']); D=D.merge(B[E.K+['馬番']+c],on=E.K+['馬番'],how='inner')
J=pd.read_pickle('/tmp/all_h.pkl'); J['_v']=J['場'].astype(str).str.strip(); J['_r']=E.num(J['レース番号']); J['馬番']=E.num(J['馬番']); J['_d']=J['日'].astype(str); J['騎鍵']=J['騎手名'].astype(str).str.strip()+'|'+J['騎手所属'].astype(str).str.strip()
D['_v']=D['競馬場'].str.strip(); D['_r']=E.num(D['レース番号']); D['_d']=D['競走年月日'].astype(str); D=D.merge(J[['_v','_d','_r','馬番','騎鍵']].drop_duplicates(['_v','_d','_r','馬番']),on=['_v','_d','_r','馬番'],how='left'); D['騎鍵']=D['騎鍵'].fillna('無')+'|'+D['_v'].map({'盛岡':'岩手','水沢':'岩手','園田':'兵庫','姫路':'兵庫','笠松':'笠松'}).fillna('外')
print('年ごとの頭',D.groupby('年').size().to_dict(),'騎手の鍵の無い馬（5場）',int(D.loc[D['まとまり']=='5','騎鍵'].str.startswith('無').sum()))
for nm,sel,t2,v,a,b in (('5場',D['まとまり']=='5',True,'V1','NNo','NAo'),('外の場',D['まとまり']!='5',False,'V6b','NN','NAn')):
    s=E.Set(D[sel]); T=[f'p1_{v}',f'p3_{v}','h_V1','mg_V1']; c=lambda *x:T+[f'p{k}_{y}' for y in x for k in '13']; fin=(lambda o:(o[0],E.jfix(s,o[1]))) if t2 else (lambda o:o)
    for k in '13': s.D[f'p{k}_av']=(s.D[f'p{k}_{a}']+s.D[f'p{k}_{b}'])/2
    now=fin(N1.cross(s,c(a),t2)); O={}
    for key,cols,t in (('イ',c(b),'(イ) NN を NN3 に替える'),('ロ',c('av'),'(ロ) 2つの平均'),('ハ',c(a,b),'(ハ) 2つとも掛ける')): O[key]=fin(N1.cross(s,cols,t2,t)); s.cmp(f'【決めごと】{nm}：{t} と 今',O[key],now)
    x='NAn' if b=='NAo' else 'NAo'; s.cmp(f'{nm}：(ハ) で、NN3 の学ぶ範囲を逆にした形（{x}。数字だけ）',fin(N1.cross(s,c(a,x),t2)),now)
    f=np.r_[0,np.flatnonzero(np.diff(s.G))+1]; y=s.D['年'].to_numpy()[f]; vn=s.D['_v'].to_numpy()[f]
    for key,o in O.items(): d=s.L3(o[1])-s.L3(now[1]); print(f'  {key} 年ごとの3着内の差',{int(k):round(float(d[y==k].mean()),5) for k in np.unique(y)},'場ごと（A／B）',{k:tuple(round(float(d[(vn==k)&(s.rp==p)].mean()),5) for p in 'AB') for k in np.unique(vn)})
