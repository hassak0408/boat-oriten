# CJ1 の答え合わせ（検証計画 CJ1。結果を見る前に置いた）：今の形（5場＝木 V1＋昔の分も学ぶ NN、外の場＝木 V6b＋NN）の順の木を、中央での成績を材料に足した物（V1c・V6c）に替える。本番の作り・値は期間の外で決める。5場は騎手のずれの直し（KZ5）まで
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E, nn1_eval as N1, t3_eval as T
if __name__=='__main__':
    D=N1.D
    for f,c in (('nk_ld3_pred',['p1_V6b','p3_V6b']),('nk_nn2_pred',['p1_NNo','p3_NNo']),('nk_cj1_pred',['p1_V1c','p3_V1c','p1_V6c','p3_V6c','中_走'])): B=E.rd(f); B['馬番']=E.num(B['馬番']); D=D.merge(B[E.K+['馬番']+c],on=E.K+['馬番'],how='inner')
    D=T.jkey(D); print('年ごとの頭',D.groupby('年').size().to_dict(),'中央の成績のある馬',round(float(D['中_走'].notna().mean()),3)); sm=E.num(D['戦目']); D['中初']=((sm==1)&D['来かた'].isin(['中央','外（芝なし）'])).astype(int); D['初']=((sm==1)&(D['来かた']=='デビュー')).astype(int)
    for nm,sel,t2,v,c,a in (('5場',D['まとまり']=='5',True,'V1','V1c','NNo'),('外の場',D['まとまり']!='5',False,'V6b','V6c','NN')):
        s=E.Set(D[sel]); fin=(lambda o:(o[0],E.jfix(s,o[1]))) if t2 else (lambda o:o); hm=['h_V1','mg_V1']; n=[f'p1_{a}',f'p3_{a}']; raw=lambda k:(s.D[f'p1_{k}'].to_numpy(float),s.D[f'p3_{k}'].to_numpy(float)); s.cmp(f'{nm}：順の木だけ、中央の成績入り と 無し（数字だけ）',raw(c),raw(v))
        now=fin(N1.cross(s,[f'p1_{v}',f'p3_{v}']+hm+n,t2)); new=fin(N1.cross(s,[f'p1_{c}',f'p3_{c}']+hm+n,t2,nm)); s.cmp(f'【決めごと】{nm}：順の木を中央の成績入りに替える と 今',new,now)
        f=np.r_[0,np.flatnonzero(np.diff(s.G))+1]; y=s.D['年'].to_numpy()[f]; vn=s.D['_v'].to_numpy()[f]; d=s.L3(new[1])-s.L3(now[1]); print('  年ごとの3着内の差',{int(k):round(float(d[y==k].mean()),5) for k in np.unique(y)},'場ごと（A／B）',{k:tuple(round(float(d[(vn==k)&(s.rp==p)].mean()),5) for p in 'AB') for k in np.unique(vn)})
        k=np.bincount(s.G,s.D['中初'].to_numpy())[s.G]; b=np.bincount(s.G,s.D['初'].to_numpy())[s.G]
        for t,m in (('中央から初戦の馬が1頭以上（初出走3頭以上を除く）',(k>=1)&(b<3)),('中央から初戦の馬が2頭以上',(k>=2)&(b<3)),('中央から初戦の馬がいない（初出走3頭以上を除く）',(k==0)&(b<3))): u=E.Set(s.D[m]); u.cmp(f'{nm}：{t}（数字だけ）',(new[0][m],new[1][m]),(now[0][m],now[1][m]))
