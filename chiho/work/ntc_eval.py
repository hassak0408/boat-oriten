# NN3・T3 の答え合わせを、中央の成績も入れた形で行う（検証計画 CJ1 の続き。結果を見る前に置いた）。土台＝CJ1 の形（5場は木 V1c＋昔の分も学ぶ NN、外の場は木 V6c＋NN）。本番の作り・値は期間の外。5場は騎手のずれの直し（KZ5）まで
# 段1（NN3）：NN を、名前も覚える NN（中央の成績入り。5場 NAof・外の場 NAnf）に替える。段2（T3）：段1で通った形（通らなければ土台）の3着内の元の木だけを、3着内用の重みの木（中央の成績入り。V1f・V6f）に替える
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E, nn1_eval as N1, t3_eval as T, fin_eval as FE
if __name__=='__main__':
    D=N1.D
    for f,c in (('nk_nn2_pred',['p1_NNo','p3_NNo']),('nk_cj1_pred',['p1_V1c','p3_V1c','p1_V6c','p3_V6c']),('nk_fin1_pred',['p3_V1f','p1_NAof','p3_NAof']),('nk_fin2_pred',['p3_V6f','p1_NAnf','p3_NAnf'])): B=E.rd(f); B['馬番']=E.num(B['馬番']); D=D.merge(B[E.K+['馬番']+c],on=E.K+['馬番'],how='inner')
    D=T.jkey(D); print('年ごとの頭',D.groupby('年').size().to_dict()); hm=['h_V1','mg_V1']
    for nm,sel,t2,v,w,a,b in (('5場',D['まとまり']=='5',True,'V1c','V1f','NNo','NAof'),('外の場',D['まとまり']!='5',False,'V6c','V6f','NN','NAnf')):
        s=E.Set(D[sel]); fin=(lambda o:(o[0],E.jfix(s,o[1]))) if t2 else (lambda o:o); f=np.r_[0,np.flatnonzero(np.diff(s.G))+1]; y=s.D['年'].to_numpy()[f]; vn=s.D['_v'].to_numpy()[f]
        def more(t,o,z): d=s.L3(o[1])-s.L3(z[1]); print(f'  {t} 年ごとの3着内の差',{int(k):round(float(d[y==k].mean()),5) for k in np.unique(y)},'場ごと（A／B）',{k:tuple(round(float(d[(vn==k)&(s.rp==p)].mean()),5) for p in 'AB') for k in np.unique(vn)})
        t=[f'p1_{v}',f'p3_{v}']+hm; base=fin(FE.rc(s,t+[f'p1_{a}',f'p3_{a}'],t2,('NN',),'土台')); n3=fin(FE.rc(s,t+[f'p1_{b}',f'p3_{b}'],t2,('名前のNN',),'名前')); ok=s.cmp(f'【決めごと NN3】{nm}：NN を名前も覚える NN に替える と 土台（CJ1 の形）',n3,base); more('NN3',n3,base)
        both=fin(FE.rc(s,t+[f'p1_{a}',f'p3_{a}',f'p1_{b}',f'p3_{b}'],t2,('NN','名前のNN'))); s.cmp(f'{nm}：2つの NN とも掛ける と 土台（数字だけ）',both,base)
        z=n3 if ok else base; n=b if ok else a; u=fin(FE.rc(s,[f'p1_{v}',f'p3_{w}']+hm+[f'p1_{n}',f'p3_{n}'],t2,('名前のNN' if ok else 'NN',),'T3')); s.cmp(f'【決めごと T3】{nm}：3着内の元の木を3着内用の重みの物に替える と 段1の形（{"名前" if ok else "土台"}）',u,z); more('T3',u,z)
