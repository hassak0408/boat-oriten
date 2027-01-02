# SQ1 の6年分の答え合わせ（検証計画 SQ1。結果を見る前に置いた）：その時の本番に入れると決めた形（zen_refit の KATA「名前」。NN3・T3 の結果で列を直した物）に、過去の走りを1つずつ読む NN（5場は昔の分も学ぶ SQo、外の場は今の分だけの SQn）を足す。本番の作り・値は期間の外。5場は騎手のずれの直し（KZ5）まで
# 決めごと：3着内の差の95%幅の上の端が A・B とも0より下、かつ候補5つのうち両方で下がった物が無い → 入れる（5場・外の場で別々）。名前の NN を抜いた形は数字だけ
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E, nn1_eval as N1, t3_eval as T, fin_eval as FE
if __name__=='__main__':
    D=N1.D; K=R.KATA['名前']
    for f,c in list(K[2])+[('nk_sq6p1_pred',('p1_SQo','p3_SQo')),('nk_sq6p2_pred',('p1_SQn','p3_SQn'))]: B=E.rd(f); B['馬番']=E.num(B['馬番']); D=D.merge(B[E.K+['馬番']+list(c)],on=E.K+['馬番'],how='inner')
    D=T.jkey(D); print('年ごとの頭',D.groupby('年').size().to_dict()); sm=E.num(D['戦目']); D['中初']=((sm==1)&D['来かた'].isin(['中央','外（芝なし）'])).astype(int); D['初']=((sm==1)&(D['来かた']=='デビュー')).astype(int)
    for nm,sel,t2,i,q in (('5場',D['まとまり']=='5',True,3,'SQo'),('外の場',D['まとまり']!='5',False,4,'SQn')):
        s=E.Set(D[sel]); fin=(lambda o:(o[0],E.jfix(s,o[1]))) if t2 else (lambda o:o); b=list(K[i]); kn=tuple(K[7]); now=fin(FE.rc(s,b,t2,kn)); new=fin(FE.rc(s,b+[f'p1_{q}',f'p3_{q}'],t2,kn+('走りのNN',),nm)); ok=s.cmp(f'【決めごと】{nm}：過去の走りを読む NN を足した形 と 今の候補の形',new,now)
        f=np.r_[0,np.flatnonzero(np.diff(s.G))+1]; y=s.D['年'].to_numpy()[f]; vn=s.D['_v'].to_numpy()[f]; d=s.L3(new[1])-s.L3(now[1]); print('  年ごとの3着内の差',{int(k):round(float(d[y==k].mean()),5) for k in np.unique(y)},'場ごと（A／B）',{k:tuple(round(float(d[(vn==k)&(s.rp==p)].mean()),5) for p in 'AB') for k in np.unique(vn)})
        alt=fin(FE.rc(s,b[:4]+[f'p1_{q}',f'p3_{q}'],t2,('走りのNN',))); s.cmp(f'{nm}：名前の NN を抜いて、走りの NN だけにした形 と 今の候補の形（数字だけ）',alt,now)
        k=np.bincount(s.G,s.D['中初'].to_numpy())[s.G]; b0=np.bincount(s.G,s.D['初'].to_numpy())[s.G]
        for t,m in (('中央から初戦の馬が1頭以上（初出走3頭以上を除く）',(k>=1)&(b0<3)),('中央から初戦の馬がいない（初出走3頭以上を除く）',(k==0)&(b0<3))): u=E.Set(s.D[m]); u.cmp(f'{nm}：{t}（数字だけ）',(new[0][m],new[1][m]),(now[0][m],now[1][m]))
