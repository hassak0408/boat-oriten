# NN2 の答え合わせ（検証計画 NN2。結果を見る前に置いた）：今の本番（木 V1＋NN）の、NN だけを V8a（昔の分も学ぶ）・V8b（乱数6つ）に替える。値は期間の外で決める。
# LD3b は5場で通らず外の場で通ったので、くらべる相手は 5場＝今の本番、外の場＝木だけ V6b に替えた形
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E, nn1_eval as N1
D=N1.D
for f,c in (('nk_ld3_pred',['p1_V6b','p3_V6b']),('nk_nn2_pred',['p1_NNo','p3_NNo','p1_NNs','p3_NNs'])): B=E.rd(f); B['馬番']=E.num(B['馬番']); D=D.merge(B[E.K+['馬番']+c],on=E.K+['馬番'],how='inner')
for k in '13': D[f'p{k}_NN6']=(D[f'p{k}_NN']+D[f'p{k}_NNs'])/2
for k in '13': D[f'p{k}_NN3o']=(D[f'p{k}_NN']+D[f'p{k}_NNs']+D[f'p{k}_NNo'])/3
print('年ごとの頭',D.groupby('年').size().to_dict())
for nm,sel,t2,v in (('5場',D['まとまり']=='5',True,'V1'),('外の場',D['まとまり']!='5',False,'V6b')):
    s=E.Set(D[sel]); T=[f'p1_{v}',f'p3_{v}','h_V1','mg_V1']; now=N1.cross(s,T+['p1_NN','p3_NN'],t2); O={}
    for a,n in (('NNo','V8a 昔の分も学ぶ NN'),('NN6','V8b 乱数6つの NN')): O[a]=N1.cross(s,T+[f'p1_{a}',f'p3_{a}'],t2,n); s.cmp(f'【決めごと】{nm}：{n} と 今（木は {v}）',O[a],now)
    x=N1.cross(s,T+['p1_NN3o','p3_NN3o'],t2); s.cmp(f'{nm}：NN 3通りの平均（今3つ・足し3つ・昔も3つ。数字だけ）',x,now); y=N1.cross(s,['p1_V6b','p3_V6b','h_V1','mg_V1','p1_NNo','p3_NNo'],t2); s.cmp(f'{nm}：木も NN も昔の分を学ぶ（数字だけ）',y,now)
