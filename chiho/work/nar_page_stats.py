# 地方のページの「見方」と早見表に書いてある数字を、新しいAI（検証計画 CJ1・NN3・SQ1）の見込みで数え直す（5場。値は片方の期間で決めてもう片方に当てる。騎手のずれの直しまで）
# 早見表（AIの3着内の順×人気の帯）、レースの形（1頭抜け・2頭抜け・拮抗）、1位から流すワイド、抜けて強い、初出走・中央から初戦の頭数ごとの「上位3頭に1・2着」、外の場の早見表（参考）
# 使い方：cd /tmp/scr && python3 -I -W ignore nar_page_stats.py 形（名前｜走り｜NN）
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E, nn1_eval as N1, t3_eval as T, fin_eval as FE
kt=next((k for k in R.KATA if k in sys.argv),'名前'); K=R.KATA[kt]; ks=(K+(('NN','名前のNN'),))[7]; D=N1.D
for f,c in K[2]:
    c=[f'p1_{c}',f'p3_{c}'] if isinstance(c,str) else list(c); c=[x for x in c if x not in D]
    if c: B=E.rd(f); B['馬番']=E.num(B['馬番']); D=D.merge(B[E.K+['馬番']+c],on=E.K+['馬番'],how='inner')
D=T.jkey(D); sm=E.num(D['戦目']); D['中初']=((sm==1)&D['来かた'].isin(['中央','外（芝なし）'])).astype(int); D['初']=((sm==1)&(D['来かた']=='デビュー')).astype(int); pc=lambda v:f'{v*100:.0f}' if v==v else '—'; p1f=lambda v:f'{v*100:.1f}'
for nm,sel,t2,i in (('5場',D['まとまり']=='5',True,3),('外の場（名古屋・金沢・佐賀・高知・門別・南関東）',D['まとまり']!='5',False,4)):
    s=E.Set(D[sel]); p,q=FE.rc(s,list(K[i]),t2,ks); q=E.jfix(s,q) if t2 else q; st=np.r_[0,np.flatnonzero(np.diff(s.G))+1]; en=np.r_[st[1:],len(s.G)]; o=np.lexsort((-p,-q,s.G)); pos=np.empty(len(o),int); pos[o]=np.arange(len(o))-np.repeat(st,en-st)+1; y2=(s.ch<=2).astype(float); ok=s.pp<99; ba=np.where(pos==1,0,np.where(pos<=3,1,np.where(pos<=5,2,3))); nb=np.where(s.pp<=3,0,np.where(s.pp<=6,1,2)); print('====',kt,nm,'レース',s.N)
    for a,t in enumerate(('順 1','順 2〜3','順 4〜5','順 6〜')): print('  ',t,' ｜ '.join(f"{w} 3着内 {pc(s.y3[k].mean())}%（A {pc(s.y3[k&(s.per=='A')].mean())}・B {pc(s.y3[k&(s.per=='B')].mean())}）2着まで {pc(y2[k].mean())}%（{k.sum():,}）" for b,w in enumerate(('1〜3番人気','4〜6番人気','7番人気〜')) for k in [ok&(ba==a)&(nb==b)]))
    ix=50+10*np.log2(np.clip(p*s.n[s.G],1e-6,None)); M=[]
    for a,b in zip(st,en):
        z=ix[a:b]; r=np.argsort(-z,kind='stable'); y3=s.y3[a:b]>0; g=z[r]; w=q[a:b]; u=np.lexsort((-p[a:b],-w)); kind=1 if len(g)>1 and g[0]-g[1]>=10 else 2 if len(g)>2 and g[2]<50 else 0; mate=[j for j in r[1:] if z[j]>=55][:2] if kind==1 else []; x=np.sort(p[a:b])[::-1]
        M.append((s.per[a],kind,s.y1[a:b][r[0]],y3[r[0]],len(mate),bool(mate) and y3[r[0]] and y3[mate].any(),y3[r[0]] and y3[r[1]],s.y1[a:b][u[0]],y3[u[0]],w[u[0]],*[y3[u[0]] and y3[u[1:n+1]].any() for n in (1,2,3,4)],x[0]>=.4 and x[0]>=2*x[1],s.D['中初'].to_numpy()[a:b].sum(),s.D['初'].to_numpy()[a:b].sum(),(y2[a:b][u[:3]].sum()>=2),(y2[a:b][s.pp[a:b]<=3].sum()>=2),y3[u[:3]].sum()>=2,(s.y1[a:b][s.pp[a:b]==1]).sum(),y3[s.pp[a:b]==1].sum()))
    M=pd.DataFrame(M,columns=['per','形','形1着','形3内','相手','相手当','12ワ','順1着','順3内','z1','w1','w2','w3','w4','抜','中','初','AI12','人12','AI33','人1着','人3内']); M[[c for c in M if c!='per']]=M[[c for c in M if c!='per']].astype(float)
    for pr,m in (('A',M[M['per']=='A']),('B',M[M['per']=='B']),('全部',M)):
        e=m[m['形']==1]; f=m[m['形']==2]; h=m[m['形']==0]; g=e[e['相手']>0]; print(f"  {pr} 1頭抜け {pc(len(e)/len(m))}%：1着 {p1f(e['形1着'].mean())} 3着内 {p1f(e['形3内'].mean())} 相手なし {pc((e['相手']==0).mean())}% 相手ありのワイド2点 {p1f(g['相手当'].mean())} ｜2頭抜け {pc(len(f)/len(m))}%：ワイド {p1f(f['12ワ'].mean())} ｜拮抗 {pc(len(h)/len(m))}%：1着 {p1f(h['形1着'].mean())} 3着内 {p1f(h['形3内'].mean())} ワイド {p1f(h['12ワ'].mean())}")
        x=m[m['抜']>0]; z=m[m['z1']>=.7]; print(f"     順1の1着 {p1f(m['順1着'].mean())}（1番人気 {p1f(m['人1着'].mean())}） 3着内 {p1f(m['順3内'].mean())}（{p1f(m['人3内'].mean())}） ｜1位から1〜4点 {[p1f(m[f'w{n}'].mean()) for n in (1,2,3,4)]} 1位の3着内70%以上 {[p1f(z[f'w{n}'].mean()) for n in (1,2,3,4)]} ｜抜けて強い {len(m)/max(len(x),1):.1f}レースに1回 1着 {p1f(x['順1着'].mean())} 3着内 {p1f(x['順3内'].mean())}")
        for t,k in (('どちらもいない',(m['中']==0)&(m['初']==0)),('中央から初戦が1頭',(m['中']==1)&(m['初']==0)),('中央から初戦が2頭以上（初出走3頭未満）',(m['中']>=2)&(m['初']<3)),('初出走1〜2頭',(m['初']>=1)&(m['初']<3)),('初出走3頭以上',m['初']>=3)): v=m[k]; print(f"     {t}：{len(v)}レース 上位3頭に1・2着 AI {p1f(v['AI12'].mean())} 人気 {p1f(v['人12'].mean())} ／ 上位3頭に2頭以上 AI {p1f(v['AI33'].mean())}")
