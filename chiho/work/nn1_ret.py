# 数字だけ（決めごとなし）：今朝までの形・全部の場で学ぶ形・NN入りの形で、同じ買い方をした時の戻り（5場、100円ずつ。締切の人気と払戻）
import sys, glob, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E
S=E.S; num=E.num; D=pd.read_pickle('/tmp/ld2_D.pkl'); z=np.load('/tmp/ld2_q.npz'); D['_1']=z['now1']; D['_3']=z['now3']; B=E.rd('nk_nn1_pred'); B['馬番']=num(B['馬番']); D=D.merge(B[E.K+['馬番','p1_NN','p3_NN']],on=E.K+['馬番'],how='left'); s=E.Set(D); rng=np.random.default_rng(93); O={'今朝まで':(s.D['_1'].to_numpy(),s.D['_3'].to_numpy())}
for nm,co in (('全部の場',R.COL),('NN入り',R.COL+['p1_NN','p3_NN'])):
    c=[s.D[x].to_numpy(float) for x in co]; p=np.empty(len(s.D)); q=np.empty(len(s.D))
    for tr,te in (('A','B'),('B','A')): x,y,_=R.run(s,c,s.per==tr,None,True); k=s.per==te; p[k]=x[k]; q[k]=y[k]
    O[nm]=(p,E.jfix(s,q))
P=pd.concat([pd.read_csv(f,dtype=str,keep_default_na=False) for y in range(2021,2027) for f in glob.glob(f'{S}/data/race/{y}*/*payback*.csv.gz')],ignore_index=True); P['v']=P['競馬場'].str.strip(); P['r']=num(P['レース番号']); P=P.drop_duplicates(['v','競走年月日','r'])
rd=pd.DataFrame({'g':s.G,'v':s.D['競馬場'].str.strip(),'競走年月日':s.D['競走年月日'],'r':num(s.D['レース番号'])}).drop_duplicates('g').merge(P,on=['v','競走年月日','r'],how='left').sort_values('g'); print('払戻の無いレース',int(rd['単勝組番'].isna().sum())); N=s.N
W={}; F={}; Q={}; U={}
for g,a,y in zip(rd['g'],num(rd['単勝組番']),num(rd['単勝払戻金（円）'])): W[(g,a)]=y
for i in (1,2,3):
    for g,a,y in zip(rd['g'],num(rd[f'複勝組番{i}']),num(rd[f'複勝払戻金{i}（円）'])): F[(g,a)]=y
    for g,a,b,y in zip(rd['g'],num(rd[f'ワイド組番{i}馬番1']),num(rd[f'ワイド組番{i}馬番2']),num(rd[f'ワイド払戻金{i}（円）'])): Q[(g,min(a,b),max(a,b))]=y
for g,a,b,y in zip(rd['g'],num(rd['馬複組番1']),num(rd['馬複組番2']),num(rd['馬複払戻金（円）'])): U[(g,min(a,b),max(a,b))]=y
no=s.D['馬番'].to_numpy(float); has=rd['単勝組番'].notna().to_numpy() & (rd['単勝組番']!='').to_numpy()
def pos(k): o=np.lexsort((-k[0],-k[1],s.G)); r=s.G[o]; st=np.r_[0,np.flatnonzero(np.diff(r))+1]; c=np.arange(len(o))-np.repeat(st,np.diff(np.r_[st,len(o)])); x=np.empty(len(o),int); x[o]=c; return x
def rep(nm,rows):      # rows：(レース, 戻り円)
    g=np.array([a for a,_ in rows]); y=np.array([0. if b is None or b!=b else b for _,b in rows]); k=has[g]; g,y=g[k],y[k]; out=[]
    for p in 'AB':
        m=s.rp[g]==p; d=s.rd[g[m]]; u,ix=np.unique(d,return_inverse=True); a=np.bincount(ix,y[m]); n=np.bincount(ix); w=rng.multinomial(len(u),np.ones(len(u))/len(u),size=1000); b=(w@a)/(w@n); lo,hi=np.percentile(b,[2.5,97.5]); out.append(f'{p} {m.sum():,}点 当{(y[m]>0).mean()*100:.1f}% 戻{y[m].mean():.1f}%({lo:.0f}〜{hi:.0f})')
    print('   ',nm,' ｜ '.join(out))
pop=s.pp; T={**O,'人気順':(1/(pop+.01),)*2}
for nm,(p,q) in T.items():
    x3=pos((p,q)); x1=pos((q,p)); print('##',nm); one=lambda m:[(int(g),W.get((g,a))) for g,a in zip(s.G[m],no[m])]; two=lambda m:[(int(g),F.get((g,a))) for g,a in zip(s.G[m],no[m])]
    rep('1着1位の単勝',one(x1==0)); rep('3着内1位の複勝',two(x3==0)); a=np.full(N,np.nan); b=np.full(N,np.nan); a[s.G[x3==0]]=no[x3==0]; b[s.G[x3==1]]=no[x3==1]; pr=[(g,min(u,v),max(u,v)) for g,(u,v) in enumerate(zip(a,b))]
    rep('1・2位のワイド',[(k[0],Q.get(k)) for k in pr]); rep('1・2位の馬連',[(k[0],U.get(k)) for k in pr])
    if nm!='人気順': rep('3着内1〜3位で4番人気以下の複勝',two((x3<3)&(pop>=4))); rep('1着1位で2番人気以下の単勝',one((x1==0)&(pop>=2))); rep('1着1〜3位で4〜6番人気の単勝',one((x1<3)&(pop>=4)&(pop<=6)))
