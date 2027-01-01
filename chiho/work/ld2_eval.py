# LD2 の答え合わせ（検証計画 LD2。結果を見る前に置いた）：本番の作り（a b e／c f・枠・NQ1・KS5・来かた・来た場・帯 KN2・騎手のずれ KZ5）を、片方の期間で決めてもう片方に当てる。
# 今の形＝nk_rt1_pred（順）と nk_m6b_pred（HGBの3着内・着差）、新しい形＝nk_ld2_pred の V1（全部の場で学ぶ）、V4＝順を学ぶモデルを3か月ごとに学び直す。どれも同じ決め直しをする。
import glob, sys, json, numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0,'/home/claude/boat-oriten/chiho/jra'); import jk_q1
S='/home/claude/chiho-keiba'; K=['競馬場','競走年月日','レース番号']; rng=np.random.default_rng(92); num=lambda s:pd.to_numeric(s,errors='coerce')
rd=lambda pat,cols=None:pd.concat([pd.read_csv(f,dtype={k:str for k in K},usecols=cols) for f in sorted(glob.glob(f'{S}/data/exp/{pat}_20*.csv.gz'))],ignore_index=True)
A0=rd('nk_ld2_pred'); A0['馬番']=num(A0['馬番']); A0['まとまり']=A0['まとまり'].astype(str)
CN=['順1・2ワイド','順1・2馬連','順1〜3に3着内2頭','順1〜3に1・2着','順1〜4に1・2着','順1の3着内','順1の1着']
class Set:
    """レースの中の計算・当て分け・候補・ブートストラップ"""
    def __init__(s,D):
        D=D.sort_values(K+['馬番']).reset_index(drop=True); s.D=D; s.G=D.groupby(K,sort=False).ngroup().to_numpy(); s.N=s.G.max()+1; s.n=np.bincount(s.G); s.m3=np.minimum(3,s.n)[s.G].astype(float)
        s.y1=(D['勝'].to_numpy()==1).astype(float); s.y3=(D['3着内'].to_numpy()>0).astype(float); s.ch=num(D['着']).to_numpy(); s.per=np.where(D['年'].to_numpy()<=2023,'A','B'); f=np.r_[0,np.flatnonzero(np.diff(s.G))+1]; s.rp=s.per[f]; s.rd=D['競走年月日'].to_numpy()[f]; s.iw=np.flatnonzero(s.y1>0); s.pp=num(D['人気']).fillna(99).to_numpy()
    def gs(s,v): return np.bincount(s.G,v,s.N)[s.G]
    def n1(s,v): return v/s.gs(v)
    def n3(s,v,k=1):
        v=np.asarray(v,float)
        for _ in range(k): v=np.clip(v*s.m3/s.gs(v),1e-4,.97)
        return v
    def L3(s,q): q=s.n3(q,6); return np.bincount(s.G,-(s.y3*np.log(q)+(1-s.y3)*np.log(1-q)),s.N)/s.n
    def L1(s,p): return np.bincount(s.G[s.iw],-np.log(np.clip(p[s.iw],1e-9,1)),s.N)/np.bincount(s.G[s.iw],None,s.N)
    def cand(s,q,p):
        o=np.lexsort((-p,-q,s.G)); r=s.G[o]; st=np.r_[0,np.flatnonzero(np.diff(r))+1]; c=np.arange(len(o))-np.repeat(st,np.diff(np.r_[st,len(o)])); pos=np.empty(len(o),int); pos[o]=c; a=s.y3>0; b=s.ch<=2; f=lambda m,k:np.bincount(s.G,((pos<k)&m),s.N)
        return np.column_stack([f(a,2)>=2,f(b,2)>=2,f(a,3)>=2,f(b,3)>=2,f(b,4)>=2,f(a,1)>=1,f(s.y1>0,1)>=1]).astype(float)
    def ci(s,x,p):
        k=s.rp==p; u,ix=np.unique(s.rd[k],return_inverse=True); a=np.bincount(ix,x[k]); n=np.bincount(ix); w=rng.multinomial(len(u),np.ones(len(u))/len(u),size=2000); b=(w@a)/(w@n); return x[k].mean(),*np.percentile(b,[2.5,97.5])
    def cmp(s,t,new,old):
        d=s.L3(new[1])-s.L3(old[1]); e=s.L1(new[0])-s.L1(old[0]); c0=s.cand(old[1],old[0]); c=s.cand(new[1],new[0]); cp=s.cand(1/(s.pp+.01),1/(s.pp+.01)); print('##',t); res=[]
        for p in 'AB':
            k=s.rp==p; a=s.ci(d,p); b=s.ci(e,p); h=(c[k]-c0[k]).mean(0)*100; res.append((a,h)); print(f'  {p} {k.sum()}レース 3着内 今{s.L3(old[1])[k].mean():.5f} 差{a[0]:+.5f}({a[1]:+.5f}〜{a[2]:+.5f}) ｜ 1着 今{s.L1(old[0])[k].mean():.5f} 差{b[0]:+.5f}({b[1]:+.5f}〜{b[2]:+.5f})')
            print('     '+' '.join(f'{n} {c0[k][:,i].mean()*100:.2f}→{c[k][:,i].mean()*100:.2f}({h[i]:+.2f})人気{cp[k][:,i].mean()*100:.2f}' for i,n in enumerate(CN)))
        ok=all(r[0][2]<0 for r in res) and not any(res[0][1][i]<0 and res[1][1][i]<0 for i in range(5)); print('  決めごと：','通る' if ok else '通らない'); return ok
BB=np.array([0,.05,.10,.20,.30,.40,.50,.60,.70,.80,1.01])
def chain(s,p1,p3,h,mg,fitm,plain=False,show=None):
    """本番の作り。fitm（行の真偽）で値を決めて、全部の行に当てる。plain＝順を学ぶモデルだけ（h・着差を使わない）"""
    D=s.D; rk=s.G; l1=np.log(np.clip(s.n1(p1),1e-6,1)); hh=s.n3(h); lh=np.log(hh); mm=mg-(s.gs(mg)/s.n[rk]); z=np.zeros(len(D))
    if plain: lh,mm,hh=z,z,s.n3(p3)
    def P1(w): q=w[0]*l1+w[1]*lh-w[2]*mm; q=np.exp(q-np.maximum.reduceat(q,np.r_[0,np.flatnonzero(np.diff(rk))+1])[rk]); return s.n1(q)
    m3=s.n3(np.where(D['五場走数'].to_numpy()==0,hh,s.n3(p3))); lm=np.log(m3); P3=lambda c:s.n3(np.exp(c[0]*lm-c[1]*mm)); wi=(s.y1>0)&fitm; NM=dict(method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-7,maxiter=2000)); R={}
    r=minimize(lambda w:float(-np.log(np.clip(P1([w[0],*((0,0) if plain else w[1:])])[wi],1e-6,1)).mean()),[1.0] if plain else [1.0,.2,.05],**NM).x; R['a b e']=np.round(r,3).tolist(); p=P1([r[0],*((0,0) if plain else r[1:])])
    def l3(c): q=P3([c[0],0 if plain else c[1]])[fitm]; y=s.y3[fitm]; return float(-(y*np.log(q)+(1-y)*np.log(1-q)).mean())
    r=minimize(l3,[.9] if plain else [.75,.25],**NM).x; R['c f']=np.round(r,3).tolist(); q=P3([r[0],0 if plain else r[1]])
    w=num(D['枠番']).to_numpy(); wg=D['競馬場'].str.strip().to_numpy()+np.where(w<=2,'内',np.where(w<=6,'中','外')); u,ix=np.unique(wg,return_inverse=True); v=(np.bincount(ix[fitm],s.y1[fitm],len(u))+50)/(np.bincount(ix[fitm],p[fitm],len(u))+50); k=v[ix].copy(); k[np.isnan(w)]=1; p=s.n1(p*k)
    X=D[['勝']+jk_q1.NEEDS_NAR].copy(); X['p1']=p; X['g']=rk; th=jk_q1.fit1(X[fitm].reset_index(drop=True),'nar','g'); p=jk_q1.apply(pd.Series(p),X,th,pd.Series(rk),'nar').to_numpy()
    bw=num(D['前体重']).to_numpy(); ra=num(D['負担重量']).to_numpy()/bw; lw=np.select([np.isnan(bw),bw<420,bw<450,bw<480,bw<510],[4,0,1,9,2],3); lr=np.select([np.isnan(ra),ra<.11,ra<.12,ra<.13],[3,0,9,1],2); XX=np.column_stack([lw==i for i in range(5)]+[lr==i for i in range(4)]).astype(float)
    gm,gi=np.unique(rk[fitm],return_inverse=True); lp=np.log(p[fitm]); ym=s.y1[fitm]; Xm=XX[fitm]; st=np.r_[0,np.flatnonzero(np.diff(gi))+1]
    def f(t): a=lp+Xm@t; a=a-np.maximum.reduceat(a,st)[gi]; e=np.exp(a); b=e/np.bincount(gi,e)[gi]; return -np.log(b[ym>0]).sum()/len(gm)+1e-4*(t**2).sum(),(Xm.T@(b-ym))/len(gm)+2e-4*t
    t=minimize(f,np.zeros(9),jac=True,method='L-BFGS-B').x; p=s.n1(p*np.exp(XX@t)); R['KS5']=np.round(t,3).tolist()
    g0=np.where(D['来かた'].notna()&(D['戦目']<=3),D['来かた'].astype(str)+num(D['戦目']).fillna(9).astype(int).astype(str),''); u,ix=np.unique(g0,return_inverse=True); v=(np.bincount(ix[fitm],s.y3[fitm],len(u))+10)/(np.bincount(ix[fitm],q[fitm],len(u))+10); v[u=='']=1; q=s.n3(q*v[ix]); R['来かた']={a:round(float(b),3) for a,b in zip(u,v) if a}
    fr=((D['来かた']=='ほかの地方')&(num(D['戦目'])==1)).to_numpy(); fv=D['前場'].astype(str).to_numpy(); k1=np.ones(len(D)); k3=np.ones(len(D))
    for v0,y,a,kk in (('大井',s.y1,p,k1),('浦和',s.y1,p,k1),('大井',s.y3,q,k3),('船橋',s.y3,q,k3)): m=fr&(fv==v0); kk[m]=(y[m&fitm].sum()+10)/(a[m&fitm].sum()+10)
    p=s.n1(p*k1); q=s.n3(q*k3); b=np.clip(np.searchsorted(BB,q,side='right')-1,0,9); v=(np.bincount(b[fitm],s.y3[fitm],10)+50)/(np.bincount(b[fitm],q[fitm],10)+50); q=s.n3(q*v[b]); R['帯']=np.round(v,3).tolist()
    if show: print(f'   {show} 決めた値',{k:v for k,v in R.items()})
    return p,q
def jfix(s,q,win=365,k=50):
    """騎手のずれの直し（KZ5）：騎手×地域ごとの、その日より前の365日の 来た数÷見込みの和"""
    D=s.D; key=D['騎鍵'].to_numpy(); T=(pd.to_datetime(D['競走年月日'])-pd.Timestamp('2021-01-01')).dt.days.to_numpy(); d=pd.DataFrame({'k':key,'t':T,'a':s.y3,'p':q}).groupby(['k','t'])[['a','p']].sum().reset_index(); th=np.zeros(len(D)); idx=pd.DataFrame({'k':key}).groupby('k').indices
    for j,z in d.groupby('k'): ix=idx[j]; t=z['t'].to_numpy(); ca=np.r_[0,z['a'].cumsum()]; cp=np.r_[0,z['p'].cumsum()]; hi=np.searchsorted(t,T[ix],'left'); lo=np.searchsorted(t,T[ix]-win,'left'); th[ix]=np.log((ca[hi]-ca[lo]+k)/(cp[hi]-cp[lo]+k))
    z=1/(1+np.exp(-(np.log(q/(1-q))+th))); return s.n3(z,8)
def whole(s,cols,name,plain=False,show=False):
    """A で決めて B に、B で決めて A に当てた見込み（期間の外で決めた値だけで作る）"""
    a=[s.D[c].to_numpy(float) for c in cols]; p=np.empty(len(s.D)); q=np.empty(len(s.D))
    for tr,te in (('A','B'),('B','A')): x,y=chain(s,*a,s.per==tr,plain,f'{name} {tr}' if show else None); m=s.per==te; p[m]=x[m]; q[m]=y[m]
    return p,jfix(s,q)
if __name__=='__main__':
    R1=rd('nk_rt1_pred',K+['馬番','pl_1_n_def','pl_3_n_def']); M6=rd('nk_m6b_pred',K+['馬番','h_EV','mg_EV'])
    for X in (R1,M6): X['馬番']=num(X['馬番'])
    D=A0[A0['まとまり']=='5'].merge(R1,on=K+['馬番'],how='inner').merge(M6,on=K+['馬番'],how='inner'); J=pd.read_pickle('/tmp/all_h.pkl'); J['馬番']=num(J['馬番']); J['騎鍵']=J['騎手名'].astype(str)+'|'+J['騎手所属'].astype(str).str.strip(); J['競走年月日']=J['競走年月日'].astype(str) if '競走年月日' in J else J['日'].astype(str); J['競馬場']=J['競馬場'].astype(str) if '競馬場' in J else J['場'].astype(str)
    J['_v']=J['競馬場'].str.strip(); J['_r']=num(J['レース番号']); D['_v']=D['競馬場'].str.strip(); D['_r']=num(D['レース番号']); D=D.merge(J[['_v','競走年月日','_r','馬番','騎鍵']].drop_duplicates(['_v','競走年月日','_r','馬番']),on=['_v','競走年月日','_r','馬番'],how='left'); D['騎鍵']=D['騎鍵'].fillna('無')+'|'+D['_v'].map({'盛岡':'岩手','水沢':'岩手','園田':'兵庫','姫路':'兵庫','笠松':'笠松'})
    g=D.groupby(K); ok=(g['勝'].transform('sum')>=1)&(g['3着内'].transform('sum')>=3)&(D['n']>=5)&(g['馬番'].transform('size')==D['n'])&D[['p1_V1','p3_V1','h_V1','mg_V1','p1_V4','p3_V4','pl_1_n_def','pl_3_n_def','h_EV','mg_EV']].notna().all(axis=1).groupby([D[k] for k in K]).transform('all'); print('5場 レース',g.ngroups,'うち使う',D[ok].groupby(K).ngroups,'騎手の鍵の無い馬',int((D['騎鍵'].str.startswith('無')).sum())); s=Set(D[ok])
    now=whole(s,['pl_1_n_def','pl_3_n_def','h_EV','mg_EV'],'今',show=True); new=whole(s,['p1_V1','p3_V1','h_V1','mg_V1'],'新',show=True); new4=whole(s,['p1_V4','p3_V4','h_V1','mg_V1'],'新V4'); pl=whole(s,['p1_V1','p3_V1','h_V1','mg_V1'],'順だけ',plain=True)
    s.cmp('【決めごと】新しい形（全部の場で学ぶ） と 今の形',new,now); s.cmp('【決めごと】V4（3か月ごとに学び直す） と 新しい形',new4,new); s.cmp('V4 と 今の形（数字だけ）',new4,now); s.cmp('順を学ぶモデルだけ と 新しい形（数字だけ）',pl,new)
    for v in ('盛岡','水沢','園田','姫路','笠松'):
        m=(s.D['_v']==v).to_numpy(); t=Set(s.D[m]); t.cmp(f'新しい形 と 今の形 {v}（数字だけ）',(new[0][m],new[1][m]),(now[0][m],now[1][m]))
    np.savez('/tmp/ld2_q.npz',now1=now[0],now3=now[1],new1=new[0],new3=new[1],v41=new4[0],v43=new4[1]); s.D.to_pickle('/tmp/ld2_D.pkl')
    print('\n==== 順を学ぶモデルの形でくらべる（V5・外の場） ====')
    X=A0.copy(); g=X.groupby(K); X=X[(g['勝'].transform('sum')>=1)&(g['3着内'].transform('sum')>=3)&(X['n']>=5)&(g['馬番'].transform('size')==X['n'])]
    Z=Set(X[X['p1_V5'].notna()]); f=lambda s,v:(s.D[f'p1_{v}'].to_numpy(float),s.D[f'p3_{v}'].to_numpy(float)); Z.rp=np.where(Z.rp=='B',np.where(np.char.startswith(Z.rd.astype(str),'2024'),'A','B'),'A'); Z.cmp('V1（2017年から） と V5（直近5年）。14場・2024年＝A、2025・26年＝B（数字だけ）',f(Z,'V1'),f(Z,'V5'))
    for gno,nm in (('1','名古屋・金沢'),('2','佐賀・高知'),('3','門別'),('4','南関東')): t=Set(X[(X['まとまり']==gno)&X['p1_own'].notna()]); t.cmp(f'【決めごと】外の場 {nm}：全部の場で学ぶ と まとまりごと',f(t,'V1'),f(t,'own')); t.cmp(f'外の場 {nm}：V4 と V1（数字だけ）',f(t,'V4'),f(t,'V1'))
