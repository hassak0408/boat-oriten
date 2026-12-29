# KZ5：騎手の腕（同じ馬でくらべた差）を、本番と同じ形の見込みに足す（検証計画 KZ5。数える前に書いた）
import pandas as pd, numpy as np, glob, json, sys, io, contextlib
import scipy.sparse as sp
from scipy.optimize import minimize_scalar
S='/home/claude/chiho-keiba'; rng=np.random.default_rng(55); num=lambda s:pd.to_numeric(s,errors='coerce')
# --- 腕（月ごとに前の365日、地方の全部の場） ---
use=['競馬場','競走年月日','レース番号','馬番','馬名','生年月日','騎手名','騎手所属','着順']
X=pd.concat([pd.read_csv(f,dtype=str,keep_default_na=False,usecols=use) for y in range(2020,2027) for f in glob.glob(f'{S}/data_all/race/{y}*/*horselist*.csv.gz')],ignore_index=True)
X['場']=X['競馬場'].str.strip(); X=X[~X['場'].str.contains('帯広')].drop_duplicates(['場','競走年月日','レース番号','馬番']); X['日']=X['競走年月日'].str.replace(r'\D','',regex=True); X['着']=num(X['着順']); X=X[X['着'].notna()]
X['rid']=X['場']+X['日']+X['レース番号'].str.zfill(2); X['n']=X.groupby('rid')['着'].transform('size'); X=X[X['n']>=5]; X['y']=((X['着']-1)/(X['n']-1)*9).clip(0,9); X['馬']=X['馬名']+X['生年月日']; X['騎']=X['騎手名']+'|'+X['騎手所属'].str.strip(); X['dt']=pd.to_datetime(X['日'])
X['半']=X['日'].str[:4]+np.where(X['日'].str[4:6].astype(int)<=6,'前','後')
def skill(Z,lam=20.):
    g=(Z['馬']+Z['半']).factorize()[0]; j,names=Z['騎'].factorize(); G=g.max()+1; J=len(names); C=sp.csr_matrix((np.ones(len(Z)),(g,j)),(G,J)); ng=np.asarray(C.sum(1)).ravel(); nj=np.asarray(C.sum(0)).ravel(); y=Z['y'].values; gy=np.bincount(g,y,G); jy=np.bincount(j,y,J)
    A=np.diag(nj)-(C.T@sp.diags(1/ng)@C).toarray(); b=jy-C.T@(gy/ng); return pd.Series(np.linalg.solve(A+lam*np.eye(J),b),index=names)
ms=pd.date_range('2021-01-01','2026-12-01',freq='MS'); SK={}
for m in ms: SK[m.strftime('%Y%m')]=skill(X[(X['dt']<m)&(X['dt']>=m-pd.Timedelta(days=365))])
print('腕の表',len(SK),'か月', '2026年12月の上から', SK['202612'].sort_values().head(12).round(2).to_dict())
pd.to_pickle(SK,'/tmp/kz5_SK.pkl')
# --- 5場の見込み ---
M=pd.read_pickle('/tmp/kz4_M.pkl'); rk=M['rid'].factorize()[0]; nr=rk.max()+1; M['騎']=M['騎手名']+'|'+M['騎所']; M['月']=M['日'].str[:6]
s=np.array([SK[m].get(j,0.) if m in SK else 0. for m,j in zip(M['月'],M['騎'])]); d=s-(np.bincount(rk,s,nr)/np.bincount(rk,None,nr))[rk]
fx=json.load(open('/home/claude/boat-oriten/chiho/an/nar_fix.json',encoding='utf-8'))['3着内の帯の直し']; w3=M['w3'].values; w1=M['w1'].values
def norm3(q):
    for _ in range(8): q=np.minimum(q*(3/np.bincount(rk,q,nr))[rk],.97)
    return np.clip(q,1e-4,.97)
p0=norm3(M['p3'].values.copy()); p3=norm3(p0*np.asarray(fx['値'])[np.clip(np.searchsorted(fx['帯'],p0,side='right')-1,0,len(fx['値'])-1)]); p1=M['p1'].values
lg=lambda p:np.log(p/(1-p)); sg=lambda z:1/(1+np.exp(-z)); ll=lambda q:np.bincount(rk,-(w3*np.log(q)+(1-w3)*np.log(1-q)),nr)/np.bincount(rk,None,nr); iw=np.flatnonzero(w1>0)
l1=lambda q:np.bincount(rk[iw],-np.log(q[iw]),nr)/np.bincount(rk[iw],None,nr); n1=lambda q:q/np.bincount(rk,q,nr)[rk]
rd=pd.DataFrame({'r':rk,'日':M['日'],'期':M['期']}).drop_duplicates('r').sort_values('r'); per=rd['期'].values; day=rd['日'].values; mp=M['期'].values
def ci(v,pp):
    k=per==pp; u,ix=np.unique(day[k],return_inverse=True); a=np.bincount(ix,v[k]); n=np.bincount(ix); w=rng.multinomial(len(u),np.ones(len(u))/len(u),size=2000); b=(w@a)/(w@n); return v[k].mean(),*np.percentile(b,[2.5,97.5])
NM=['順1・2のワイド','順1・2の馬連','順1〜3に3着内2頭以上','順1〜3に1・2着','順1〜4に1・2着']
def cand(q3,q1):
    o=np.lexsort((-q1,-q3,rk)); r=rk[o]; st=np.r_[0,np.flatnonzero(np.diff(r))+1]; c=np.arange(len(M))-np.repeat(st,np.diff(np.r_[st,len(M)])); pos=np.empty(len(M),int); pos[o]=c; a=w3>0; b=M['着'].values<=2; f=lambda m,k:np.bincount(rk,((pos<k)&m),nr)
    return np.column_stack([f(a,2)>=2,f(b,2)>=2,f(a,3)>=2,f(b,3)>=2,f(b,4)>=2]).astype(float)
T=M['t'].values; key=(M['騎手名']+'|'+M['騎所']+'|'+M['地']); ixs=M.assign(key=key.values).groupby('key').indices
def theta(q,win=365,k=50):
    out=np.zeros(len(M)); z=pd.DataFrame({'key':key.values,'t':T,'a':w3,'p':q}).groupby(['key','t'])[['a','p']].sum().reset_index(); dd={g:(x['t'].values,np.r_[0,x['a'].cumsum().values],np.r_[0,x['p'].cumsum().values]) for g,x in z.groupby('key')}
    for g,ix in ixs.items(): t,ca,cp=dd[g]; hi=np.searchsorted(t,T[ix],'left'); lo=np.searchsorted(t,T[ix]-win,'left'); out[ix]=np.log((ca[hi]-ca[lo]+k)/(cp[hi]-cp[lo]+k))
    return out
L0=ll(p3); B0=l1(p1); C0=cand(p3,p1)
for pp in 'AB': print(pp,'出発点（帯の直しのあと）3着内の当て分け %.5f（帯の直しの前 %.5f）'%(L0[per==pp].mean(),ll(p0)[per==pp].mean()),{n:round(C0[per==pp][:,i].mean()*100,2) for i,n in enumerate(NM)})
def rep(nm,q3,q1=None):
    dl=ll(q3)-L0; c=cand(q3,p1)-C0; print('##',nm)
    for pp in 'AB':
        x=ci(dl,pp); e=''
        if q1 is not None: y=ci(l1(q1)-B0,pp); e=f' ｜ 1着 {y[0]:+.5f}({y[1]:+.5f}〜{y[2]:+.5f})'
        print(f'  {pp} 3着内 {x[0]:+.5f}({x[1]:+.5f}〜{x[2]:+.5f}) 候補 '+' '.join(f'{n}{c[per==pp][:,i].mean()*100:+.2f}' for i,n in enumerate(NM))+e)
    return q3
qi=rep('(イ) 騎手×地域のずれ',norm3(sg(lg(p3)+theta(p3))))
f3=lambda b:norm3(sg(lg(p3)-b*d)); f1=lambda b:n1(p1*np.exp(-b*d)); b3={};b1={}
for pp in 'AB': b3[pp]=minimize_scalar(lambda b:ll(f3(b))[per==pp].mean(),bounds=(-.5,.8),method='bounded',options=dict(xatol=1e-3)).x; b1[pp]=minimize_scalar(lambda b:l1(f1(b))[per==pp].mean(),bounds=(-.5,.8),method='bounded',options=dict(xatol=1e-3)).x
print('決めた係数 β3',{k:round(v,3) for k,v in b3.items()},'β1',{k:round(v,3) for k,v in b1.items()})
ot=np.where(mp=='A','B','A'); vb3=np.array([b3[x] for x in ot]); vb1=np.array([b1[x] for x in ot])
qr=rep('(ロ) 腕の層（もう片方の期間で決めた係数）',norm3(sg(lg(p3)-vb3*d)),n1(p1*np.exp(-vb1*d))); q1r=n1(p1*np.exp(-vb1*d))
qh=rep('(ハ) (ロ)＋(イ)',norm3(sg(lg(qr)+theta(qr))))
np.savez('/tmp/kz5_q.npz',p3=p3,qi=qi,qr=qr,qh=qh,q1r=q1r,d=d)
for j in ('望月洵','渡邊竜','筒井勇','塚本征','馬渕繁','深澤杏','藤原幹'):
    k=((M['騎手名']==j)&(M['場']=='笠松')&(M['日']>='20250101')).values; print(f'   笠松 {j} 2025〜26年 {k.sum()}頭 3着内：帯の直し後{p3[k].mean()*100:.1f} (イ){qi[k].mean()*100:.1f} (ロ){qr[k].mean()*100:.1f} (ハ){qh[k].mean()*100:.1f} 実際{w3[k].mean()*100:.1f} ｜ 1着 {p1[k].mean()*100:.1f}→(ロ){q1r[k].mean()*100:.1f} 実際{w1[k].mean()*100:.1f} 腕の差d {d[k].mean():+.2f}')
q=pd.qcut(d,10,duplicates='drop'); 
for pp in 'AB': k=mp==pp; g=pd.DataFrame({'d':q[k],'p':p3[k],'r':qr[k],'w':w3[k]}).groupby('d',observed=True).mean()*100; print(pp,'腕の差の10等分：実際−帯の直し後',(g['w']-g['p']).round(1).tolist(),'実際−(ロ)',(g['w']-g['r']).round(1).tolist())
