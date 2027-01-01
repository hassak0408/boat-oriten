# BP1：前走大敗の中身・相対着差・騎手×馬のコンビ・乗り替わりの質が、うちの見込みに足りない物か（検証計画 BP1。数える前に書いた）
import pandas as pd, numpy as np, glob
from scipy.optimize import minimize, minimize_scalar
S='/home/claude/chiho-keiba'; rng=np.random.default_rng(77); num=lambda s:pd.to_numeric(s,errors='coerce')
use=['競馬場','競走年月日','レース番号','馬番','馬名','生年月日','騎手名','騎手所属','着順','タイム','上がり3F']
X=pd.concat([pd.read_csv(f,dtype=str,keep_default_na=False,usecols=use) for y in range(2018,2027) for f in glob.glob(f'{S}/data_all/race/{y}*/*horselist*.csv.gz')],ignore_index=True)
X['場']=X['競馬場'].str.strip(); X=X[~X['場'].str.contains('帯広')].drop_duplicates(['場','競走年月日','レース番号','馬番']); X['日']=X['競走年月日'].str.replace(r'\D','',regex=True); X['着']=num(X['着順']); X=X[X['着'].notna()].copy()
L=pd.concat([pd.read_csv(f,dtype=str,keep_default_na=False,usecols=['競馬場','競走年月日','レース番号','距離']) for y in range(2018,2027) for f in glob.glob(f'{S}/data_all/race/{y}*/*racelist*.csv.gz')],ignore_index=True); L['場']=L['競馬場'].str.strip(); L['日']=L['競走年月日'].str.replace(r'\D','',regex=True); L=L.drop_duplicates(['場','日','レース番号']); X=X.merge(L[['場','日','レース番号','距離']],on=['場','日','レース番号'],how='left')
X['rid']=X['場']+X['日']+X['レース番号'].str.zfill(2); g=X.groupby('rid'); X['n']=g['着'].transform('size'); X=X[X['n']>=5].copy()
def sec(s):
    s=str(s).strip().replace(':','').replace('.','')
    if not s.isdigit(): return np.nan
    v=int(s); return (v//1000)*60+(v%1000)/10
X['秒']=X['タイム'].map(sec); X['上']=num(X['上がり3F']); g=X.groupby('rid'); X['着率']=(X['着']-1)/(X['n']-1); X['上率']=(g['上'].rank(method='min')-1)/(X['n']-1); X['相']=(X['秒']-g['秒'].transform('mean'))/num(X['距離'])*1000
X['w3']=(X['着']<=3)*1.; X['馬']=X['馬名']+X['生年月日']; X['騎']=X['騎手名']+'|'+X['騎手所属'].str.strip(); X['t']=(pd.to_datetime(X['日'])-pd.Timestamp('2018-01-01')).dt.days; X['R']=X['レース番号'].astype(int); X['番i']=num(X['馬番']).astype(int); X=X.sort_values(['t','rid','番i']).reset_index(drop=True)
p=X.groupby('馬'); X['前着率']=p['着率'].shift(); X['前上率']=p['上率'].shift(); X['前相']=p['相'].shift(); X['前騎']=p['騎'].shift()
def past(key,win,col='w3'):
    """同じ key の、その日より前の win 日の和と数"""
    d=X.groupby([key,'t'])[col].agg(['sum','size']).reset_index(); s=np.zeros(len(X)); c=np.zeros(len(X)); T=X['t'].values; ix=X.groupby(key).indices
    for k,z in d.groupby(key):
        t=z['t'].values; a=np.r_[0,z['sum'].cumsum().values]; b=np.r_[0,z['size'].cumsum().values]; i=ix[k]; hi=np.searchsorted(t,T[i],'left'); lo=np.searchsorted(t,T[i]-win,'left'); s[i]=a[hi]-a[lo]; c[i]=b[hi]-b[lo]
    return s,c
X['組']=X['馬']+'#'+X['騎']; hs,hc=past('馬',1095); ps,pc=past('組',1095); rh=(hs+2*.3)/(hc+2); X['③']=(ps+2*rh)/(pc+2)-rh; X['コンビ数']=pc
X['騎場']=X['騎']+'#'+X['場']; js,jc=past('騎場',365); X['騎率']=(js+50*.3)/(jc+50)
# 前走の騎手の、今日の場での365日（その日より前）の率：騎手×場×日の表から引く
d=X.groupby(['騎場','t'])['w3'].agg(['sum','size']).reset_index(); tb={k:(z['t'].values,np.r_[0,z['sum'].cumsum().values],np.r_[0,z['size'].cumsum().values]) for k,z in d.groupby('騎場')}
def rate(k,t):
    if k not in tb: return .3
    a,b,c=tb[k]; hi=np.searchsorted(a,t,'left'); lo=np.searchsorted(a,t-365,'left'); return (b[hi]-b[lo]+15)/(c[hi]-c[lo]+50)
M=pd.read_pickle('/tmp/kz4_M.pkl'); M['p3b']=np.load('/tmp/kz5_q.npz')['p3']; M=M.merge(X[['場','日','R','番i','前着率','前上率','前相','前騎','騎','騎率','③','コンビ数','t']],on=['場','日','R','番i'],how='left',suffixes=('','_x'))
ch=M['前騎'].notna()&(M['前騎']!=M['騎']); pr=np.array([rate(f'{a}#{v}',t) if c else np.nan for a,v,t,c in zip(M['前騎'],M['場'],M['t_x'],ch)]); M['④']=np.where(ch,M['騎率']-pr,0.)
M['①']=np.where(M['前着率']>.5,M['前着率']-M['前上率'],0.); M['②']=M['前相'].clip(-4,8); FE=['①','②','③','④']; rk=M['rid'].factorize()[0]; nr=rk.max()+1
Z=np.column_stack([((M[f]-M[f].mean())/M[f].std()).fillna(0).clip(-5,5).values for f in FE]); print('材料のある割合',{f:round(float(M[f].notna().mean()),2) for f in FE},'①が0でない',round(float((M['①'].fillna(0)!=0).mean()),2),'コンビ3回以上',round(float((M['コンビ数']>=3).mean()),2),'乗り替わり',round(float(ch.mean()),2))
w3=M['w3'].values; w1=M['w1'].values; p3=M['p3b'].values; p1=M['p1'].values; mp=M['期'].values; lg=np.log(p3/(1-p3)); iw=np.flatnonzero(w1>0)
def norm3(q):
    for _ in range(8): q=np.minimum(q*(3/np.bincount(rk,q,nr))[rk],.97)
    return np.clip(q,1e-4,.97)
n1=lambda q:q/np.bincount(rk,q,nr)[rk]; ll=lambda q:np.bincount(rk,-(w3*np.log(q)+(1-w3)*np.log(1-q)),nr)/np.bincount(rk,None,nr); l1=lambda q:np.bincount(rk[iw],-np.log(q[iw]),nr)/np.bincount(rk[iw],None,nr)
rd=pd.DataFrame({'r':rk,'日':M['日'],'期':mp}).drop_duplicates('r').sort_values('r'); per=rd['期'].values; day=rd['日'].values; L0=ll(p3); B0=l1(p1)
def ci(v,pp):
    k=per==pp; u,ix=np.unique(day[k],return_inverse=True); a=np.bincount(ix,v[k]); n=np.bincount(ix); w=rng.multinomial(len(u),np.ones(len(u))/len(u),size=2000); b=(w@a)/(w@n); return v[k].mean(),*np.percentile(b,[2.5,97.5])
NM=['順1・2ワイド','順1・2馬連','順1〜3に3着内2頭','順1〜3に1・2着','順1〜4に1・2着']
def cand(q3,q1):
    o=np.lexsort((-q1,-q3,rk)); r=rk[o]; st=np.r_[0,np.flatnonzero(np.diff(r))+1]; c=np.arange(len(M))-np.repeat(st,np.diff(np.r_[st,len(M)])); pos=np.empty(len(M),int); pos[o]=c; a=w3>0; b=M['着'].values<=2; f=lambda m,k:np.bincount(rk,((pos<k)&m),nr)
    return np.column_stack([f(a,2)>=2,f(b,2)>=2,f(a,3)>=2,f(b,3)>=2,f(b,4)>=2]).astype(float)
C0=cand(p3,p1)
for nm,cols in (('①大敗のずれ',[0]),('②相対着差',[1]),('③コンビ',[2]),('④乗り替わりの質',[3]),('4つまとめて',[0,1,2,3])):
    z=Z[:,cols]; co3={}; co1={}
    for pp in 'AB':
        k=mp==pp; f=lambda b:np.mean(np.logaddexp(0,lg[k]+z[k]@b)-w3[k]*(lg[k]+z[k]@b)); co3[pp]=minimize(f,np.zeros(len(cols)),method='BFGS').x
        rr=per==pp; h=lambda b:l1(n1(p1*np.exp(z@np.atleast_1d(b))))[rr].mean(); co1[pp]=np.array([minimize_scalar(h,bounds=(-.5,.5),method='bounded',options=dict(xatol=1e-4)).x]) if len(cols)==1 else minimize(h,np.zeros(len(cols)),method='Powell',options=dict(xtol=1e-3,ftol=1e-7)).x
    o3=np.where((mp=='A')[:,None],co3['B'],co3['A']); o1=np.where((mp=='A')[:,None],co1['B'],co1['A']); q3=norm3(1/(1+np.exp(-(lg+(z*o3).sum(1))))); q1=n1(p1*np.exp((z*o1).sum(1))); d=ll(q3)-L0; e=l1(q1)-B0; c=cand(q3,p1)-C0; print('##',nm,'係数 3着内',{k:np.round(v,3).tolist() for k,v in co3.items()},'1着',{k:np.round(v,3).tolist() for k,v in co1.items()})
    for pp in 'AB': a=ci(d,pp); b=ci(e,pp); print(f'  {pp} 3着内 {a[0]:+.5f}({a[1]:+.5f}〜{a[2]:+.5f}) 1着 {b[0]:+.5f}({b[1]:+.5f}〜{b[2]:+.5f}) 候補 '+' '.join(f'{n}{c[per==pp][:,i].mean()*100:+.2f}' for i,n in enumerate(NM)))
