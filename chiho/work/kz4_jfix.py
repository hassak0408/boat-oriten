# KZ4：騎手×地域ごとの、AIとのずれを、その日より前の365日の成績で直す（検証計画 KZ4。数える前に書いた）
import pandas as pd, numpy as np, glob, sys
S='/home/claude/chiho-keiba'; rng=np.random.default_rng(44); num=lambda s:pd.to_numeric(s,errors='coerce')
A=pd.read_pickle('/tmp/all_h.pkl'); A['R']=num(A['レース番号']).astype(int); A['番i']=num(A['馬番']); A=A.dropna(subset=['番i']); A['番i']=A['番i'].astype(int); A['騎所']=A['騎手所属'].str.strip()
N=pd.concat([pd.read_csv(f'{S}/data/exp/nk_rt1_pred_{y}.csv.gz',usecols=['競馬場','競走年月日','レース番号','馬番','pl_1_n_def','pl_3_n_def']) for y in range(2021,2027)]).dropna(subset=['馬番']); N['日']=N['競走年月日'].astype(str); N['R']=num(N['レース番号']).astype(int); N['番i']=N['馬番'].astype(int); N['場']=N['競馬場'].str.strip()
M=N.merge(A[['場','日','R','番i','着','騎手名','騎所','人']],on=['場','日','R','番i'],how='inner'); M['rid']=M['場']+M['日']+M['R'].astype(str).str.zfill(2); M['w1']=(M['着']==1)*1.0; M['w3']=(M['着']<=3)*1.0
g=M.groupby('rid'); M['n']=g['w3'].transform('size'); ok=(g['w1'].transform('sum')>=1)&(g['w3'].transform('sum')>=3)&(M['n']>=5); M=M[ok].copy(); g=M.groupby('rid')
M['p1']=M['pl_1_n_def']/g['pl_1_n_def'].transform('sum'); M['p3']=(M['pl_3_n_def']*3/g['pl_3_n_def'].transform('sum')).clip(1e-4,.98)
M['地']=M['場'].map({'盛岡':'岩手','水沢':'岩手','園田':'兵庫','姫路':'兵庫','笠松':'笠松'}); M['期']=np.where(M['日']<'20240101','A','B'); M['t']=(pd.to_datetime(M['日'])-pd.Timestamp('2021-01-01')).dt.days
M=M.sort_values(['t','rid','番i']).reset_index(drop=True); rk=M['rid'].factorize()[0]; nr=rk.max()+1; print('レース',nr,'頭',len(M),M['日'].min(),M['日'].max())
def theta(key,win,k,a,p):
    """その日より前の win 日の、実際の和と見込みの和（騎手ごと）。日ごとの累積の差で出す"""
    d=M.assign(key=key).groupby(['key','t'])[[a,p]].sum().reset_index(); out=np.zeros(len(M)); T=M['t'].values
    idx=M.assign(key=key).groupby('key').indices; dd={q:(z['t'].values,np.r_[0,z[a].cumsum().values],np.r_[0,z[p].cumsum().values]) for q,z in d.groupby('key')}
    for q,ix in idx.items():
        t,ca,cp=dd[q]; hi=np.searchsorted(t,T[ix],'left'); lo=np.searchsorted(t,T[ix]-win,'left'); out[ix]=np.log((ca[hi]-ca[lo]+k)/(cp[hi]-cp[lo]+k))
    return out
def fix3(p3,th):
    z=np.log(p3/(1-p3))+th; q=1/(1+np.exp(-z))
    for _ in range(8):
        s=np.bincount(rk,q,nr); q=np.minimum(q*(3/s)[rk],.98)
    return np.clip(q,1e-4,.98)
def fix1(p1,th): q=p1*np.exp(th); return q/np.bincount(rk,q,nr)[rk]
ll3=lambda q:-(M['w3'].values*np.log(q)+(1-M['w3'].values)*np.log(1-q))
def cand(q3,q1):
    o=np.lexsort((-q1,-q3,rk)); r=rk[o]; pos=np.empty(len(M),int); st=np.r_[0,np.flatnonzero(np.diff(r))+1]; c=np.arange(len(M))-np.repeat(st,np.diff(np.r_[st,len(M)])); pos[o]=c
    w3=M['w3'].values>0; w2=M['着'].values<=2; f=lambda m,k:np.bincount(rk,((pos<k)&m),nr)
    return np.column_stack([f(w3,2)>=2,f(w2,2)>=2,f(w3,3)>=2,f(w2,3)>=2,f(w2,4)>=2]).astype(float)
rd=pd.DataFrame({'r':rk,'日':M['日'],'期':M['期']}).drop_duplicates('r').sort_values('r'); per=rd['期'].values; day=rd['日'].values
def ci(v,pp):
    s=per==pp; u,ix=np.unique(day[s],return_inverse=True); a=np.bincount(ix,v[s]); n=np.bincount(ix); w=rng.multinomial(len(u),np.ones(len(u))/len(u),size=2000); b=(w@a)/(w@n); return v[s].mean(),*np.percentile(b,[2.5,97.5])
p1=M['p1'].values; p3=M['p3'].values; base3=np.bincount(rk,ll3(p3),nr)/np.bincount(rk,None,nr); iw=np.flatnonzero(M['w1'].values>0); b1=np.bincount(rk[iw],-np.log(p1[iw]),nr)/np.bincount(rk[iw],None,nr); c0=cand(p3,p1); NM=['順1・2のワイド','順1・2の馬連','順1〜3に3着内2頭以上','順1〜3に1・2着','順1〜4に1・2着']
for pp in 'AB': print(pp,'今のまま 候補',{n:round(c0[per==pp][:,i].mean()*100,2) for i,n in enumerate(NM)},'3着内の当て分け %.5f 1着 %.5f'%(base3[per==pp].mean(),b1[per==pp].mean()))
KR=M['騎手名']+'|'+M['騎所']+'|'+M['地']; KJ=M['騎手名']+'|'+M['騎所']
def run(t,key,win,k3,k1,full=False):
    t3=theta(key,win,k3,'w3','p3'); t1=theta(key,win,k1,'w1','p1'); q3=fix3(p3,t3); q1=fix1(p1,t1); d3=np.bincount(rk,ll3(q3),nr)/np.bincount(rk,None,nr)-base3; d1=np.bincount(rk[iw],-np.log(q1[iw]),nr)/np.bincount(rk[iw],None,nr)-b1; c=cand(q3,p1)-c0
    print('##',t); 
    for pp in 'AB': x=ci(d3,pp); y=ci(d1,pp); print(f'  {pp} 3着内の当て分け {x[0]:+.5f}({x[1]:+.5f}〜{x[2]:+.5f}) 1着 {y[0]:+.5f}({y[1]:+.5f}〜{y[2]:+.5f}) 候補 '+' '.join(f'{n}{c[per==pp][:,i].mean()*100:+.2f}' for i,n in enumerate(NM)))
    return t3,t1,q3,q1
R=run('決めた形：騎手×地域・365日・50／20',KR,365,50,20); t3,t1,q3,q1=R
np.savez('/tmp/kz4_q.npz',t3=t3,t1=t1,q3=q3,q1=q1); M.to_pickle('/tmp/kz4_M.pkl')
print('  動きの大きさ：3着内 平均%.2f・最大%.1f ポイント'%(np.abs(q3-p3).mean()*100,np.abs(q3-p3).max()*100))
for lo,hi,nm in ((.10,9,'θ3が+0.10以上（AIが低く見ていた騎手）'),(.05,.10,'+0.05〜0.10'),(-.05,.05,'−0.05〜+0.05'),(-.10,-.05,'−0.10〜−0.05'),(-9,-.10,'−0.10以下（AIが高く見ていた騎手）')):
    for pp in 'AB': s=(t3>=lo)&(t3<hi)&(M['期'].values==pp); print(f'   {nm} {pp} {s.sum()}頭 今のAI{p3[s].mean()*100:.1f}% 直した後{q3[s].mean()*100:.1f}% 実際{M["w3"].values[s].mean()*100:.1f}%')
for j in ('望月洵','渡邊竜','筒井勇','馬渕繁'):
    s=((M['騎手名']==j)&(M['場']=='笠松')&(M['日']>='20260101')).values; print(f'   笠松 {j} 2026年 {s.sum()}頭 3着内 今のAI{p3[s].mean()*100:.1f}% 直した後{q3[s].mean()*100:.1f}% 実際{M["w3"].values[s].mean()*100:.1f}% ｜ 1着 {p1[s].mean()*100:.1f}→{q1[s].mean()*100:.1f}% 実際{M["w1"].values[s].mean()*100:.1f}%')
print('---- 数字だけ ----')
run('730日',KR,730,50,20); run('180日',KR,180,50,20); run('足す数25／10',KR,365,25,10); run('足す数100／40',KR,365,100,40); run('騎手だけ（場を分けない）',KJ,365,50,20)
