# LD1 の答え合わせ（検証計画 LD1）：V1・V2・V3 を V0 とくらべる。3着内の当て分け（レースの合計を3にそろえた後）と、候補5つ
import pandas as pd, numpy as np, glob
S='/home/claude/chiho-keiba'; rng=np.random.default_rng(91)
M=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{S}/data/exp/nk_ld1_pred_20*.csv.gz'))],ignore_index=True); print('年ごとの頭',M.groupby('年').size().to_dict())
M['日']=M['競走年月日'].astype(str); M['rid']=M['競馬場'].str.strip()+M['日']+M['レース番号'].astype(str).str.zfill(2); M['着']=pd.to_numeric(M['着'],errors='coerce')
g=M.groupby('rid'); ok=(g['勝'].transform('sum')>=1)&(g['3着内'].transform('sum')>=3)&(g['馬番'].transform('size')>=5); M=M[ok].reset_index(drop=True); M['期']=np.where(M['年']<=2023,'A','B')
def run(M,v,title):
    M=M[M[f'p3_{v}'].notna()].reset_index(drop=True); rk=M['rid'].factorize()[0]; nr=rk.max()+1; w3=M['3着内'].values.astype(float); w1=M['勝'].values==1; ch=M['着'].values; iw=np.flatnonzero(w1)
    def n3(p):
        q=np.clip(p,1e-5,.98)
        for _ in range(6): q=np.minimum(q*(3/np.bincount(rk,q,nr))[rk],.98)
        return np.clip(q,1e-4,.98)
    ll=lambda q:np.bincount(rk,-(w3*np.log(q)+(1-w3)*np.log(1-q)),nr)/np.bincount(rk,None,nr); l1=lambda p:np.bincount(rk[iw],-np.log(np.clip(p[iw],1e-9,1)),nr)/np.bincount(rk[iw],None,nr)
    def cand(q,p):
        o=np.lexsort((-p,-q,rk)); r=rk[o]; st=np.r_[0,np.flatnonzero(np.diff(r))+1]; c=np.arange(len(M))-np.repeat(st,np.diff(np.r_[st,len(M)])); pos=np.empty(len(M),int); pos[o]=c; a=w3>0; b=ch<=2; f=lambda m,k:np.bincount(rk,((pos<k)&m),nr)
        return np.column_stack([f(a,2)>=2,f(b,2)>=2,f(a,3)>=2,f(b,3)>=2,f(b,4)>=2,f(a,1)>=1,f(w1,1)>=1,f(a,3)]).astype(float)
    NM=['順1・2ワイド','順1・2馬連','順1〜3に3着内2頭','順1〜3に1・2着','順1〜4に1・2着','順1の3着内','順1の1着','上位3頭の3着内の頭数']
    q0=n3(M['p3_V0'].values); q=n3(M[f'p3_{v}'].values); d=ll(q)-ll(q0); e=l1(M[f'p1_{v}'].values)-l1(M['p1_V0'].values); c0=cand(q0,M['p1_V0'].values); c=cand(q,M[f'p1_{v}'].values); pp=pd.to_numeric(M['人気'],errors='coerce').fillna(99).values; cp=cand(1/(pp+.01),1/(pp+.01))
    rd=pd.DataFrame({'r':rk,'日':M['日'],'期':M['期']}).drop_duplicates('r').sort_values('r'); per=rd['期'].values; day=rd['日'].values; L0=ll(q0)
    def ci(x,p):
        k=per==p; u,ix=np.unique(day[k],return_inverse=True); a=np.bincount(ix,x[k]); n=np.bincount(ix); w=rng.multinomial(len(u),np.ones(len(u))/len(u),size=2000); b=(w@a)/(w@n); return x[k].mean(),*np.percentile(b,[2.5,97.5])
    print('##',title)
    for p in 'AB':
        k=per==p
        if not k.any(): continue
        a=ci(d,p); b=ci(e,p); print(f'  {p} {k.sum()}レース 3着内の当て分け 今{L0[k].mean():.5f} 差{a[0]:+.5f}({a[1]:+.5f}〜{a[2]:+.5f}) ｜ 1着 差{b[0]:+.5f}({b[1]:+.5f}〜{b[2]:+.5f})')
        m=100*np.array([1]*7+[.01]); print('     '+' '.join(f'{n} {c0[k][:,i].mean()*m[i]:.2f}→{c[k][:,i].mean()*m[i]:.2f}（{(c[k][:,i]-c0[k][:,i]).mean()*m[i]:+.2f}）人気{cp[k][:,i].mean()*m[i]:.2f}' for i,n in enumerate(NM)))
    return d,per,rd
d,per,rd=run(M,'V1','V1 地方の全部の場で学ぶ'); run(M,'V2','V2 5場・その年の6月までで学び直す（7〜12月）'); run(M,'V3','V3 5場・直近3年だけ（数字だけ）')
M2=M[M['年']>=2021]; 
for t,m in (('このデータで初めての馬のいるレース',None),):
    f=M2[M2['五場走数']==0]['rid'].unique(); run(M2[M2['rid'].isin(f)],'V1','V1（5場で初めて走る馬のいるレースだけ。数字だけ）')
for v in ('盛岡','水沢','園田','姫路','笠松'): run(M2[M2['競馬場'].str.strip()==v],'V1',f'V1 {v}（数字だけ）')
