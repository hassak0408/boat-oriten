import pandas as pd, numpy as np, glob, re, subprocess, sys
S='/home/claude/chiho-keiba'; rng=np.random.default_rng(8)
D=pd.read_pickle('/tmp/kz6_D.pkl'); T=pd.read_pickle('/tmp/kz6_T.pkl')
lab={}
for a,b in (('A','B'),('B','A')):
    s=T[(T['期']==a)&(T['騎乗']>=300)&(T['z'].abs()>=1.64)]
    for v,j,z in zip(s['場'],s['騎手名'],s['z']): lab[(b,v,j)]=1 if z>0 else -1
D['札']=[lab.get(k,0) for k in zip(D['期'],D['場'],D['騎手名'])]
# 2021〜25年だけで選んだ札（2026年用）
E=D[D['年']<=2025]; X=E.copy(); X['cell']=X['場']+X['人c'].astype(str)+'_'+X['帯'].astype(str)
g=X.groupby('cell')['w3'].agg(['sum','size']); s=X.groupby(['cell','騎手名'])['w3'].agg(['sum','size']); k=pd.MultiIndex.from_arrays([X['cell'],X['騎手名']])
X['d']=X['w3']-(g['sum'].reindex(X['cell']).values-s['sum'].reindex(k).values)/np.maximum(g['size'].reindex(X['cell']).values-s['size'].reindex(k).values,1)
t=X.groupby(['場','騎手名'])['d'].agg(['mean','std','size']); t['z']=t['mean']/(t['std']/np.sqrt(t['size'])); t=t[t['size']>=300]; l26={k:(1 if z>=1.64 else -1 if z<=-1.64 else 0) for k,z in t['z'].items()}
D['札26']=[l26.get(k,0) for k in zip(D['場'],D['騎手名'])]
pd.to_pickle({(v,d,int(r),int(b)):x for v,d,r,b,x in zip(D['場'],D['日'],pd.to_numeric(D['レース番号']),D['番'],D['札26']) if d[:4]=='2026'},'/tmp/kz8_l26.pkl')
N=pd.concat([pd.read_csv(f'{S}/data/exp/nk_rt1_pred_{y}.csv.gz',usecols=['競馬場','競走年月日','レース番号','馬番','n','pl_1_n_def','pl_3_n_def']) for y in range(2021,2027)])
N=N.dropna(subset=['馬番']); N['日']=N['競走年月日'].astype(str); N['R']=pd.to_numeric(N['レース番号']).astype(int); N['番']=N['馬番'].astype(int); N['場']=N['競馬場'].str.strip()
D['R']=pd.to_numeric(D['レース番号']).astype(int); D['番i']=D['番'].astype(int)
M=N.merge(D[['場','日','R','番i','w1','w3','複','人','札','期','騎手名']],left_on=['場','日','R','番'],right_on=['場','日','R','番i'],how='inner'); key=M['場']+M['日']+M['R'].astype(str)
s3=M.groupby(key)['pl_3_n_def'].transform('sum'); t3=M.groupby(key)['w3'].transform('sum'); M['p3']=M['pl_3_n_def']*t3/s3; s1=M.groupby(key)['pl_1_n_def'].transform('sum'); M['p1']=M['pl_1_n_def']/s1
print('5場',M['場'].value_counts().to_dict(),'レース',key.nunique())
for per in 'AB':
    for nm,x in (('甘く見られている',1),('ふつう',0),('買われすぎ',-1)):
        q=M[(M['期']==per)&(M['札']==x)]; d=q.assign(a=q['w3']-q['p3'],b=q['w1']-q['p1'],m=1).groupby('日')[['a','b','m']].sum().values; w=rng.multinomial(len(d),np.ones(len(d))/len(d),size=2000); m=w@d[:,2]; ca=np.percentile(w@d[:,0]/m,[2.5,97.5])*100; cb=np.percentile(w@d[:,1]/m,[2.5,97.5])*100
        print(f'{per} {nm:<8} {len(q):>6}頭 3着内 実際{q["w3"].mean()*100:.1f}%・AI{q["p3"].mean()*100:.1f}% 差{(q["w3"]-q["p3"]).mean()*100:+.2f}({ca[0]:+.2f}〜{ca[1]:+.2f}) ｜ 1着 実際{q["w1"].mean()*100:.1f}%・AI{q["p1"].mean()*100:.1f}% 差{(q["w1"]-q["p1"]).mean()*100:+.2f}({cb[0]:+.2f}〜{cb[1]:+.2f})')
