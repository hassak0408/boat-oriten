import pandas as pd, numpy as np, glob
S='/home/claude/chiho-keiba'; num=lambda s:pd.to_numeric(s,errors='coerce'); rng=np.random.default_rng(4)
D=pd.read_pickle('/tmp/kz6_D.pkl'); T=pd.read_pickle('/tmp/kz6_T.pkl')
P=pd.concat([pd.read_csv(f,dtype=str,keep_default_na=False) for y in range(2021,2027) for f in glob.glob(f'{S}/data_all/race/{y}*/*payback*.csv.gz')],ignore_index=True); P['場']=P['競馬場'].str.strip(); P=P.drop_duplicates(['場','競走年月日','レース番号'])
P['rid']=P['場']+P['競走年月日'].str.replace(r'\D','',regex=True)+P['レース番号'].str.zfill(2)
W={};U={}
for i in (1,2,3):
    for r,a,b,y in zip(P['rid'],num(P[f'ワイド組番{i}馬番1']),num(P[f'ワイド組番{i}馬番2']),num(P[f'ワイド払戻金{i}（円）'])):
        if a==a and b==b and y==y: W[(r,min(a,b),max(a,b))]=y
for r,a,b,y in zip(P['rid'],num(P['馬複組番1']),num(P['馬複組番2']),num(P['馬複払戻金（円）'])):
    if a==a and b==b and y==y: U[(r,min(a,b),max(a,b))]=y
hw=set(k[0] for k in W)&set(k[0] for k in U)
lab={}
for a,b in (('A','B'),('B','A')):
    s=T[(T['期']==a)&(T['騎乗']>=300)&(T['z'].abs()>=1.64)]
    for v,j,z in zip(s['場'],s['騎手名'],s['z']): lab[(b,v,j)]=1 if z>0 else -1
D['札']=[lab.get(k,0) for k in zip(D['期'],D['場'],D['騎手名'])]; D=D[D['rid'].isin(hw)].sort_values(['rid','番'])
bnd=np.array([0,1,2,3,4,4,5,5,6,6,6,6,6,6,6,6,6,6,6]); out=[]
for r,g in D.groupby('rid',sort=False):
    n=len(g); i,k=np.triu_indices(n,1); no=g['番'].values; pp=g['人'].values.astype(int); lb=g['札'].values; b=bnd[np.minimum(pp,18)]
    w=np.array([W.get((r,x,y),0) for x,y in zip(no[i],no[k])],dtype=np.float32); u=np.array([U.get((r,x,y),0) for x,y in zip(no[i],no[k])],dtype=np.float32)
    out.append(pd.DataFrame({'場':g['場'].iat[0],'期':g['期'].iat[0],'日':g['日'].iat[0],'b1':np.minimum(b[i],b[k]),'b2':np.maximum(b[i],b[k]),'小':np.minimum(lb[i],lb[k]),'大':np.maximum(lb[i],lb[k]),'深':np.maximum(pp[i],pp[k]),'ワ':w,'馬':u}))
Q=pd.concat(out,ignore_index=True); Q['ワ中']=(Q['ワ']>0)*1.0; Q['馬中']=(Q['馬']>0)*1.0
Q['型']=np.where(Q['小']==-1,'買われすぎを含む',np.where(Q['小']==1,'甘い×甘い',np.where(Q['大']==1,'甘い×ふつう','ふつう×ふつう')))
Q['cell']=Q['場']+Q['期']+Q['b1'].astype(str)+Q['b2'].astype(str)
for c in ('ワ','馬','ワ中','馬中'): Q[c+'e']=Q.groupby('cell')[c].transform('mean')
def show(q,t):
    print('==',t)
    for per in 'AB':
        for ty in ('甘い×甘い','甘い×ふつう','ふつう×ふつう','買われすぎを含む'):
            z=q[(q['期']==per)&(q['型']==ty)]; d=z.assign(x=z['ワ']-z['ワe'],y=z['馬']-z['馬e'],m=1).groupby('日')[['x','y','ワ','馬','m']].sum().values; w=rng.multinomial(len(d),np.ones(len(d))/len(d),size=1500); m=w@d[:,4]
            ci=lambda k:np.percentile((w@d[:,k])/m,[2.5,97.5]); a=ci(0); b=ci(1)
            print(f'{per} {ty:<9} {len(z):>8}点 ワイド 的中{z["ワ中"].mean()*100:.1f}%(同じ人気{z["ワ中e"].mean()*100:.1f}) 戻り{z["ワ"].mean():.1f}% 差{(z["ワ"]-z["ワe"]).mean():+.1f}[{a[0]:+.1f}〜{a[1]:+.1f}] ｜ 馬連 的中{z["馬中"].mean()*100:.1f} 戻り{z["馬"].mean():.1f}% 差{(z["馬"]-z["馬e"]).mean():+.1f}[{b[0]:+.1f}〜{b[1]:+.1f}]')
show(Q,'全部の組'); show(Q[Q['深']<=6],'2頭とも6番人気まで'); show(Q[(Q['深']<=9)&(Q['深']>=4)],'下の馬が4〜9番人気')
