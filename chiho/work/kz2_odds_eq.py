# 同じ「人気の順」でなく、同じ「単勝オッズ」どうしでくらべ直す（5場・2026年3〜11月。札は2021〜25年で選んだもの）
import pandas as pd, numpy as np, glob
S='/home/claude/chiho-keiba'; rng=np.random.default_rng(31); num=lambda s:pd.to_numeric(s,errors='coerce')
O=[]
for f in sorted(glob.glob(f'{S}/data/odds/2026*/*_odds.csv.gz')):
    o=pd.read_csv(f,dtype=str); O.append(o[o['賭式'].isin(['単勝','複勝'])])
O=pd.concat(O,ignore_index=True); print(O['賭式'].value_counts().to_dict(), O['競馬場'].value_counts().to_dict(), O['競走年月日'].min(),O['競走年月日'].max(), O.columns.tolist())
O['オ']=num(O['オッズ']); O['番i']=num(O['番号1']); O['R']=num(O['レース番号']); O['日']=O['競走年月日'].str.replace(r'\D','',regex=True); O['場']=O['競馬場'].str.strip()
W=O[O['賭式']=='単勝'].dropna(subset=['オ','番i','R']).drop_duplicates(['場','日','R','番i'],keep='last')[['場','日','R','番i','オ']]
D=pd.read_pickle('/tmp/kz6_D.pkl'); D=D[D['年']==2026].copy(); D['R']=num(D['レース番号']); D['番i']=D['番']; L=pd.read_pickle('/tmp/kz8_l26.pkl'); D['札']=[L.get((v,d,int(r),int(b)),0) for v,d,r,b in zip(D['場'],D['日'],D['R'],D['番'])]
M=D.merge(W,on=['場','日','R','番i']); M=M[M['オ']>0]; print('頭',len(M),'レース',M['rid'].nunique())
M['帯o']=pd.cut(np.log(M['オ']),np.log([1,1.4,1.8,2.3,3,4,5.5,7.5,10,14,20,30,50,100,10000])).astype(str); M['cl']=M['帯o']+'_'+M['帯'].astype(str)
for c in ('w1','w3','複'):
    g=M.groupby('cl')[c].agg(['sum','size']); s=M.groupby(['cl','札'])[c].agg(['sum','size']); k=pd.MultiIndex.from_arrays([M['cl'],M['札']]); M[c+'o_e']=(g['sum'].reindex(M['cl']).values-s['sum'].reindex(k).values)/np.maximum(g['size'].reindex(M['cl']).values-s['size'].reindex(k).values,1); M[c+'o_d']=M[c]-M[c+'o_e']
def ci(x,c):
    d=x.groupby('日')[c].sum().values; n=x.groupby('日').size().values; w=rng.multinomial(len(d),np.ones(len(d))/len(d),size=2000); return np.percentile((w@d)/(w@n),[2.5,97.5])
for t,n in ((1,'人気より来る'),(0,'ふつう'),(-1,'人気ほど来ない')):
    for nm,a,b in (('全部',0,1e9),('単勝10倍未満',0,10),('単勝10倍以上',10,1e9)):
        x=M[(M['札']==t)&M['オ'].between(a,b,inclusive='left')]; r=[]
        for c,m in (('w1o_d',100),('w3o_d',100),('複o_d',1)): l,h=ci(x,c); r.append(f'{x[c].mean()*m:+.1f}({l*m:+.1f}〜{h*m:+.1f})')
        rk=[f'{x["w3_d"].mean()*100:+.1f}',f'{x["複_d"].mean():+.1f}']; print(f'  {n} {nm} {len(x)}頭 同じオッズとの差：1着{r[0]} 3着内{r[1]} 複勝の戻り{r[2]} ｜ （同じ人気の順との差 3着内{rk[0]} 複勝{rk[1]}）')
for j in ('渡邊竜','望月洵'):
    x=M[(M['騎手名']==j)&(M['場']=='笠松')]; g=M[M['騎手名']!=j].groupby('cl')[['w1','w3','複']].mean(); z=x[['cl']].join(g,on='cl'); print(f'  笠松 {j} {len(x)}頭 1着{x["w1"].mean()*100:.1f}(同じオッズ{z["w1"].mean()*100:.1f}) 3着内{x["w3"].mean()*100:.1f}({z["w3"].mean()*100:.1f}) 複勝{x["複"].mean():.0f}({z["複"].mean():.0f})')
print('--- 2人の95%幅（同じオッズのほかの騎手との差） ---')
for j in ('渡邊竜','望月洵'):
    x=M[(M['騎手名']==j)&(M['場']=='笠松')].copy(); g=M[M['騎手名']!=j].groupby('cl')[['w1','w3','複']].mean(); z=x[['cl']].join(g,on='cl')
    for c,m in (('w3',100),('複',1)):
        x['e']=x[c]-z[c].values; l,h=ci(x,'e'); print(f'  {j} {c} {x["e"].mean()*m:+.1f}（{l*m:+.1f}〜{h*m:+.1f}）')
