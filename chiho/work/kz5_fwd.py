# KZ5 (イ) を、毎朝の一覧（本番の見込み）に当てる：騎手×地域の、その日より前の365日のずれ。9/29 までは nk_rt1_pred＋帯の直し、9/30 からは本番の一覧のずれを使う
import pandas as pd, numpy as np
rng=np.random.default_rng(66); M=pd.read_pickle('/tmp/kz4_M.pkl'); q=np.load('/tmp/kz5_q.npz'); M['p']=q['p3']; Z=pd.read_pickle('/tmp/fwd_Z.pkl'); A=pd.read_pickle('/tmp/all_h.pkl')
A['R']=pd.to_numeric(A['レース番号']).astype(int); A['番i']=pd.to_numeric(A['馬番'],errors='coerce'); A=A.dropna(subset=['番i']); A['番i']=A['番i'].astype(int); A['騎所']=A['騎手所属'].str.strip()
Z=Z.merge(A[['場','日','R','番i','騎所']],on=['場','日','R','番i']); rg={'盛岡':'岩手','水沢':'岩手','園田':'兵庫','姫路':'兵庫','笠松':'笠松'}; Z['地']=Z['場'].map(rg); Z['rid']=Z['場']+Z['日']+Z['R'].astype(str).str.zfill(2)
g=Z.groupby('rid'); ok=(g['w3'].transform('sum')>=3)&(g['w3'].transform('size')>=5); Z=Z[ok].copy(); g=Z.groupby('rid'); Z['p']=(Z['p3'].clip(lower=.5)/100); Z['p']=(Z['p']*3/g['p'].transform('sum')).clip(1e-4,.97); Z['n']=g['w3'].transform('size')
day=lambda s:(pd.to_datetime(s)-pd.Timestamp('2021-01-01')).dt.days
H=pd.concat([M[M['日']<'20260930'].assign(t=lambda x:day(x['日']))[['騎手名','騎所','地','t','w3','p']],Z.assign(t=day(Z['日']))[['騎手名','騎所','地','t','w3','p']]]); H['key']=H['騎手名']+'|'+H['騎所']+'|'+H['地']; d=H.groupby(['key','t'])[['w3','p']].sum().reset_index()
D={k:(x['t'].values,np.r_[0,x['w3'].cumsum().values],np.r_[0,x['p'].cumsum().values]) for k,x in d.groupby('key')}; Z['key']=Z['騎手名']+'|'+Z['騎所']+'|'+Z['地']; Z['t']=day(Z['日'])
def th(k,t,win=365,a=50):
    x=D[k]; hi=np.searchsorted(x[0],t,'left'); lo=np.searchsorted(x[0],t-win,'left'); return np.log((x[1][hi]-x[1][lo]+a)/(x[2][hi]-x[2][lo]+a))
Z['θ']=[th(k,t) for k,t in zip(Z['key'],Z['t'])]; rk=Z['rid'].factorize()[0]; nr=rk.max()+1; z=np.log(Z['p']/(1-Z['p']))+Z['θ']; r=(1/(1+np.exp(-z))).values
for _ in range(8): r=np.minimum(r*(3/np.bincount(rk,r,nr))[rk],.97)
Z['r']=np.clip(r,1e-4,.97); w=Z['w3'].values; ll=lambda p:np.bincount(rk,-(w*np.log(p)+(1-w)*np.log(1-p)),nr)/np.bincount(rk,None,nr); dl=ll(Z['r'].values)-ll(Z['p'].values); dy=Z.drop_duplicates('rid').set_index('rid')['日'].reindex(pd.unique(Z['rid'])).values
u,ix=np.unique(dy,return_inverse=True); a=np.bincount(ix,dl); n=np.bincount(ix); ww=rng.multinomial(len(u),np.ones(len(u))/len(u),size=4000); b=(ww@a)/(ww@n); print(f'毎朝の一覧 {len(u)}日・{nr}レース・{len(Z)}頭 3着内の当て分け {ll(Z["p"].values).mean():.5f} → 差 {dl.mean():+.5f}（{np.percentile(b,2.5):+.5f}〜{np.percentile(b,97.5):+.5f}）動き 平均{np.abs(Z["r"]-Z["p"]).mean()*100:.2f}・最大{np.abs(Z["r"]-Z["p"]).max()*100:.1f}ポイント')
def cand(p):
    x=Z.assign(q=p).sort_values(['rid','q','p1'],ascending=[True,False,False]); x['k']=x.groupby('rid').cumcount(); f=lambda k,m:(x[(x['k']<k)&m].groupby('rid').size().reindex(pd.unique(Z['rid'])).fillna(0)>=2).mean()*100; return [round(v,2) for v in (f(2,x['着']<=3),f(2,x['着']<=2),f(3,x['着']<=3),f(3,x['着']<=2),f(4,x['着']<=2))]
print('候補（順1・2ワイド／馬連／順1〜3に3着内2頭以上／順1〜3に1・2着／順1〜4に1・2着） 今',cand(Z['p'].values),'直した後',cand(Z['r'].values))
for j in ('望月洵','渡邊竜','筒井勇','塚本征','馬渕繁','深澤杏','藤原幹','森島貴'): x=Z[(Z['騎手名']==j)&(Z['場']=='笠松')]; print(f'  笠松 {j} {len(x)}頭 今{x["p"].mean()*100:.1f} 直した後{x["r"].mean()*100:.1f} 実際{x["w3"].mean()*100:.1f}（θ {x["θ"].mean():+.2f}）')
for lo,hi in ((-9,-.1),(-.1,-.05),(-.05,.05),(.05,.1),(.1,9)): x=Z[(Z['θ']>=lo)&(Z['θ']<hi)]; print(f'  θ {lo}〜{hi}：{len(x)}頭 今{x["p"].mean()*100:.1f} 直した後{x["r"].mean()*100:.1f} 実際{x["w3"].mean()*100:.1f}')
