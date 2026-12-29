import pandas as pd, numpy as np, re, sys
rng=np.random.default_rng(7)
H=pd.read_pickle('/tmp/kz_h.pkl'); P=pd.read_pickle('/tmp/kz_p.pkl'); R=pd.read_pickle('/tmp/kz_r.pkl')
for d in (P,R): d['日']=d['競走年月日'].str.replace(r'\D','',regex=True)
H['番']=pd.to_numeric(H['馬番'],errors='coerce'); H['rid']=H['日']+'_'+H['レース番号'].str.zfill(2)
P['rid']=P['日']+'_'+P['レース番号'].str.zfill(2); R['rid']=R['日']+'_'+R['レース番号'].str.zfill(2)
H=H[H['人'].notna()&H['番'].notna()].copy()
H['n']=H.groupby('rid')['番'].transform('size'); ok=H.groupby('rid')['着'].transform(lambda s:(s==1).any()&(s==2).any()); H=H[ok&(H['n']>=5)].copy()
P=P.set_index('rid')
num=lambda s:pd.to_numeric(s,errors='coerce')
tan=dict(zip(zip(P.index,num(P['単勝組番'])),num(P['単勝払戻金（円）'])))
fuk={}
for i in (1,2,3):
    for r,b,y in zip(P.index,num(P[f'複勝組番{i}']),num(P[f'複勝払戻金{i}（円）'])):
        if b==b and y==y: fuk[(r,b)]=y
key=list(zip(H['rid'],H['番']))
H['単']=[tan.get(k,0) if t==1 else 0 for k,t in zip(key,H['着'])]
H['複']=[fuk.get(k,0) for k in key]
hasf=set(r for r,_ in fuk); H['複有']=H['rid'].isin(hasf); hast=set(r for (r,b),y in tan.items() if b==b and y==y); H['単有']=H['rid'].isin(hast)
H['w1']=(H['着']==1).astype(float); H['w2']=(H['着']<=2).astype(float); H['w3']=(H['着']<=3).astype(float)
H['帯']=pd.cut(H['n'],[0,8,10,99],labels=['8','10','11']).astype(str); H['人c']=H['人'].clip(upper=12)
H['期']=np.where(H['年'].between(2021,2023),'A',np.where(H['年']>=2024,'B','-'))
top={}
for y in range(2017,2027):
    q=H[(H['年']==y-1)&(H['着']==1)]['騎手名'].value_counts(); top[y]=list(q.index[:4])
print('前の年の上位4人',{k:v for k,v in top.items() if k>=2021})
H['ア']=[j in top.get(y,[]) for j,y in zip(H['騎手名'],H['年'])]
F4=['中島龍','青柳正','栗原大','吉原寛']; H['イ']=H['騎手名'].isin(F4)
H.to_pickle('/tmp/kz_h2.pkl')
B=2000
def cmp(D,mask,label,show=True):
    """同じ人気・同じ頭数の帯のほかの騎手との差（上乗せ）と戻りの差。日ごとの組み直し"""
    D=D.copy(); D['g']=mask(D).values if callable(mask) else mask
    D['cell']=D['人c'].astype(int).astype(str)+'_'+D['帯']
    cells={c:i for i,c in enumerate(D['cell'].unique())}; ci=D['cell'].map(cells).values; days=D['日'].astype('category').cat.codes.values.astype(np.int64); nd=days.max()+1; nc=len(cells)
    vals=np.column_stack([D['w1'],D['w2'],D['w3'],D['単']/100,D['複']/100]); g=D['g'].values.astype(bool)
    def agg(sel):
        idx=days[sel]*nc+ci[sel]; cnt=np.bincount(idx,minlength=nd*nc).reshape(nd,nc).astype(float)
        s=np.stack([np.bincount(idx,weights=vals[sel,k],minlength=nd*nc).reshape(nd,nc) for k in range(vals.shape[1])],-1); return cnt,s
    c1,s1=agg(g); c0,s0=agg(~g)
    def calc(w):
        a=(w@c1); b=(w@c0); A=np.tensordot(w,s1,1); Bz=np.tensordot(w,s0,1)
        with np.errstate(all='ignore'): base=np.where(b[:,None]>0,Bz/np.maximum(b[:,None],1e-9),np.nan)
        okc=(a>0)&(b>0); N=a[okc].sum(); act=A[okc].sum(0)/N; exp=(a[okc,None]*base[okc]).sum(0)/N; return N,act,exp
    N,act,exp=calc(np.ones(nd)); W=rng.multinomial(nd,np.ones(nd)/nd,size=B).astype(float); bs=np.array([ (lambda t:t[1]-t[2])(calc(w)) for w in W]); lo,hi=np.nanpercentile(bs,[2.5,97.5],axis=0)
    if show:
        nm=['1着','2着まで','3着内','単勝','複勝']; print(f'{label:<22} {int(N):>5}騎乗 '+' ｜ '.join(f'{k} {a*100:.1f}(他{e*100:.1f}) {100*(a-e):+.1f}[{100*l:+.1f}〜{100*h:+.1f}]' for k,a,e,l,h in zip(nm,act,exp,lo,hi)))
    return N,act,exp,lo,hi
if __name__=='__main__':
    bands=[('全部',1,99),('1番人気',1,1),('2〜3',2,3),('4〜6',4,6),('7〜',7,99),('4〜（全部）',4,99)]
    for per,sel in (('A 2021-23',H['期']=='A'),('B 2024-26',H['期']=='B')):
        D=H[sel]; print('==',per,'レース',D['rid'].nunique())
        for nm,a,b in bands: cmp(D[D['人'].between(a,b)],lambda d:d['ア'],f'(ア)前年上位4人 {nm}')
    for per,sel in (('B 2024-26',H['期']=='B'),('2026だけ',H['年']==2026)):
        D=H[sel]; print('==(イ)意見の4人',per)
        for nm,a,b in bands: cmp(D[D['人'].between(a,b)],lambda d:d['イ'],f'(イ)意見の4人 {nm}')
    for j in F4+['柴田勇','魚住謙','加藤翔','松戸政','吉田晃','田知弘']:
        for per,sel in (('A',H['期']=='A'),('B',H['期']=='B'),('26',H['年']==2026)):
            D=H[sel]
            if (D['騎手名']==j).sum()<100: continue
            cmp(D,lambda d:d['騎手名']==j,f'{j} {per} 全部')
    print('== 魚住 7番人気以下 / 4〜')
    for per,sel in (('A',H['期']=='A'),('B',H['期']=='B'),('26',H['年']==2026)):
        D=H[sel]
        for nm,a,b in (('4〜6',4,6),('7〜',7,99)): cmp(D[D['人'].between(a,b)],lambda d:d['騎手名']=='魚住謙',f'魚住 {per} {nm}')
