import pandas as pd, numpy as np, sys, glob, json, io, contextlib
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work')
with contextlib.redirect_stdout(io.StringIO()):
    from kz1 import cmp,F4,num
H=pd.read_pickle('/tmp/kz_h3.pkl'); P=pd.read_pickle('/tmp/kz_p.pkl'); P['日']=P['競走年月日'].str.replace(r'\D','',regex=True); P['rid']=P['日']+'_'+P['レース番号'].str.zfill(2); P=P.set_index('rid')
rng=np.random.default_rng(5)
print('(h) 年ごとの最初と最後の日',H.groupby('年')['日'].agg(['min','max']).tail(5).to_dict('index'))
def share(D,js): return (D[D['w1']==1]['騎手名'].isin(js)).mean()*100
for nm,q in (('2026年',H[H['年']==2026]),('2026年10月〜（加藤の移籍後）',H[H['日']>='20261001']),('2024〜26',H[H['期']=='B'])):
    print('(a)',nm,'レース',q['rid'].nunique(),'4人の勝ち割合 %.1f'%share(q,F4),{j:round(share(q,[j]),1) for j in F4+['柴田勇','松戸政','加藤翔']}, '騎乗の割合 %.1f'%(q['騎手名'].isin(F4).mean()*100))
    z=q[q['騎手名'].isin(F4)].groupby('rid').size(); print('    4人のうち何人いるか',(z.reindex(q['rid'].unique()).fillna(0).value_counts(normalize=True).sort_index()*100).round(0).to_dict())
print('(b) 人気薄での4人')
for j in F4+['柴田勇','松戸政']:
    for per in 'AB':
        D=H[(H['期']==per)&(H['人']>=4)]; cmp(D,lambda d:d['騎手名']==j,f'{j} {per} 4番人気〜')
for per in 'AB': cmp(H[(H['期']==per)&(H['人']>=2)],lambda d:d['騎手名']=='吉原寛',f'吉原 {per} 2番人気〜')
for per in 'AB': cmp(H[(H['期']==per)&(H['人'].between(2,3))],lambda d:d['騎手名']=='中島龍',f'中島 {per} 2〜3番人気')
print('(c) 組：同じレースに2人以上いる時、その2人の馬どうし。くらべる相手＝同じ人気の組み合わせの帯のほかの組')
W={};U={}
for r,row in P.iterrows():
    a,b,y=num(pd.Series([row['馬複組番1'],row['馬複組番2'],row['馬複払戻金（円）']])).values
    if a==a and b==b: U[(r,min(a,b),max(a,b))]=y
    for i in (1,2,3):
        a,b,y=num(pd.Series([row[f'ワイド組番{i}馬番1'],row[f'ワイド組番{i}馬番2'],row[f'ワイド払戻金{i}（円）']])).values
        if a==a and b==b: W[(r,min(a,b),max(a,b))]=y
hw=set(k[0] for k in W); hu=set(k[0] for k in U)
def bd(p): return 1 if p==1 else 2 if p<=3 else 3 if p<=6 else 4
def pairs(D,key):
    rows=[]
    for r,g in D.groupby('rid'):
        if r not in hw or r not in hu: continue
        v=list(zip(g['番'],g['人'],g[key],g['日'],g['着']))
        for i in range(len(v)):
            for k in range(i+1,len(v)):
                a,b=v[i],v[k]; q=(r,min(a[0],b[0]),max(a[0],b[0])); p=sorted((bd(a[1]),bd(b[1])))
                rows.append((a[3],f'{p[0]}{p[1]}',a[2] and b[2],W.get(q,0),U.get(q,0),q in W,q in U,min(a[1],b[1])))
    return pd.DataFrame(rows,columns=['日','帯','両','ワ','馬','ワ中','馬中','上人'])
def pcmp(Q,label):
    days=Q['日'].astype('category').cat.codes.values.astype(np.int64); cells=Q['帯'].astype('category').cat.codes.values.astype(np.int64); nd=days.max()+1; nc=cells.max()+1; v=Q[['ワ','馬','ワ中','馬中']].values.astype(float); g=Q['両'].values.astype(bool)
    def agg(s): 
        ix=days[s]*nc+cells[s]; return np.bincount(ix,minlength=nd*nc).reshape(nd,nc).astype(float),np.stack([np.bincount(ix,weights=v[s,k],minlength=nd*nc).reshape(nd,nc) for k in range(4)],-1)
    c1,s1=agg(g); c0,s0=agg(~g)
    def calc(w):
        a=w@c1;b=w@c0;A=np.tensordot(w,s1,1);Z=np.tensordot(w,s0,1);o=(a>0)&(b>0);N=a[o].sum();return N,A[o].sum(0)/N,(a[o,None]*(Z[o]/b[o,None])).sum(0)/N
    N,a,e=calc(np.ones(nd)); bs=np.array([(lambda t:np.r_[t[1]-t[2],t[1]])(calc(w)) for w in rng.multinomial(nd,np.ones(nd)/nd,size=1000).astype(float)]); lo,hi=np.percentile(bs,[2.5,97.5],axis=0)
    print(f'{label:<26} {int(N):>5}点 ワイド 的中{a[2]*100:.1f}(他{e[2]*100:.1f}) 戻り{a[0]:.1f}(他{e[0]:.1f}) 差[{lo[0]:+.1f}〜{hi[0]:+.1f}] ｜ 馬連 的中{a[3]*100:.1f}(他{e[3]*100:.1f}) 戻り{a[1]:.1f}(他{e[1]:.1f}) 差[{lo[1]:+.1f}〜{hi[1]:+.1f}]')
QA=pairs(H[H['期']=='A'],'ア'); pcmp(QA,'A 前年上位4人どうし'); pcmp(QA[QA['上人']>=2],'A 同 1番人気を含まない')
QB=pairs(H[H['期']=='B'],'ア'); pcmp(QB,'B 前年上位4人どうし'); pcmp(QB[QB['上人']>=2],'B 同 1番人気を含まない')
QC=pairs(H[H['期']=='B'],'イ'); pcmp(QC,'B 意見の4人どうし'); pcmp(QC[QC['上人']>=2],'B 同 1番人気を含まない')
QD=pairs(H[H['年']==2026],'イ'); pcmp(QD,'2026 意見の4人どうし')
print('(d) 青柳：その日のそれまでのレースで前が残っていたか（1〜3着馬の最初のコーナーの位置）と、自分の位置')
R0=H[H['c1'].notna()].copy(); R0['rel']=(R0['c1']-1)/(R0['n']-1); R0=R0.sort_values(['馬名','日'])
R0['普段']=R0.groupby('馬名')['rel'].transform(lambda s:s.shift().rolling(5,min_periods=1).mean()); R0['r']=R0['レース番号'].astype(int)
t3=R0[R0['着']<=3].groupby(['日','r'])['rel'].mean().reset_index().sort_values(['日','r']); t3['b']=t3.groupby('日')['rel'].transform(lambda s:s.shift().expanding().mean()); t3['k']=t3.groupby('日').cumcount(); t3=t3[t3['k']>=3]
R0=R0.merge(t3[['日','r','b']],on=['日','r'],how='inner'); R0=R0[R0['普段'].notna()&(R0['年']>=2021)]
import numpy.linalg as la
def slope(D):
    X=np.column_stack([np.ones(len(D)),D['普段'],D['人c'],D['b']]); b,res,_,_=la.lstsq(X,D['rel'],rcond=None); e=D['rel']-X@b; V=la.inv(X.T@X)*(e@e/(len(D)-4)); return len(D),b[3],np.sqrt(V[3,3])
for j in F4+['柴田勇','魚住謙','松戸政']: n,b,s=slope(R0[R0['騎手名']==j]); print('  ',j,n,'前残りの日ほど前へ行く度合い %.2f ± %.2f'%(b,1.96*s))
n,b,s=slope(R0); print('   全騎手',n,'%.2f ± %.2f'%(b,1.96*s))
print('(f) 高知での金沢の騎手'); A=pd.read_pickle('/tmp/all_h.pkl')
K=A[(A['場']=='高知')&A['騎手名'].isin(['中島龍','吉原寛','青柳正','栗原大','柴田勇','加藤翔'])]
print(K.groupby('騎手名').agg(騎乗=('着','size'),勝=('着',lambda s:(s==1).sum()),勝率=('着',lambda s:(s==1).mean()*100),三着内=('着',lambda s:(s<=3).mean()*100),人気=('人','mean')).round(1).to_string())
for d in ('20261226','20261229'):
    x=pd.read_csv(f'/home/claude/chiho-keiba/data/daily/{d}/race_horselist_other.csv.gz',dtype=str,keep_default_na=False); x=x[x['競馬場'].str.contains('高知')]; print('  ',d,x[x['騎手所属'].str.contains('金沢')|x['騎手名'].isin(['中島龍','吉原寛','青柳正','栗原大','加藤翔'])].groupby(['騎手名','騎手所属']).size().to_dict())
j=json.load(open('/home/claude/chiho-keiba/data/picks_extra/20261227_金沢.json'))
for r in j['レース']:
    if str(r.get('R',r.get('レース番号')))=='7': print('(i)',json.dumps(r,ensure_ascii=False)[:1800])
