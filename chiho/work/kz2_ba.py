# KZ2 の続き2：場ごとの出方・外の場のAI・4番人気以下の一覧（検証計画 KZ2 の続き2。数える前に書いた）
import pandas as pd, numpy as np, glob, json, re
S='/home/claude/chiho-keiba'; rng=np.random.default_rng(12); num=lambda s:pd.to_numeric(s,errors='coerce')
D=pd.read_pickle('/tmp/kz6_D.pkl'); T=pd.read_pickle('/tmp/kz6_T.pkl'); lab={}
for a,b in (('A','B'),('B','A')):
    s=T[(T['期']==a)&(T['騎乗']>=300)&(T['z'].abs()>=1.64)]
    for v,j,z in zip(s['場'],s['騎手名'],s['z']): lab[(b,v,j)]=1 if z>0 else -1
D['札']=[lab.get(k,0) for k in zip(D['期'],D['場'],D['騎手名'])]; D['R']=num(D['レース番号']).astype(int); D['番i']=D['番'].astype(int)
NK=['大井','川崎','船橋','浦和']
print('(1) 場ごと（A・B 合わせて。複勝の戻り：甘い／ふつう／買われすぎ、3着内の上乗せ）'); rows=[]
for v,q in D.groupby('場'):
    a=q[q['札']==1]; c=q[q['札']==-1]; n=q[q['札']==0]
    if len(a)<300 or len(c)<300: print(' ',v,'札の付く騎乗が少ない',len(a),len(c)); continue
    d=q.assign(x=np.where(q['札']==1,q['複_d'],0),xn=(q['札']==1)*1,y=np.where(q['札']==-1,q['複_d'],0),yn=(q['札']==-1)*1).groupby('日')[['x','xn','y','yn']].sum().values
    w=rng.multinomial(len(d),np.ones(len(d))/len(d),size=2000)@d; bs=w[:,0]/w[:,1]-w[:,2]/w[:,3]; lo,hi=np.percentile(bs,[2.5,97.5])
    r=dict(場=v,甘い騎乗=len(a),甘=a['複'].mean(),ふつう=n['複'].mean(),過=c['複'].mean(),差=a['複_d'].mean()-c['複_d'].mean(),下=lo,上=hi,甘3=a['w3_d'].mean()*100,過3=c['w3_d'].mean()*100)
    for p in 'AB': r['差'+p]=a[a['期']==p]['複_d'].mean()-c[c['期']==p]['複_d'].mean()
    r['判']='起きている' if lo>0 else '言えない'; rows.append(r)
print(pd.DataFrame(rows).sort_values('差',ascending=False).round(1).to_string(index=False))
print('(2) 外の場のAI（人気＋f）の1着 実際÷見込み')
G=pd.concat([pd.read_csv(f'{S}/data/exp/nk_z2o_{g}_pred_{y}.csv.gz') for g in ('g1','g2','g3') for y in range(2021,2027)]); G['場']=G['競馬場'].str.strip(); G['日']=G['競走年月日'].astype(str); G['R']=num(G['レース番号']).astype(int); G=G.dropna(subset=['馬番']); G['番i']=G['馬番'].astype(int)
k=G['場']+G['日']+G['R'].astype(str); G['e']=G['pm']*np.exp(G['f']); G['pa']=G['e']/G.groupby(k)['e'].transform('sum'); G['p0']=G['pm']/G.groupby(k)['pm'].transform('sum')
G=G.merge(D[['場','日','R','番i','w1','w3','札','期','騎手名']],on=['場','日','R','番i'],how='inner'); print('   頭数',len(G),G['場'].value_counts().to_dict(),G['日'].min(),G['日'].max())
def rat(q,c):
    d=q.groupby('日')[['w1',c]].sum().values; w=rng.multinomial(len(d),np.ones(len(d))/len(d),size=2000)@d; b=w[:,0]/w[:,1]; return '%.3f(%.3f〜%.3f)'%(q['w1'].sum()/q[c].sum(),*np.percentile(b,[2.5,97.5]))
for vs,nm in ((['名古屋','佐賀','高知','門別'],'4場まとめて'),(['名古屋'],'名古屋'),(['佐賀'],'佐賀'),(['高知'],'高知'),(['門別'],'門別')):
    for t,tn in ((1,'甘い'),(0,'ふつう'),(-1,'買われすぎ')):
        print('  ',nm,tn,' ｜ '.join(f'{p} 人気だけ {rat(G[G["場"].isin(vs)&(G["札"]==t)&(G["期"]==p)],"p0")} AI込み {rat(G[G["場"].isin(vs)&(G["札"]==t)&(G["期"]==p)],"pa")}' for p in 'AB'))
print('(2b) 毎朝の一覧（外の場）3着内の見込みと実際'); r=[]
for f in sorted(glob.glob(f'{S}/data/picks_extra/*.json')):
    d=re.search(r'(\d{8})_',f).group(1); j=json.load(open(f))
    for x in j['レース']:
        for h in x['馬']: r.append((x['場'],d,int(x['R']),int(h['馬番']),h['三着内'],h['p1']*100))
Z=pd.DataFrame(r,columns=['場','日','R','番i','p3','p1']).drop_duplicates(['場','日','R','番i']).merge(D[['場','日','R','番i','w1','w3','騎手名']],on=['場','日','R','番i'])
cur={(v,j):(1 if z>0 else -1) for v,j,z,n in zip(T['場'],T['騎手名'],T['z'],T['騎乗']) if n>=300 and abs(z)>=1.64 and (T['期'] is not None)}
s=T[(T['期']=='A')&(T['騎乗']>=300)&(T['z'].abs()>=1.64)]; cA={(v,j):(1 if z>0 else -1) for v,j,z in zip(s['場'],s['騎手名'],s['z'])}
Z['札']=[cA.get(k,0) for k in zip(Z['場'],Z['騎手名'])]; print('   ',Z['日'].min(),'〜',Z['日'].max(),Z['日'].nunique(),'日',Z.groupby(['場','日','R']).ngroups,'レース')
for t,tn in ((1,'甘い（2021〜23年で選んだ）'),(0,'ふつう'),(-1,'買われすぎ')):
    q=Z[(Z['札']==t)&~Z['場'].isin(NK)]; print(f'    {tn} {len(q)}頭 3着内 見込み{q["p3"].mean():.1f}% 実際{q["w3"].mean()*100:.1f}% ｜ 1着 見込み{q["p1"].mean():.1f}% 実際{q["w1"].mean()*100:.1f}%')
print('(3) 2期間の騎手の、4番人気以下')
L=pd.read_csv(f'{S}/data/ref/kishu_kz2.csv'); U=D[D['人']>=4]; g=U.groupby(['場','騎手名','期']).agg(騎乗=('w3','size'),三=('w3','mean'),他=('w3_e','mean'),複=('複','mean'),複他=('複_e','mean')).reset_index()
M=L[(L['期間']=='2期間')&~L['場'].isin(NK)][['場','騎手名','札']].merge(g[g['期']=='B'].drop(columns='期'),on=['場','騎手名']).merge(g[g['期']=='A'][['場','騎手名','三','他']],on=['場','騎手名'],how='left',suffixes=('','A'))
for c in ('三','他','三A','他A'): M[c]*=100
M['差']=M['三']-M['他']; M['差A']=M['三A']-M['他A']; print(M.sort_values(['場','札','差'],ascending=[True,False,False]).round(1).to_string(index=False))
