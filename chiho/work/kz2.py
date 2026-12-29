import pandas as pd, numpy as np, glob
S='/home/claude/chiho-keiba'; num=lambda s:pd.to_numeric(s,errors='coerce'); rng=np.random.default_rng(3)
D=pd.read_pickle('/tmp/all_h.pkl'); D=D[D['人'].notna()].copy(); D['番']=num(D['馬番'])
P=pd.concat([pd.read_csv(f,dtype=str,keep_default_na=False) for y in range(2021,2027) for f in glob.glob(f'{S}/data_all/race/{y}*/*payback*.csv.gz')],ignore_index=True); P['場']=P['競馬場'].str.strip(); P=P.drop_duplicates(['場','競走年月日','レース番号'])
P['rid']=P['場']+P['競走年月日'].str.replace(r'\D','',regex=True)+P['レース番号'].str.zfill(2); L=[]
for i in (1,2,3): L.append(pd.DataFrame({'rid':P['rid'],'番':num(P[f'複勝組番{i}']),'複':num(P[f'複勝払戻金{i}（円）'])}))
L=pd.concat(L).dropna(); L=L[L['複']>0].drop_duplicates(['rid','番']); has=set(L['rid']); D=D.merge(L,on=['rid','番'],how='left'); D['複']=D['複'].fillna(0); D=D[D['rid'].isin(has)]
D['w1']=(D['着']==1)*1.0; D['w3']=(D['着']<=3)*1.0; D['期']=np.where(D['年']<=2023,'A','B'); D['人c']=D['人'].clip(upper=12).astype(int); D['帯']=np.digitize(D['n'],[9,11])
D['cell']=D['場']+D['期']+D['人c'].astype(str)+'_'+D['帯'].astype(str)
# ほかの騎手の平均（自分を除く）
for c in ('w1','w3','複'):
    g=D.groupby('cell')[c].agg(['sum','size']); s=D.groupby(['cell','騎手名'])[c].agg(['sum','size']); k=pd.MultiIndex.from_arrays([D['cell'],D['騎手名']])
    D[c+'_e']=(g['sum'].reindex(D['cell']).values-s['sum'].reindex(k).values)/np.maximum(g['size'].reindex(D['cell']).values-s['size'].reindex(k).values,1)
    D[c+'_d']=D[c]-D[c+'_e']
T=D.groupby(['場','騎手名','期']).agg(騎乗=('w3','size'),三差=('w3_d','mean'),三sd=('w3_d','std'),一差=('w1_d','mean'),複差=('複_d','mean'),複=('複','mean'),人=('人','mean')).reset_index(); T['z']=T['三差']/(T['三sd']/np.sqrt(T['騎乗']))
T.to_pickle('/tmp/kz6_T.pkl'); D.to_pickle('/tmp/kz6_D.pkl')
print('300騎乗以上の騎手',{p:int(((T['期']==p)&(T['騎乗']>=300)).sum()) for p in 'AB'})
w=T[T['騎乗']>=300].pivot_table(index=['場','騎手名'],columns='期',values=['三差','複差']).dropna(); print('両方の期間で300騎乗以上',len(w),'3着内の上乗せの相関 %.2f'%w['三差'].corr()['A']['B'],'複勝の戻りの差の相関 %.2f'%w['複差'].corr()['A']['B'])
def boot(q,cs):
    d=q.groupby('日')[cs].sum(); n=q.groupby('日').size().reindex(d.index).values; w=rng.multinomial(len(d),np.ones(len(d))/len(d),size=2000); o=[]
    for c in cs: b=(w@d[c].values)/(w@n); o.append((q[c].mean(),*np.percentile(b,[2.5,97.5])))
    return o
for a,b in (('A','B'),('B','A')):
    for nm,sg in (('甘く見られている',1),('買われすぎ',-1)):
        s=T[(T['期']==a)&(T['騎乗']>=300)&(T['z']*sg>=1.64)]; t=T[(T['期']==b)&(T['騎乗']>=100)][['場','騎手名']]; m=s[['場','騎手名']].merge(t); q=D[D['期']==b].merge(m,on=['場','騎手名'])
        r=boot(q,['w1_d','w3_d','複_d']); print(f'{a}で選ぶ→{b}で確かめる {nm}：選んだ{len(s)}人・確かめた{len(m)}人・{len(q)}騎乗 1着 {r[0][0]*100:+.2f}({r[0][1]*100:+.2f}〜{r[0][2]*100:+.2f}) 3着内 {r[1][0]*100:+.2f}({r[1][1]*100:+.2f}〜{r[1][2]*100:+.2f}) 複勝の戻り {q["複"].mean():.1f}%（差 {r[2][0]:+.1f} {r[2][1]:+.1f}〜{r[2][2]:+.1f}）')
        q2=q[q['人']>=4]; r=boot(q2,['w3_d','複_d']); print(f'      うち4番人気以下 {len(q2)}騎乗 3着内 {r[0][0]*100:+.2f}({r[0][1]*100:+.2f}〜{r[0][2]*100:+.2f}) 複勝 {q2["複"].mean():.1f}%（差 {r[1][0]:+.1f} {r[1][1]:+.1f}〜{r[1][2]:+.1f}）')
X=T[T['期']=='B'].merge(T[T['期']=='A'],on=['場','騎手名'],how='left',suffixes=('','A')); X=X[X['騎乗']>=300]
for nm,sg in (('甘く見られている',1),('買われすぎ',-1)):
    q=X[(X['z']*sg>=1.64)]; q=q[((q['騎乗A']>=300)&(q['三差A']*sg>0))|(~(q['騎乗A']>=300))].sort_values(['場','三差'],ascending=[True,sg<0]); q=q.assign(期間=np.where(q['騎乗A']>=300,'2期間','1期間だけ'))
    print('==',nm); print((q.assign(三差=q['三差']*100,三差A=q['三差A']*100)[['場','騎手名','騎乗','人','三差','三差A','複','複A','期間']]).round(1).to_string(index=False))
k=X[(X['場']=='高知')&X['騎手名'].isin(['吉原寛','中島龍','加藤翔'])]; print(k.assign(三差=k['三差']*100,三差A=k['三差A']*100)[['場','騎手名','騎乗','人','三差','三差A','複','複A']].round(1).to_string(index=False))
