import pandas as pd, numpy as np, sys, glob, json, io, contextlib, re
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work')
with contextlib.redirect_stdout(io.StringIO()):
    from kz1 import cmp,F4,num
    import kz1_pairs
S='/home/claude/chiho-keiba'; H=kz1_pairs.H; rng=np.random.default_rng(11)
print('(c2) 中島騎手の馬を入れた組（相手はほかの全部の馬。同じ人気の組み合わせの帯とくらべる）')
H['中']=H['騎手名']=='中島龍'; H['吉']=H['騎手名']=='吉原寛'
def pairs1(D,key):
    rows=[]
    for r,g in D.groupby('rid'):
        if r not in kz1_pairs.hw or r not in kz1_pairs.hu or not g[key].any(): pass
        if r not in kz1_pairs.hw or r not in kz1_pairs.hu: continue
        v=list(zip(g['番'],g['人'],g[key],g['日']))
        for i in range(len(v)):
            for k in range(i+1,len(v)):
                a,b=v[i],v[k]; q=(r,min(a[0],b[0]),max(a[0],b[0])); p=sorted((kz1_pairs.bd(a[1]),kz1_pairs.bd(b[1])))
                rows.append((a[3],f'{p[0]}{p[1]}',a[2] or b[2],kz1_pairs.W.get(q,0),kz1_pairs.U.get(q,0),q in kz1_pairs.W,q in kz1_pairs.U,min(a[1],b[1]),(a[1] if a[2] else b[1]) if (a[2] or b[2]) else 0,(b[1] if a[2] else a[1]) if (a[2] or b[2]) else 0))
    return pd.DataFrame(rows,columns=['日','帯','両','ワ','馬','ワ中','馬中','上人','騎人','相人'])
for per in 'AB':
    Q=pairs1(H[H['期']==per],'中'); kz1_pairs.pcmp(Q[(Q['相人']<=5)|(~Q['両'])],f'{per} 中島＋1〜5番人気')
    kz1_pairs.pcmp(Q[((Q['騎人']>=4)&(Q['相人']<=5))|(~Q['両'])],f'{per} 中島が4番人気〜＋1〜5番人気')
print('(g) AIの直し（f）を入れた1着の見込みと実際')
G=pd.concat([pd.read_csv(f'{S}/data/exp/nk_z2o_g1_pred_{y}.csv.gz') for y in range(2021,2027)]); G=G[G['競馬場'].str.contains('金沢')].copy(); G['日']=G['競走年月日'].astype(str); G['rid']=G['日']+'_'+G['レース番号'].astype(int).astype(str).str.zfill(2); G['番']=G['馬番'].astype(float)
G['e']=G['pm']*np.exp(G['f']); G['pa']=G['e']/G.groupby('rid')['e'].transform('sum'); G['pmn']=G['pm']/G.groupby('rid')['pm'].transform('sum')
G=G.merge(H[['rid','番','騎手名','w1','w3','期','ア']],on=['rid','番'],how='inner'); print('  頭数',len(G),G['日'].min(),G['日'].max())
def ratio(q,c):
    d=q.groupby('日')[['w1',c]].sum().values; w=rng.multinomial(len(d),np.ones(len(d))/len(d),size=2000); b=(w@d[:,0])/(w@d[:,1]); return '%.2f(%.2f〜%.2f)'%(q['w1'].sum()/q[c].sum(),*np.percentile(b,[2.5,97.5]))
for nm,m in (('前年上位4人',G['ア']),('意見の4人',G['騎手名'].isin(F4)),('中島',G['騎手名']=='中島龍'),('青柳',G['騎手名']=='青柳正'),('栗原',G['騎手名']=='栗原大'),('吉原',G['騎手名']=='吉原寛'),('柴田',G['騎手名']=='柴田勇'),('魚住',G['騎手名']=='魚住謙')):
    print('  ',nm,' ｜ '.join(f'{p} 人気だけ {ratio(G[m&(G["期"]==p)],"pmn")} AI込み {ratio(G[m&(G["期"]==p)],"pa")} fの平均 {G[m&(G["期"]==p)]["f"].mean():+.2f}' for p in 'AB'))
print('(g2) 毎朝の一覧（金沢、参考）での3着内の見込みと実際')
rows=[]
for f in sorted(glob.glob(f'{S}/data/picks_extra/*金沢*.json')):
    d=re.search(r'(\d{8})_',f).group(1); j=json.load(open(f))
    for r in j['レース']:
        if r['場']!='金沢': continue
        for h in r['馬']: rows.append((f"{d}_{str(r['R']).zfill(2)}",float(h['馬番']),h['三着内'],h['p1']))
Z=pd.DataFrame(rows,columns=['rid','番','p3','p1']).drop_duplicates(['rid','番']).merge(H[['rid','番','騎手名','w1','w3','人','複','単','日']],on=['rid','番'])
print('   日数',Z['日'].nunique(),'レース',Z['rid'].nunique()); 
for nm,m in (('意見の4人',Z['騎手名'].isin(F4)),('中島',Z['騎手名']=='中島龍'),('青柳',Z['騎手名']=='青柳正'),('栗原',Z['騎手名']=='栗原大'),('吉原',Z['騎手名']=='吉原寛'),('ほか',~Z['騎手名'].isin(F4))):
    q=Z[m]; print('  ',nm,len(q),'3着内の見込み %.1f%% 実際 %.1f%%'%(q['p3'].mean(),q['w3'].mean()*100),'1着の見込み %.1f%% 実際 %.1f%%'%(q['p1'].mean()*100,q['w1'].mean()*100))
print('(j) 直前のオッズの動き（単勝。15〜25分前 → 確定に近い最後の回）')
O=[]
for f in sorted(glob.glob(f'{S}/data/daily/*/odds_snap_other.csv.gz')):
    o=pd.read_csv(f,dtype=str,keep_default_na=False)
    if '競馬場' not in o: continue
    o=o[o['競馬場'].str.contains('金沢')&(o['賭式']=='単勝')]
    if len(o): O.append(o)
O=pd.concat(O); O['分']=num(O['発走まで分']); O['オ']=num(O['オッズ']); O['rid']=O['競走年月日'].str.replace(r'\D','',regex=True)+'_'+O['レース番号'].str.zfill(2); O['番']=num(O['番号1'])
a=O[O['分'].between(12,30)].sort_values('分').groupby(['rid','番'])['オ'].first(); b=O[O['分']<=3].sort_values('分').groupby(['rid','番'])['オ'].first()
M=pd.concat([a.rename('前'),b.rename('後')],axis=1).dropna().reset_index().merge(H[['rid','番','騎手名','日','人','w1','w3']],on=['rid','番']); M['比']=np.log(M['後']/M['前']); print('   日',M['日'].nunique(),'頭',len(M))
for nm,m in (('意見の4人',M['騎手名'].isin(F4)),('中島',M['騎手名']=='中島龍'),('ほか',~M['騎手名'].isin(F4))):
    for bnd,x,y in (('10倍未満',0,10),('10〜50倍',10,50)):
        q=M[m&M['前'].between(x,y,inclusive='left')]; print('  ',nm,bnd,len(q),'動きの真ん中 ×%.2f'%np.exp(q['比'].median()),'2割以上下がった %.0f%%'%((q['比']<np.log(0.8)).mean()*100))
