# KZ3：よその場に乗りに来た上位騎手は、人気より来るか（検証計画 KZ3。数える前に書いた）
import pandas as pd, numpy as np, glob
S='/home/claude/chiho-keiba'; rng=np.random.default_rng(13); D=pd.read_pickle('/tmp/kz6_D.pkl')
print(D['騎手所属'].value_counts().head(20).to_dict())
def home(x):
    for k,v in (('岩手','岩手'),('盛岡','岩手'),('水沢','岩手'),('愛知','名古屋'),('名古屋','名古屋'),('笠松','笠松'),('金沢','金沢'),('兵庫','兵庫'),('高知','高知'),('佐賀','佐賀'),('北海道','門別'),('門別','門別'),('大井','南関東'),('川崎','南関東'),('船橋','南関東'),('浦和','南関東')):
        if k in x: return v
    return ''
reg={'盛岡':'岩手','水沢':'岩手','名古屋':'名古屋','笠松':'笠松','金沢':'金沢','園田':'兵庫','姫路':'兵庫','高知':'高知','佐賀':'佐賀','門別':'門別','大井':'南関東','川崎':'南関東','船橋':'南関東','浦和':'南関東'}
D['本']=D['騎手所属'].map({x:home(x) for x in D['騎手所属'].unique()}); D['地']=D['場'].map(reg)
# 前の年の勝ち数（2020年の分は別に読む）
use=['競馬場','競走年月日','レース番号','馬番','騎手名','騎手所属','着順']
P=pd.concat([pd.read_csv(f,dtype=str,keep_default_na=False,usecols=use) for f in glob.glob(f'{S}/data_all/race/2020*/*horselist*.csv.gz')],ignore_index=True); P['場']=P['競馬場'].str.strip(); P=P[P['場'].isin(reg)].drop_duplicates(['場','競走年月日','レース番号','馬番']); P['本']=P['騎手所属'].map({x:home(x) for x in P['騎手所属'].unique()}); P['地']=P['場'].map(reg); P['年']=2020; P['w1']=(P['着順']=='1')*1
W=pd.concat([P[['年','本','地','騎手名','w1']],D[['年','本','地','騎手名','w1']]]); W=W[W['本']==W['地']].groupby(['年','本','騎手名'])['w1'].sum().reset_index(); W['順']=W.groupby(['年','本'])['w1'].rank(ascending=False,method='first')
top=set((int(y)+1,h,j) for y,h,j,r in zip(W['年'],W['本'],W['騎手名'],W['順']) if r<=5); D['上']=[(y,h,j) in top for y,h,j in zip(D['年'],D['本'],D['騎手名'])]
D['よそ']=(D['本']!='')&(D['本']!=D['地'])
def show(x,t):
    if len(x)<200: print(f'  {t} {len(x)}騎乗（少ない）'); return
    d=x.groupby('日')[['w1_d','w3_d','複_d']].sum().values; n=x.groupby('日').size().values; w=rng.multinomial(len(d),np.ones(len(d))/len(d),size=2000); m=w@n; q=[np.percentile((w@d[:,k])/m,[2.5,97.5]) for k in range(3)]
    print(f'  {t} {len(x)}騎乗・平均{x["人"].mean():.1f}番人気 1着{x["w1"].mean()*100:.1f}% 差{x["w1_d"].mean()*100:+.1f}({q[0][0]*100:+.1f}〜{q[0][1]*100:+.1f}) 3着内{x["w3"].mean()*100:.1f}% 差{x["w3_d"].mean()*100:+.1f}({q[1][0]*100:+.1f}〜{q[1][1]*100:+.1f}) 複勝{x["複"].mean():.1f}% 差{x["複_d"].mean():+.1f}({q[2][0]:+.1f}〜{q[2][1]:+.1f})')
for p in 'AB':
    print('==',p); Z=D[(D['期']==p)&D['上']]; show(Z[Z['よそ']],'よその場'); show(Z[Z['よそ']&(Z['人']>=4)],'よその場・4番人気以下'); show(Z[Z['よそ']&(Z['人']<=3)],'よその場・1〜3番人気'); show(Z[~Z['よそ']],'所属の場')
    show(D[(D['期']==p)&D['よそ']&~D['上']],'（くらべる用）よその場に来た、上位でない騎手')
    print('  -- 場ごと（よその場）'); 
    for v in ('笠松','名古屋','金沢','高知','佐賀','園田','水沢','盛岡','門別'): show(Z[Z['よそ']&(Z['場']==v)],v)
print('== 2人の複勝の戻りの差（95%幅）')
for j,v in (('渡邊竜','笠松'),('渡邊竜','名古屋'),('望月洵','笠松'),('望月洵','名古屋')):
    for p in 'AB':
        x=D[(D['騎手名']==j)&(D['場']==v)&(D['期']==p)]
        if len(x)>=200: show(x,f'{j} {v} {p}')
