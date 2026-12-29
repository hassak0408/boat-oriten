import pandas as pd, numpy as np, re, sys
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work')
from kz1 import H,R,P,cmp,F4,num
def parse(s):
    out=[]; 
    for t in re.findall(r'\*?\d+',s.replace('（','(').replace('）',')')): out.append(t)
    # * は並びの先頭
    seq=[]; i=0
    for g in re.findall(r'\([^)]*\)|\*?\d+',s):
        m=re.findall(r'(\*?)(\d+)',g); m=sorted(m,key=lambda x:0 if x[0] else 1) if any(x[0] for x in m) else m; seq+= [int(x[1]) for x in m]
    return seq
C1={};C4={}
for _,r in R.iterrows():
    cs=[r[f'コーナー通過順{i}'] for i in range(1,9)]; nm=[r[f'コーナー名称{i}'] for i in range(1,9)]
    cs=[(n,c) for n,c in zip(nm,cs) if c]
    if not cs: continue
    a=parse(cs[0][1]); b=parse(cs[-1][1])
    for k,x in enumerate(a): C1[(r['rid'],x)]=k+1
    for k,x in enumerate(b): C4[(r['rid'],x)]=k+1
key=list(zip(H['rid'],H['番'].astype(int)))
H['c1']=[C1.get(k,np.nan) for k in key]; H['c4']=[C4.get(k,np.nan) for k in key]
H['位']=np.where(H['c1']==1,'先頭',np.where(H['c1']<=3,'2〜3番手',np.where(H['c1'].notna(),'4番手〜','')))
H.to_pickle('/tmp/kz_h3.pkl')
JJ=F4+['柴田勇','魚住謙']
for per,sel in (('A 2021-23',H['期']=='A'),('B 2024-26',H['期']=='B')):
    D=H[sel&(H['位']!='')].copy(); D['cell']=D['人c'].astype(int).astype(str)+'_'+D['帯']
    print('==',per,'最初のコーナーの位置（同じ人気のほかの騎手の割合）と、同じ位置・同じ人気のほかの騎手との差')
    tot=D.groupby('位')[['w1','w3']].mean()*100; print(tot.round(1).to_dict())
    for j in JJ:
        g=D['騎手名']==j; o=D[~g]; line=f'{j} {int(g.sum()):>4} '
        w=D[g].groupby('cell').size()/g.sum()
        for p in ('先頭','2〜3番手','4番手〜'):
            sh=(D[g]['位']==p).mean()*100; bs=(o.assign(t=o['位']==p).groupby('cell')['t'].mean().reindex(w.index)*w).sum()*100
            q=D[D['位']==p]; qg=q['騎手名']==j; b1=q[~qg].groupby('cell')[['w1','w3','単','複']].mean(); z=q[qg].join(b1,on='cell',rsuffix='b')
            line+=f'｜{p} {sh:.0f}%(他{bs:.0f}) 1着{z["w1"].mean()*100:.1f}(他{z["w1b"].mean()*100:.1f}) 3着内{z["w3"].mean()*100:.1f}(他{z["w3b"].mean()*100:.1f}) 単{z["単"].mean():.0f} 複{z["複"].mean():.0f} '
        print(line)
    print('  勝ち方：勝った時の最初のコーナーの位置')
    al=D[D['w1']==1]['位'].value_counts(normalize=True)*100; print('   全体',al.round(0).to_dict())
    for j in JJ: v=D[(D['w1']==1)&(D['騎手名']==j)]; print('  ',j,len(v),(v['位'].value_counts(normalize=True)*100).round(0).to_dict(),'最後のコーナー4番手以下からの勝ち %.0f%%（全体 %.0f%%）'%((v['c4']>=4).mean()*100,(D[D['w1']==1]['c4']>=4).mean()*100))
print('== 1番人気に乗った時')
for per,sel in (('A',H['期']=='A'),('B',H['期']=='B'),('26',H['年']==2026)):
    D=H[sel&(H['人']==1)]
    for j in F4+['柴田勇']:
        if (D['騎手名']==j).sum()>=40: cmp(D,lambda d:d['騎手名']==j,f'{j} {per} 1番人気')
