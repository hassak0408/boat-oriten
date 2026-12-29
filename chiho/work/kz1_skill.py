import pandas as pd, numpy as np, glob
S='/home/claude/chiho-keiba'; use=['競馬場','競走年月日','レース番号','馬番','馬名','生年月日','騎手名','騎手所属','着順','人気']
D=pd.concat([pd.read_csv(f,dtype=str,keep_default_na=False,usecols=use) for y in (2021,2022,2023,2024,2025,2026) for f in glob.glob(f'{S}/data_all/race/{y}*/*horselist*.csv.gz')],ignore_index=True)
D['場']=D['競馬場'].str.replace('競馬場','').str.strip(); D=D[~D['場'].str.contains('帯広')].drop_duplicates(['場','競走年月日','レース番号','馬番'])
D['日']=D['競走年月日'].str.replace(r'\D','',regex=True); D['年']=D['日'].str[:4].astype(int); D['着']=pd.to_numeric(D['着順'],errors='coerce'); D['人']=pd.to_numeric(D['人気'],errors='coerce'); D=D[D['着'].notna()]
D['rid']=D['場']+D['日']+D['レース番号'].str.zfill(2); D['n']=D.groupby('rid')['着'].transform('size'); D=D[D['n']>=5]
D['y']=(D['着']-1)/(D['n']-1)*9; D['y']=D['y'].clip(0,9); D['馬']=D['馬名']+D['生年月日']; D['半']=np.where(D['日'].str[4:6].astype(int)<=6,'前','後')
def skill(X,minr=300):
    X=X.copy(); c=X['騎手名'].value_counts(); keep=[j for j in c.index if c[j]>=minr]; X['j']=np.where(X['騎手名'].isin(keep),X['騎手名'],'その他')
    g=X['馬']+X['年'].astype(str)+X['半']; k=g.map(g.value_counts()); X=X[k>=2]; g=g[k>=2]
    J=pd.get_dummies(X['j']).astype(float); names=J.columns.tolist(); y=X['y']
    yd=(y-y.groupby(g.values).transform('mean')).values; Jd=(J-J.groupby(g.values).transform('mean')).values
    A=Jd.T@Jd; lam=5.0; Ai=np.linalg.pinv(A+lam*np.eye(len(names))); b=Ai@(Jd.T@yd); res=yd-Jd@b; dof=len(yd)-g.nunique()-len(names); s2=(res@res)/dof; se=np.sqrt(np.diag(Ai@A@Ai)*s2)
    w=X['j'].value_counts().reindex(names).values; m=np.average(b,weights=w); r=pd.DataFrame({'騎手':names,'効果':b-m,'se':se,'騎乗':c.reindex(names).values}).query("騎手!='その他'")
    return r
if __name__=='__main__':
    out=[]
    for per,ys in (('A',(2021,2022,2023)),('B',(2024,2025,2026))):
        for v,X in D[D['年'].isin(ys)].groupby('場'):
            nr=X['rid'].nunique()
            if nr<300: continue
            win=X[X['着']==1]['騎手名'].value_counts(); r=skill(X); sd=np.sqrt(max(0,np.average((r['効果']-np.average(r['効果'],weights=r['騎乗']))**2,weights=r['騎乗'])-np.average(r['se']**2,weights=r['騎乗'])))
            top=r.sort_values('効果'); best4=np.average(top['効果'].head(4)); rest=np.average(top['効果'].iloc[4:],weights=top['騎乗'].iloc[4:]) if len(top)>4 else np.nan
            out.append((per,v,nr,win.head(1).sum()/nr*100,win.head(4).sum()/nr*100,win.head(8).sum()/nr*100,len(r),sd,best4-rest))
    O=pd.DataFrame(out,columns=['期','場','レース','1位の勝ち割合','上位4人','上位8人','騎手数','腕の散らばり','上手い4人と残りの差']); 
    for per in 'AB': print(per); print(O[O['期']==per].sort_values('上位4人',ascending=False).round(2).to_string(index=False))
    for per,ys in (('A',(2021,2022,2023)),('B',(2024,2025,2026)),('26',(2026,))):
        r=skill(D[(D['場']=='金沢')&D['年'].isin(ys)],150 if per=='26' else 300).sort_values('効果'); print('金沢',per,'（10頭立てに直した着順の差。マイナス＝前に来る）'); print(r.round(2).to_string(index=False))
    D.to_pickle('/tmp/all_h.pkl')
