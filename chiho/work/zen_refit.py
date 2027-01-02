# 全部の場で学ぶ形（検証計画 LD2）の、あとの直しの値を決める。見込みは nk_ld2_pred（Y年はY−1年まで、14場で学んだ物）。5場と外の場（名古屋・金沢・佐賀・高知・門別・南関東）で別々の値にする。
# 使い方：python3 -I zen_refit.py [write] [木｜NN｜昔｜名前｜走り]  形（KATA）を選ぶ。write を付けると nar_fix.json の「全部の場で学ぶ」（使う・使う形 は変えない）・*_zen◯.json・非公開の置き場の kishu_zure_base_zen◯.csv.gz に書く
import json, sys, numpy as np, pandas as pd
from itertools import combinations
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); sys.path.insert(0,'/home/claude/boat-oriten/chiho/jra'); import jk_q1, jk_wide, ld2_eval as E
AN='/home/claude/boat-oriten/chiho/an'; num=E.num; NMO=dict(method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-7,maxiter=2000)); BB=E.BB; rd4=lambda d:{k:round(float(v),4) for k,v in d.items()}
CW=['〜420','420〜450','450〜480','480〜510','510〜','無い']; CR=['〜0.11','0.11〜0.12','0.12〜0.13','0.13〜','無い']
def parts(s,p1,p3,h,mg,*_):      # 3着内の元は、その場で初めて走る馬も順を学ぶモデル（LD2c の案イ）
    l1=np.log(np.clip(s.n1(p1),1e-6,1)); hh=s.n3(h); mm=mg-s.gs(mg)/s.n[s.G]; m3=s.n3(s.n3(p3)); return l1,np.log(hh),mm,np.log(m3)
def soft(s,z): st=np.r_[0,np.flatnonzero(np.diff(s.G))+1]; return s.n1(np.exp(z-np.maximum.reduceat(z,st)[s.G]))
def groups(s):
    D=s.D; w=num(D['枠番']).to_numpy(); wg=np.where(w<=2,'内（1〜2枠）',np.where(w<=6,'中（3〜6枠）','外（7〜8枠）')); wk=np.where(np.isnan(w),'',D['競馬場'].str.strip().to_numpy()+'・'+wg)
    bw=num(D['前体重']).to_numpy(); r=num(D['負担重量']).to_numpy()/bw; lw=np.select([np.isnan(bw),bw<420,bw<450,bw<480,bw<510],['無い','〜420','420〜450','450〜480','480〜510'],'510〜'); lr=np.select([np.isnan(r),r<.11,r<.12,r<.13],['無い','〜0.11','0.11〜0.12','0.12〜0.13'],'0.13〜')
    sm=num(D['戦目']); kumi=np.where(D['来かた'].notna()&(sm<=3),D['来かた'].astype(str)+sm.fillna(9).astype(int).astype(str),''); first=((D['来かた']=='ほかの地方')&(sm==1)).to_numpy(); return wk,lw,lr,kumi,first,D['前場'].astype(str).to_numpy()
def run(s,cols,m,V=None,tn2=True,keys=('NN','名前のNN')):
    """V が無ければ m の行で値を決めながら、あれば V を当てて、1着と3着内（帯の直しまで）を返す。順番は pipe.py と同じ。cols＝順の木の1着・3着内、3着内を直接、着差、（ニューラルネットの1着・3着内）×0〜2組（名前は keys。検証計画 NN1・NN3）"""
    if len(cols)>6: return run2(s,cols,m,V,tn2,keys)
    fit=V is None; V={} if fit else V; l1,lh,mm,lm=parts(s,*cols); nn=len(cols)>4; z0=np.zeros(len(l1)); ln1=np.log(np.clip(s.n1(cols[4]),1e-6,1)) if nn else z0; ln3=np.log(s.n3(s.n3(cols[5]))) if nn else z0
    wi=(s.y1>0)&m; y3=s.y3[m]
    if fit:
        r=minimize(lambda w:float(-np.log(np.clip(soft(s,w[0]*l1+w[1]*lh-w[2]*mm+(w[3]*ln1 if nn else 0))[wi],1e-6,1)).mean()),[.8,.1,.0,.3] if nn else [1.,.2,.05],**NMO).x; V['a'],V['b'],e=(round(float(x),3) for x in r[:3])
        if nn: V[keys[0]]={'g':round(float(r[3]),3)}
        def l3(c): q=s.n3(np.exp(c[0]*lm-c[1]*mm+(c[2]*ln3 if nn else 0)))[m]; return float(-(y3*np.log(q)+(1-y3)*np.log(1-q)).mean())
        r=minimize(l3,[.55,.15,.25] if nn else [.75,.25],**NMO).x; V['c'],f=(round(float(x),3) for x in r[:2]); V['着差のモデル']={'e':e,'f':f}; V['初めての馬も順']=True
        if nn: V[keys[0]]['k']=round(float(r[2]),3)
    G_=V.get(keys[0]) or {'g':0,'k':0}; p=soft(s,V['a']*l1+V['b']*lh-V['着差のモデル']['e']*mm+G_['g']*ln1); q=s.n3(np.exp(V['c']*lm-V['着差のモデル']['f']*mm+G_['k']*ln3)); return after(s,p,q,m,V,fit,tn2)
def run2(s,cols,m,V,tn2,keys):
    """ニューラルネットが2組の時。1着の重みは傾きを使って決める（5つの重みはネルダー・ミードだと止まりきらない）"""
    fit=V is None; V={} if fit else V; l1,lh,mm,lm=parts(s,*cols[:4]); X1=np.column_stack([l1,lh,-mm]+[np.log(np.clip(s.n1(c),1e-6,1)) for c in cols[4::2]]); X3=np.column_stack([lm,-mm]+[np.log(s.n3(s.n3(c))) for c in cols[5::2]])
    if fit:
        k=np.flatnonzero(m); g=np.unique(s.G[k],return_inverse=True)[1]; Z=X1[k]; y=s.y1[k]; st=np.r_[0,np.flatnonzero(np.diff(g))+1]; nw=np.bincount(g,y)
        def f(w): a=Z@w; a=a-np.maximum.reduceat(a,st)[g]; e=np.exp(a); b=e/np.bincount(g,e)[g]; return -(y*np.log(np.clip(b,1e-12,1))).sum()/y.sum(),Z.T@(b*nw[g]-y)/y.sum()
        w=minimize(f,np.r_[.5,.15,0,np.full(X1.shape[1]-3,.3)],jac=True,method='L-BFGS-B',options=dict(maxiter=500,ftol=1e-12)).x; V['a'],V['b'],e=(round(float(x),3) for x in w[:3]); y3=s.y3[m]
        def l3(c): q=s.n3(np.exp(X3@c))[m]; return float(-(y3*np.log(q)+(1-y3)*np.log(1-q)).mean())
        c=minimize(l3,np.r_[.35,.1,np.full(X3.shape[1]-2,.25)],method='L-BFGS-B',options=dict(maxiter=200,ftol=1e-11)).x; c=minimize(l3,c,method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-8,maxiter=600)).x; V['c'],f_=(round(float(x),3) for x in c[:2]); V['着差のモデル']={'e':e,'f':f_}; V['初めての馬も順']=True
        for i,n in enumerate(keys[:X1.shape[1]-3]): V[n]={'g':round(float(w[3+i]),3),'k':round(float(c[2+i]),3)}
    ks=keys[:X1.shape[1]-3]; p=soft(s,X1@np.array([V['a'],V['b'],V['着差のモデル']['e']]+[V[n]['g'] for n in ks])); q=s.n3(np.exp(X3@np.array([V['c'],V['着差のモデル']['f']]+[V[n]['k'] for n in ks]))); return after(s,p,q,m,V,fit,tn2)
def after(s,p,q,m,V,fit,tn2):
    """枠・偏り・体の大きさ・来かた・来た場・帯の直し（値を決めるのは fit の時）"""
    wk,lw,lr,kumi,first,fr=groups(s)
    if fit: t=pd.DataFrame({'k':wk[m],'y':s.y1[m],'p':p[m]}).groupby('k').sum(); V['枠の付け直し']={'1着':rd4({k:(a+50)/(b+50) for k,a,b in zip(t.index,t['y'],t['p']) if k})}
    p=s.n1(p*pd.Series(wk).map(V['枠の付け直し']['1着']).fillna(1.0).to_numpy()); X=s.D[['勝']+jk_q1.NEEDS_NAR].copy(); X['p1']=p; X['g']=s.G
    if fit: V['偏りの直し']={'値':jk_q1.fit1(X[m].reset_index(drop=True),'nar','g')}
    p=jk_q1.apply(pd.Series(p),X,V['偏りの直し']['値'],pd.Series(s.G),'nar').to_numpy()
    if fit:
        cw=[c for c in CW if c!='450〜480']; cr=[c for c in CR if c!='0.11〜0.12']; XX=np.column_stack([lw==c for c in cw]+[lr==c for c in cr]).astype(float)[m]; gi=np.unique(s.G[m],return_inverse=True)[1]; lp=np.log(p[m]); ym=s.y1[m]; st=np.r_[0,np.flatnonzero(np.diff(gi))+1]; n=gi.max()+1
        def f(t): a=lp+XX@t; a=a-np.maximum.reduceat(a,st)[gi]; e=np.exp(a); b=e/np.bincount(gi,e)[gi]; return -np.log(b[ym>0]).sum()/n+1e-4*(t**2).sum(),(XX.T@(b-ym))/n+2e-4*t
        t=minimize(f,np.zeros(XX.shape[1]),jac=True,method='L-BFGS-B').x; V['体の大きさの直し']={'使う':True,'値':rd4(dict(zip(['体重・'+c for c in cw]+['斤量比・'+c for c in cr],t)))}
    v=V['体の大きさの直し']['値']; p=s.n1(p*np.exp(np.array([v.get('体重・'+a,0.)+v.get('斤量比・'+b,0.) for a,b in zip(lw,lr)])))
    if fit: t=pd.DataFrame({'k':kumi[m],'y':s.y3[m],'p':q[m]}).groupby('k').sum(); V['来かたの直し']={'掛ける値':rd4({k:(a+10)/(b+10) for k,a,b in zip(t.index,t['y'],t['p']) if k})}
    q=s.n3(q*pd.Series(kumi).map(V['来かたの直し']['掛ける値']).fillna(1.0).to_numpy())
    for nm,ven,y,a in (('1着の掛ける値（来た場）',('大井','浦和'),s.y1,p),('3着内の掛ける値（来た場）',('大井','船橋'),s.y3,q)):
        if fit: V['来かたの直し'][nm]=rd4({b:(y[m&first&(fr==b)].sum()+10)/(a[m&first&(fr==b)].sum()+10) for b in ven}) if tn2 else {}
    o=V['来かたの直し']; p=s.n1(p*np.where(first,pd.Series(fr).map(o['1着の掛ける値（来た場）']).fillna(1.0),1.0)); q=s.n3(q*np.where(first,pd.Series(fr).map(o['3着内の掛ける値（来た場）']).fillna(1.0),1.0)); b=np.clip(np.searchsorted(BB,q,side='right')-1,0,9)
    if fit: V['3着内の帯の直し']={'使う':True,'帯':[float(x) for x in BB],'値':[round(float(x),4) for x in (np.bincount(b[m],s.y3[m],10)+50)/(np.bincount(b[m],q[m],10)+50)]}
    return p,s.n3(q*np.asarray(V['3着内の帯の直し']['値'])[b]),V
COL=['p1_V1','p3_V1','h_V1','mg_V1']
def harv2(s,p): r=p/np.clip(1-p,1e-9,None); return np.clip(p+p*(s.gs(r)-r),0,1)
def iso(x,y,grid,lo=0.,hi=1.): return np.interp(grid,grid,IsotonicRegression(out_of_bounds='clip',y_min=lo,y_max=hi).fit(x,y).predict(grid))
def calibs(s,p,q,fitm,l2=.7,l3=.75):
    """連対・馬連・ワイドの直しの表（作り方は前と同じ。fitm の行のレースで作る）"""
    y2=(s.ch<=2).astype(float); g=np.round(np.arange(0,1.0001,.01),2); ren={'見込み':g.tolist(),'直した見込み':np.round(iso(harv2(s,p)[fitm],y2[fitm],g,.001,.999),4).tolist()}
    st=np.r_[0,np.flatnonzero(np.diff(s.G))+1]; en=np.r_[st[1:],len(s.G)]; PR=[]; WD=[]; T3=[]
    for a,b in zip(st,en):
        x=p[a:b]/p[a:b].sum(); z=q[a:b]/q[a:b].sum(); iu=np.triu_indices(b-a,1); M=x[:,None]*z[None,:]/(1-z[:,None]); P=(M+M.T)[iu]; P=P/P.sum(); two=(s.ch[a:b]<=2); hit=(two[iu[0]]&two[iu[1]]); o=np.argsort(-P,kind='stable')[:10]; f=bool(fitm[a])
        if two.sum()>=2: PR.append(np.column_stack([np.full(len(o),f),P[o],hit[o],np.full(len(o),a)])); T3.append((f,P[o[:3]],hit[o[:3]].any()))
        M=jk_wide.pairprob(x,l2,l3)[iu]; t=s.y3[a:b]>0; WD.append(np.column_stack([np.full(len(M),f),M,t[iu[0]]&t[iu[1]],q[a:b][iu[0]],q[a:b][iu[1]],np.full(len(M),a)]))
    PR=np.vstack(PR); WD=np.vstack(WD); k=PR[:,0]>0; gp=np.round(np.arange(0,.801,.005),3); mp=iso(PR[k,1],PR[k,2],gp); S3=np.array([(f,np.interp(v,gp,mp).sum(),h) for f,v,h in T3],float); g3=np.round(np.arange(0,1.501,.01),2); pair={'見込み':gp.tolist(),'直した見込み':np.round(mp,4).tolist(),'3組の和':g3.tolist(),'3組の和の直した見込み':np.round(iso(S3[S3[:,0]>0,1],S3[S3[:,0]>0,2],g3),4).tolist()}
    k=WD[:,0]>0; gw=np.round(np.arange(0,1.0001,.005),3); mw=iso(WD[k,1],WD[k,2],gw); wide={'λ2':l2,'λ3':l3,'見込み':gw.tolist(),'直した見込み':np.round(mw,4).tolist()}
    lg=lambda v:np.log(np.clip(v,1e-4,1-1e-4)/(1-np.clip(v,1e-4,1-1e-4))); v=np.interp(WD[:,1],gw,mw); la,lb=lg(WD[:,3]),lg(WD[:,4]); X=np.column_stack([lg(v),la+lb,np.abs(la-lb),np.ones(len(v))])
    def f(t): z=np.clip(1/(1+np.exp(-(X[k]@t))),1e-9,1-1e-9); y=WD[k,2]; return -(y*np.log(z)+(1-y)*np.log(1-z)).mean(),X[k].T@(z-y)/len(y)
    t=minimize(f,np.array([1.,0,0,0]),jac=True,method='L-BFGS-B').x; return ren,pair,wide,[round(float(x),4) for x in t],PR,WD,1/(1+np.exp(-(X@t)))
def band(x,y,edges,nm):
    b=np.digitize(x,edges); print('   '+nm+'：'+' ｜ '.join(f'見込み{x[b==i].mean()*100:.1f}%→実際{y[b==i].mean()*100:.1f}%（{(b==i).sum():,}）' for i in range(len(edges)+1) if (b==i).sum()>=50))
HM=['h_V1','mg_V1']; cc=lambda k,*n:[f'p1_{k}',f'p3_{k}']+HM+[f'p{i}_{x}' for x in n for i in '13']
# 形：（値の名前の頭, 置く物の名前の尾, 要る見込み, 5場の列, 外の場の列, 朝に使う部分（5場・外の場）[, NN の値の名前]）。木＝LD2、NN＝NN1、昔＝LD3b・NN2（5場は NN が昔の分も学ぶ、外の場は順の木が昔の分も学ぶ）
KATA={'木':('','',(),cc('V1'),cc('V1'),None,None),
      'NN':('NN・','_nn',(('nk_nn1_pred','NN'),),cc('V1','NN'),cc('V1','NN'),{'順':'ki','NN':'nn'},{'順':'ki','NN':'nn'}),
      '昔':('昔・','_old',(('nk_nn1_pred','NN'),('nk_nn2_pred','NNo'),('nk_ld3_pred','V6b')),cc('V1','NNo'),cc('V6b','NN'),{'順':'ki','NN':'nn_old'},{'順':'ki_old','NN':'nn'}),
      # 名前＝CJ1＋NN3（1/2 夜の答え合わせで通った物）：順の木は中央の成績入り、NN は名前も覚える物だけ。3着内用の重みの木（T3。V1f・V6f）は通らなかったので使わない
      '名前':('名前・','_na',(('nk_cj1_pred',('p1_V1c','p3_V1c','p1_V6c','p3_V6c')),('nk_fin1_pred',('p1_NAof','p3_NAof')),('nk_fin2_pred',('p1_NAnf','p3_NAnf'))),['p1_V1c','p3_V1c']+HM+['p1_NAof','p3_NAof'],['p1_V6c','p3_V6c']+HM+['p1_NAnf','p3_NAnf'],{'順':'ki','NN':None,'名前':'na_old'},{'順':'ki_old','NN':None,'名前':'na'},('名前のNN',))}
# 走り＝名前の形に、過去の走りを1つずつ読む NN（SQ1。5場・外の場とも今の分だけで学ぶ SQw。名前も覚える・読む部分2倍）を足す
_n=KATA['名前']; KATA['走り']=('走り・','_sq',_n[2]+(('nk_sq6p3_pred',('p1_SQw','p3_SQw')),),_n[3]+['p1_SQw','p3_SQw'],_n[4]+['p1_SQw','p3_SQw'],{**_n[5],'走り':'sq'},{**_n[6],'走り':'sq'},('名前のNN','走りのNN'))
if __name__=='__main__':
    wr='write' in sys.argv; A=E.A0; kata=next((k for k in KATA if k in sys.argv),'木'); pre,sfx,need,c5,cx,f5,fx=KATA[kata][:7]; ks=(KATA[kata]+(('NN','名前のNN'),))[7]; print('形',kata)
    for f,c in need: B_=E.rd(f); B_['馬番']=num(B_['馬番']); A=A.merge(B_[E.K+['馬番']+([f'p1_{c}',f'p3_{c}'] if isinstance(c,str) else list(c))],on=E.K+['馬番'],how='inner')
    COL=list(dict.fromkeys(c5+cx)); g=A.groupby(E.K); A=A[(g['勝'].transform('sum')>=1)&(g['3着内'].transform('sum')>=3)&(A['n']>=5)&(g['馬番'].transform('size')==A['n'])&A[COL].notna().all(axis=1).groupby([A[k] for k in E.K]).transform('all')]
    OUT={}
    for nm,sel,t2,co_ in (('値',A['まとまり']=='5',True,c5),('値（外の場）',A['まとまり']!='5',False,cx)):
        s=E.Set(A[sel]); c=[s.D[x].to_numpy(float) for x in co_]; al=np.ones(len(s.D),bool); p0=s.n1(c[0]); q0=s.n3(c[1]); pc=np.empty(len(al)); qc=np.empty(len(al))
        for tr,te in (('A','B'),('B','A')): x,y,_=run(s,c,s.per==tr,None,t2,ks); k=s.per==te; pc[k]=x[k]; qc[k]=y[k]
        s.cmp(f'{nm}：あとの直しを全部掛けた形（期間の外で決めた値） と 順を学ぶモデルだけ',(pc,qc),(p0,q0)); p,q,V=run(s,c,al,None,t2,ks); OUT[nm]=V; print('  全部の期間で決めた値',{k:V[k] for k in ('a','b','c','着差のモデル','NN','名前のNN','走りのNN') if k in V},V['3着内の帯の直し']['値']); x,y,_=run(s,c,al,V,t2,ks); print('  決めた値を当て直して同じになるか',round(float(np.abs(x-p).max()),6),round(float(np.abs(y-q).max()),6))
        if nm=='値': S5,P5,Q5,QC,PC=s,p,q,qc,pc
    s=S5; print('\n==== 連対・馬連・ワイドの直し（5場。2021〜23年で作って2024〜26年を見る） ===='); fa=s.per=='A'; ren,pair,wide,co,PR,WD,wq=calibs(s,PC,QC,fa); k=PR[:,0]==0
    band(np.interp(harv2(s,PC),ren['見込み'],ren['直した見込み'])[~fa],(s.ch<=2)[~fa],[.05,.1,.2,.3,.4,.5,.6,.7,.8],'連対'); band(np.interp(PR[k,1],pair['見込み'],pair['直した見込み']),PR[k,2],[.05,.1,.15,.2,.3,.4],'馬連の組'); k=WD[:,0]==0; band(wq[k],WD[k,2],[.05,.1,.2,.3,.4,.5,.6],'ワイドの組'); print('   ワイドの係数（2021〜23年）',co)
    ren,pair,wide,co,_,_,_=calibs(s,P5,Q5,np.ones(len(s.D),bool)); OUT['値']['ワイドの3着内の直し']={'使う':True,'係数':co}; print('   全部の期間のワイドの係数',co)
    J=pd.read_pickle('/tmp/all_h.pkl'); J['_v']=J['場'].astype(str).str.strip(); J['_r']=num(J['レース番号']); J['馬番']=num(J['馬番']); D=s.D.copy(); D['_v']=D['競馬場'].str.strip(); D['_r']=num(D['レース番号']); D['p']=Q5; D['w']=s.y3; D=D.merge(J[['_v','日','_r','馬番','騎手名','騎手所属']].rename(columns={'日':'競走年月日'}).drop_duplicates(['_v','競走年月日','_r','馬番']),on=['_v','競走年月日','_r','馬番'],how='left'); D=D[(D['競走年月日']>='20250101')&D['騎手名'].notna()]
    D['key']=D['騎手名'].str.strip()+'|'+D['騎手所属'].str.strip()+'|'+D['_v'].map({'盛岡':'岩手','水沢':'岩手','園田':'兵庫','姫路':'兵庫','笠松':'笠松'}); B=D.groupby(['key','競走年月日']).agg(w=('w','sum'),p=('p','sum')).reset_index().rename(columns={'競走年月日':'日'}); B['p']=B['p'].round(5); print('騎手のずれの元表',len(B),B['日'].min(),B['日'].max(),B['key'].nunique())
    OUT['値']['騎手のずれの直し']={'使う':True,'日数':365,'足す数':50,'元表':f'kishu_zure_base_zen{sfx}.csv.gz'}
    for k in OUT: OUT[k]['表']=f'_zen{sfx}'
    json.dump({'V':OUT,'連対':ren,'馬連':pair,'ワイド':wide},open('/tmp/zen_vals.json','w'),ensure_ascii=False); B.to_csv('/tmp/kishu_zure_base_zen.csv.gz',index=False,compression='gzip')
    if wr:
        d=json.load(open(f'{AN}/nar_fix.json',encoding='utf-8')); old=d.get('全部の場で学ぶ',{}); d['全部の場で学ぶ']={**old,'使う':old.get('使う',False),**{pre+k:v for k,v in OUT.items()},**({'形':{**old.get('形',{}),pre+'値':f5,pre+'値（外の場）':fx}} if f5 else {}),'作り方'+(f'（{kata}）' if pre else ''):'検証計画 LD1・LD2（2027-01-01）。地方の全部の場（帯広を除く14場）で週1回学んだモデル（chiho-zen.yml）の見込みに掛ける値。2021〜2026年の全部で決めた（chiho/work/zen_refit.py）。5場は「値」、ほかの場は「値（外の場）」'}; json.dump(d,open(f'{AN}/nar_fix.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
        for nm,x in (('rentai_calib_zen'+sfx,ren),('pair_calib_zen'+sfx,pair),('wide_calib_zen'+sfx,wide)): x['作り方']='検証計画 LD2。全部の場で学ぶ形の見込みで作り直した表（2021〜2026年、chiho/work/zen_refit.py）'; json.dump(x,open(f'{AN}/{nm}.json','w',encoding='utf-8'),ensure_ascii=False)
        B.to_csv(f'{E.S}/data/ref/kishu_zure_base_zen{sfx}.csv.gz',index=False,compression='gzip'); print('書いた')
