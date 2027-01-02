# 本番の流れ（pipe.py＋zen.py。nk_zen_chk.py が置いた zenchk_日付_番号）で作り直した過ぎた日の一覧と、答え合わせに使った見込み（同じ値）が同じになるか
# 使い方：python3 -I chk_form.py 形（木｜NN｜昔｜名前） 番号（1〜6。6＝5場） 日付 …（番号と日付の組をいくつでも）
import sys, json, glob, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/boat-oriten/chiho/work'); import zen_refit as R, ld2_eval as E
kt=sys.argv[1]; pre,sfx,need,c5,cx,f5,fx=R.KATA[kt][:7]; ks=(R.KATA[kt]+(('NN','名前のNN'),))[7]; Z=json.load(open('/home/claude/boat-oriten/chiho/an/nar_fix.json',encoding='utf-8'))['全部の場で学ぶ']; A=E.A0
for f,c in need: B=E.rd(f); B['馬番']=E.num(B['馬番']); A=A.merge(B[E.K+['馬番']+([f'p1_{c}',f'p3_{c}'] if isinstance(c,str) else list(c))],on=E.K+['馬番'],how='left')
GR={'1':'1','2':'1','3':'2','4':'3','5':'4','6':'5'}      # nk_pipeo の番号 → 答え合わせのまとまり
for g,day in zip(sys.argv[2::2],sys.argv[3::2]):
    J=json.load(open(glob.glob(f'{E.S}/data/exp/zenchk_{day}_{g}/data/picks/{day}.json')[0],encoding='utf-8')); print(g,day,J.get('作った時刻'),J.get('学び')); co=c5 if g=='6' else cx
    D=A[(A['競走年月日']==day)&(A['まとまり']==GR[g])]; D=D[D[co].notna().all(axis=1)]; s=E.Set(D); p,q,_=R.run(s,[s.D[x].to_numpy(float) for x in co],np.ones(len(s.D),bool),Z[pre+('値' if g=='6' else '値（外の場）')],True,ks); T=s.D.assign(P=p,Q=q); T['v']=T['競馬場'].str.strip(); T['r']=E.num(T['レース番号']).astype(int)
    RL=pd.concat([pd.read_csv(x,dtype=str,keep_default_na=False) for x in glob.glob(f'{E.S}/data_all/race/{day[:6]}/00_*')]); RL=RL[RL['競走年月日']==day]; RL['v']=RL['競馬場'].str.strip(); RL['r']=E.num(RL['レース番号'])
    X=pd.DataFrame([(str(r['場']).strip(),int(r['R']),int(h['馬番']),h['p1'],h['三着内']/100) for r in J['レース'] for h in r['馬']],columns=['v','r','馬番','p1','p3']).merge(T[['v','r','馬番','P','Q']],on=['v','r','馬番']); X=X[X.groupby(['v','r'])['P'].transform('sum')>.999].merge(RL[['v','r','馬場','天候']].drop_duplicates(),on=['v','r'],how='left')
    X['a']=(X['p1']-X['P']).abs()*100; X['b']=(X['p3']-X['Q']).abs()*100; print(f'  馬 {len(X)} 相関 1着 {np.corrcoef(X.p1,X.P)[0,1]:.5f} 3着内 {np.corrcoef(X.p3,X.Q)[0,1]:.5f}（a＝1着・b＝3着内のちがい、ポイント）'); print(X.groupby(['v','馬場','天候'])[['a','b']].agg(['mean','max']).round(2).to_string())
