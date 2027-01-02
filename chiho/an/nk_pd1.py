"""地方：PD1（検証計画「血統・馬主・牧場の成績を足す」）。Y年の14場の全部の馬の見込みを、今の材料153種類に ped_feat.py の27種類を足して、順を学ぶモデル（jsoft、V1 と同じ作り）とニューラルネット（zen_nn の BEST、乱数3つ）で出す。
学ぶのは全部の場・2017年〜Y−1年。見込みは馬場を良・天候を晴にした形。出力：STORE/data/exp/nk_pd1_pred_年.csv.gz（p1_V1p・p3_V1p・p1_NNp・p3_NNp、地方での走数）
使い方：python chiho/an/nk_pd1.py STORE 年（chiho-exp で年ごとに並べて動かす）"""
import os, sys, json, subprocess, tempfile, time
import numpy as np, pandas as pd
try: import jax      # noqa: F401
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen_feat as ZF, zen_nn as NN, ped_feat as PD, jsoft
store, Y = sys.argv[1], int(sys.argv[2]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True)
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log); F = F['順'] + PD.NAMES; H = H[H['年'] <= Y].reset_index(drop=True)
P = PD.make([f'{store}/data_all'], log=log); P['馬番'] = pd.to_numeric(P['馬番']).astype('float32')
for k in PD.KEY: H[k] = H[k].astype(str); P[k] = P[k].astype(str)
n0 = len(H); H = H.merge(P, on=PD.KEY + ['馬番'], how='left'); assert len(H) == n0; log('血統などの付かない行', int(H['血_父n'].isna().sum())); del P
te = H[H['年'] == Y].copy(); tr = H[H['年'] < Y]; tr = tr[list(dict.fromkeys(F + ['勝', '着', '年月日', '場', 'R', '馬番']))].reset_index(drop=True); del H
o = te[['まとまり'] + ZF.KEY + ['馬番', '年', '全走']].copy(); w = te['勝'].values == 1; five = (te['まとまり'] == '5').values; ll = lambda p, k: round(float(-np.log(np.clip(p[w & k], 1e-9, 1)).mean()), 4)
te['馬場c'] = float(codes['馬場c']['良']); te['天候c'] = float(codes['天候c']['晴']); te['同馬場走'] = te['良走'].astype('float32'); te['同馬場着率'] = te['良着率'].astype('float32')
NF = json.load(open(f'{HERE}/nar_fix.json', encoding='utf-8')); FE = [c for c in F if tr[c].nunique(dropna=True) >= 2]; log('学ぶ頭', len(tr), '予想する頭', len(te), '材料', len(FE))
ms = jsoft.fit(tr, FE, ZF.CAT, wt=tuple(NF['重み']), params=NF['木']); p1, p3 = jsoft.predict(ms, te, FE); o['p1_V1p'] = p1; o['p3_V1p'] = p3; log(Y, '年 木＋血統 木の数', [int(b.best_iteration) for b in ms], '1着の当て分け 5場', ll(p1, five), '外の場', ll(p1, ~five))
ms = NN.fit(tr, FE, seeds=(0, 1, 2), log=log, **NN.BEST); p1, p3 = NN.predict(ms, te); o['p1_NNp'] = p1; o['p3_NNp'] = p3; log(Y, '年 NN＋血統 1着の当て分け 5場', ll(p1, five), '外の場', ll(p1, ~five))
os.makedirs(f'{store}/data/exp', exist_ok=True); o.to_csv(f'{store}/data/exp/nk_pd1_pred_{Y}.csv.gz', index=False, float_format='%.6g'); log('できた', len(o))
