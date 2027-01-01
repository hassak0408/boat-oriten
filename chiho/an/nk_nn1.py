"""地方：NN1（検証計画「ニューラルネットを混ぜる」）。Y年の14場の全部の馬の見込みを、全部の場・2017年〜Y−1年で学んだニューラルネット（zen_nn.py。作りは2020年だけで選んだ BEST、乱数3つ）で出す。
見込みは馬場を良・天候を晴にした形。出力：STORE/data/exp/nk_nn1_pred_年.csv.gz（p1_NN・p3_NN）
使い方：python chiho/an/nk_nn1.py STORE 年（chiho-exp で年ごとに並べて動かす）"""
import os, sys, subprocess, tempfile, time
import numpy as np, pandas as pd
try: import jax      # noqa: F401
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen_feat as ZF, zen_nn as NN
store, Y = sys.argv[1], int(sys.argv[2]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True)
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log); F = F['順']; H = H[H['年'] <= Y].reset_index(drop=True); te = H[H['年'] == Y].copy(); tr = H[H['年'] < Y]; del H
o = te[['まとまり'] + ZF.KEY + ['馬番', '年']].copy(); w = te['勝'].values == 1; five = (te['まとまり'] == '5').values
te['馬場c'] = float(codes['馬場c']['良']); te['天候c'] = float(codes['天候c']['晴']); te['同馬場走'] = te['良走'].astype('float32'); te['同馬場着率'] = te['良着率'].astype('float32')
FE = [c for c in F if tr[c].nunique(dropna=True) >= 2]; log('学ぶ頭', len(tr), '予想する頭', len(te), '材料', len(FE), NN.BEST)
ms = NN.fit(tr, FE, seeds=(0, 1, 2), log=log, **NN.BEST); p1, p3 = NN.predict(ms, te); o['p1_NN'] = p1; o['p3_NN'] = p3; ll = lambda k: round(float(-np.log(np.clip(p1[w & k], 1e-9, 1)).mean()), 4)
log(Y, '年 1着の当て分け 5場', ll(five), '外の場', ll(~five)); os.makedirs(f'{store}/data/exp', exist_ok=True); o.to_csv(f'{store}/data/exp/nk_nn1_pred_{Y}.csv.gz', index=False, float_format='%.6g'); log('できた', len(o))
