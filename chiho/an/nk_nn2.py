"""地方：NN2（検証計画「ニューラルネットも昔のレースを学ぶ・乱数を増やす」）。Y年の14場の全部の馬の見込みを、ニューラルネット（zen_nn.py の BEST）で2通り出す。
  V8a（p1_NNo・p3_NNo）＝今の分（2017年〜Y−1年）＋昔の分（枝 old。2006〜2016年、重み半分）で学ぶ、乱数3つ。
  V8b の足し分（p1_NNs・p3_NNs）＝今の分だけ、乱数 3・4・5（nk_nn1_pred の 0・1・2 と平均して6つにする）。
見込みは馬場を良・天候を晴にした形。出力：STORE/data/exp/nk_nn2_pred_年.csv.gz
使い方：python chiho/an/nk_nn2.py STORE 年（chiho-exp で年ごとに並べて動かす）"""
import os, sys, subprocess, tempfile, time
import numpy as np, pandas as pd
try: import jax      # noqa: F401
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen_feat as ZF, zen_nn as NN
store, Y = sys.argv[1], int(sys.argv[2]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True); old = os.environ.get('CHIHO_OLD') or '/tmp/old'
if not os.path.exists(f'{old}/race'):
    os.makedirs(old, exist_ok=True); subprocess.run(['git', '-C', store, 'fetch', '-q', '--depth', '1', 'origin', 'old'], check=True)
    a = subprocess.Popen(['git', '-C', store, 'archive', 'FETCH_HEAD'], stdout=subprocess.PIPE); subprocess.run(['tar', '-x', '-C', old], stdin=a.stdout, check=True); a.wait()
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log, old=old); F = F['順']; oy = sorted(H.loc[H['昔'] == 1, '年'].unique().tolist()); log('昔の分の年', oy, '頭', int((H['昔'] == 1).sum()))
if oy[0] > 2006 or len(oy) < 11: raise SystemExit('昔のデータがそろっていない（2006〜2016年が要る）')
te = H[(H['年'] == Y) & (H['昔'] == 0)].copy(); tr = H[(H['年'] < Y) | (H['昔'] == 1)]; tr = tr[list(dict.fromkeys(F + ['勝', '着', '年月日', '場', 'R', '馬番', '昔']))].reset_index(drop=True); del H
o = te[['まとまり'] + ZF.KEY + ['馬番', '年']].copy(); w = te['勝'].values == 1; five = (te['まとまり'] == '5').values; ll = lambda p, k: round(float(-np.log(np.clip(p[w & k], 1e-9, 1)).mean()), 4)
te['馬場c'] = float(codes['馬場c']['良']); te['天候c'] = float(codes['天候c']['晴']); te['同馬場走'] = te['良走'].astype('float32'); te['同馬場着率'] = te['良着率'].astype('float32')
for nm, sd, X in (('NNs', (3, 4, 5), tr[tr['昔'] == 0]), ('NNo', (0, 1, 2), tr)):
    FE = [c for c in F if X[c].nunique(dropna=True) >= 2]; log(nm, '学ぶ頭', len(X), '予想する頭', len(te), '材料', len(FE), NN.BEST)
    ms = NN.fit(X, FE, seeds=sd, log=log, rw=np.where(X['昔'] == 1, .5, 1.0), **NN.BEST); p1, p3 = NN.predict(ms, te); o[f'p1_{nm}'] = p1; o[f'p3_{nm}'] = p3; log(Y, '年', nm, '1着の当て分け 5場', ll(p1, five), '外の場', ll(p1, ~five))
os.makedirs(f'{store}/data/exp', exist_ok=True); o.to_csv(f'{store}/data/exp/nk_nn2_pred_{Y}.csv.gz', index=False, float_format='%.6g'); log('できた', len(o))
