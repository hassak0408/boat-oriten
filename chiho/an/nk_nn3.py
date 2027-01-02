"""地方：NN3（検証計画「名前を覚え、相手どうしを見合わせるニューラルネット」）。Y年の14場の全部の馬の見込みを、zen_nn3.py の BEST（2020年だけで選んだ作り）で2通り出す。
  NAn（p1_NAn・p3_NAn）＝今の分（2017年〜Y−1年）で学ぶ（外の場用）。NAo（p1_NAo・p3_NAo）＝昔の分（枝 old。2006〜2016年、重み半分）も足して学ぶ（5場用）。どちらも乱数3つ。p3_◯＝1着の見込みから作った3着内（NN3 の答え合わせ用）、p3_◯2＝3着内用の2つ目の出口から（T3 の答え合わせ用）。
見込みは馬場を良・天候を晴にした形。出力：STORE/data/exp/nk_nn3_pred_年.csv.gz
使い方：python chiho/an/nk_nn3.py STORE 年（chiho-exp で年ごとに並べて動かす）"""
import os, sys, subprocess, tempfile, time
import numpy as np, pandas as pd
try: import jax      # noqa: F401
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen, zen_feat as ZF, zen_nn3 as N3
store, Y = sys.argv[1], int(sys.argv[2]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True); old = os.environ.get('CHIHO_OLD') or '/tmp/old'
if not os.path.exists(f'{old}/race'): zen.fetch(store, old, 'old')
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log, old=old); F = F['順']; oy = sorted(H.loc[H['昔'] == 1, '年'].unique().tolist()); log('昔の分の年', oy, '頭', int((H['昔'] == 1).sum()))
if oy[0] > 2006 or len(oy) < 11: raise SystemExit('昔のデータがそろっていない（2006〜2016年が要る）')
H = H[(H['年'] <= Y) | (H['昔'] == 1)].reset_index(drop=True); log('名前の付かない行', N3.add_names(H, [old, f'{store}/data_all'])); nm_ = [c for c in H if c.startswith('名_')]
te = H[(H['年'] == Y) & (H['昔'] == 0)].copy(); tr = H[(H['年'] < Y) | (H['昔'] == 1)]; tr = tr[list(dict.fromkeys(F + nm_ + ['勝', '着', '年月日', '場', 'R', '馬番', '昔']))].reset_index(drop=True); del H
o = te[['まとまり'] + ZF.KEY + ['馬番', '年']].copy(); w = te['勝'].values == 1; five = (te['まとまり'] == '5').values; ll = lambda p, k: round(float(-np.log(np.clip(p[w & k], 1e-9, 1)).mean()), 4); os.makedirs(f'{store}/data/exp', exist_ok=True)
te['馬場c'] = float(codes['馬場c']['良']); te['天候c'] = float(codes['天候c']['晴']); te['同馬場走'] = te['良走'].astype('float32'); te['同馬場着率'] = te['良着率'].astype('float32')
for nm, X in (('NAn', tr[tr['昔'] == 0].reset_index(drop=True)), ('NAo', tr)):
    FE = [c for c in F if X[c].nunique(dropna=True) >= 2]; log(nm, '学ぶ頭', len(X), '予想する頭', len(te), '材料', len(FE), N3.BEST)
    ms = N3.fit(X, FE, seeds=(0, 1, 2), log=log, rw=np.where(X['昔'] == 1, .5, 1.0), **N3.BEST); p1, p3, pa = N3.predict(ms, te, True); o[f'p1_{nm}'] = p1; o[f'p3_{nm}'] = pa; o[f'p3_{nm}2'] = p3; log(Y, '年', nm, '1着の当て分け 5場', ll(p1, five), '外の場', ll(p1, ~five)); o.to_csv(f'{store}/data/exp/nk_nn3_pred_{Y}.csv.gz', index=False, float_format='%.6g')
log('できた', len(o))
