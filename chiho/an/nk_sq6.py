"""地方：SQ1 の6年分（検証計画 SQ1）。過去の走りを1つずつ読む NN（zen_nn4.BEST。2020年だけで選んだ作り）で、Y年の14場の全部の馬の見込みを出す。材料は本番に入れる形（順を学ぶモデルの材料＋中央での成績 CJ1）、走りの並びは地方の全部の場と中央の平地を1本につないだ物（seq_runs.py）。乱数3つ。
  部分3（14場とも。決めごとに使う）：SQw＝今の分（2017年〜Y−1年）だけで学ぶ。名前も覚える・読む部分2倍（2020年の下見で選んだ作り）。部分2：SQn＝同じで名前なし（先に動かした分。下見で選ばれなかったので決めごとには使わない）。部分1（あとで 5場だけ試す足し）：SQo＝昔の分（枝 old）も重み半分で学ぶ
出力：STORE/data/exp/nk_sq6p部分_pred_年.csv.gz（p1_SQo・p3_SQo／p1_SQn・p3_SQn／p1_SQw・p3_SQw）。使い方：python chiho/an/nk_sq6.py STORE 年 部分（chiho-exp で並べて動かす）"""
import os, sys, subprocess, tempfile, time
import numpy as np, pandas as pd
try: import jax      # noqa: F401
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen, zen_feat as ZF, zen_nn3 as N3, zen_nn4 as N4, cj_feat as CJ, seq_runs as SR
store, Y, PT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True); nm = {1: 'SQo', 2: 'SQn', 3: 'SQw'}[PT]; BEST = dict(N4.BEST, ents=(), ewd=None) if PT == 2 else dict(N4.BEST); old = os.environ.get('CHIHO_OLD') or '/tmp/old'
if not os.path.exists(f'{old}/race'): zen.fetch(store, old, 'old')      # 部分2でも、2017年ごろの行の前の走り（2016年より前）を読むために使う
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log, old=old if PT == 1 else None); F = F['順']
if PT == 1:
    oy = sorted(H.loc[H['昔'] == 1, '年'].unique().tolist())
    if oy[0] > 2006 or len(oy) < 11: raise SystemExit('昔のデータがそろっていない（2006〜2016年が要る）')
H = H[(H['年'] <= Y) | (H['昔'] == 1)].reset_index(drop=True); CJ.add(H, f'{store}/jra/data', [f'{store}/data_all'], log=log); F = F + CJ.NAMES
if BEST['ents']: log('名前の付かない行', N3.add_names(H, [old, f'{store}/data_all']))
T, sq = SR.build([SR.nar([old, f'{store}/data_all'], last=f'{Y}1231', log=log), SR.jra(f'{store}/jra/data', f'{store}/jra/ses', years=list(range(2000, Y + 1)), log=log)], K=N4.BEST['K'], log=log); H['行'] = SR.rows(T, H['競馬場'], H['競走年月日'], H['レース番号'], H['馬番']); del T
te = H[(H['年'] == Y) & (H['昔'] == 0)].copy(); tr = H[(H['年'] < Y) | (H['昔'] == 1)].reset_index(drop=True); del H; o = te[['まとまり'] + ZF.KEY + ['馬番', '年']].copy(); w = te['勝'].values == 1; five = (te['まとまり'] == '5').values; ll = lambda p, k: round(float(-np.log(np.clip(p[w & k], 1e-9, 1)).mean()), 4); os.makedirs(f'{store}/data/exp', exist_ok=True)
te['馬場c'] = float(codes['馬場c']['良']); te['天候c'] = float(codes['天候c']['晴']); te['同馬場走'] = te['良走'].astype('float32'); te['同馬場着率'] = te['良着率'].astype('float32'); sq['B']['gi'][te['行'].values] = 0; FE = [c for c in F if tr[c].nunique(dropna=True) >= 2]; log(nm, '学ぶ頭', len(tr), '予想する頭', len(te), '材料', len(FE), BEST)
r = N4.predict(N4.fit(tr, FE, sq, seeds=(0, 1, 2), log=log, rw=np.where(tr['昔'] == 1, .5, 1.0) if PT == 1 else None, **BEST), te, sq); o[f'p1_{nm}'], o[f'p3_{nm}'] = r; log(Y, '年', nm, '1着の当て分け 5場', ll(r[0], five), '外の場', ll(r[0], ~five)); o.to_csv(f'{store}/data/exp/nk_sq6p{PT}_pred_{Y}.csv.gz', index=False, float_format='%.6g'); log('できた', len(o))
