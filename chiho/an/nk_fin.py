"""地方：全部入れた形の6年分の見込み（検証計画 CJ1 の最後の確かめ）。Y年の14場の全部の馬の見込みを、中央での成績（cj_feat.py）も材料に入れて出す。1着の元の順の木（中央の成績入り）は nk_cj1_pred の V1c・V6c を使う。
  部分1（5場用）：V1f＝3着内用の重みの木（今の分）、NAof＝名前も覚える NN（昔の分も重み半分）。部分2（外の場用）：V6f＝3着内用の重みの木（昔の分も重み半分）、NAnf＝名前も覚える NN（今の分）
出力：STORE/data/exp/nk_fin部分_pred_年.csv.gz（p1_◯・p3_◯）。使い方：python chiho/an/nk_fin.py STORE 年 部分（chiho-exp で並べて動かす）"""
import os, sys, json, subprocess, tempfile, time
import numpy as np, pandas as pd
try: import jax      # noqa: F401
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen, zen_feat as ZF, zen_nn3 as N3, cj_feat as CJ, jsoft
store, Y, PT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True); old = os.environ.get('CHIHO_OLD') or '/tmp/old'
if not os.path.exists(f'{old}/race'): zen.fetch(store, old, 'old')
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log, old=old); F = F['順']; oy = sorted(H.loc[H['昔'] == 1, '年'].unique().tolist()); log('昔の分の年', oy, '頭', int((H['昔'] == 1).sum()))
if oy[0] > 2006 or len(oy) < 11: raise SystemExit('昔のデータがそろっていない（2006〜2016年が要る）')
H = H[(H['年'] <= Y) | (H['昔'] == 1)].reset_index(drop=True); CJ.add(H, f'{store}/jra/data', [f'{store}/data_all'], log=log); F = F + CJ.NAMES; log('名前の付かない行', N3.add_names(H, [old, f'{store}/data_all'])); nm_ = [c for c in H if c.startswith('名_')]
te = H[(H['年'] == Y) & (H['昔'] == 0)].copy(); tr = H[(H['年'] < Y) | (H['昔'] == 1)]; tr = tr[list(dict.fromkeys(F + nm_ + ['勝', '着', '年月日', '場', 'R', '馬番', '昔', '差', '距離']))].reset_index(drop=True); del H
o = te[['まとまり'] + ZF.KEY + ['馬番', '年']].copy(); w = te['勝'].values == 1; five = (te['まとまり'] == '5').values; ll = lambda p, k: round(float(-np.log(np.clip(p[w & k], 1e-9, 1)).mean()), 4); os.makedirs(f'{store}/data/exp', exist_ok=True); NF = json.load(open(f'{HERE}/nar_fix.json', encoding='utf-8'))
te['馬場c'] = float(codes['馬場c']['良']); te['天候c'] = float(codes['天候c']['晴']); te['同馬場走'] = te['良走'].astype('float32'); te['同馬場着率'] = te['良着率'].astype('float32')
for nm, kind, all_ in ((('V1f', '木', 0), ('NAof', '名前', 1)) if PT == 1 else (('V6f', '木', 1), ('NAnf', '名前', 0))):
    X = tr if all_ else tr[tr['昔'] == 0].reset_index(drop=True); FE = [c for c in F if X[c].nunique(dropna=True) >= 2]; rw = np.where(X['昔'] == 1, .5, 1.0) if all_ else None; log(nm, '学ぶ頭', len(X), '予想する頭', len(te), '材料', len(FE))
    if kind == '木': r = jsoft.predict(jsoft.fit(X, FE, ZF.CAT, wt=tuple(NF['重み（3着内）']['値']), own=NF['重み（3着内）']['止め方も'], params=NF['木'], log=log, rw=rw), te, FE)
    else: r = N3.predict(N3.fit(X, FE, seeds=(0, 1, 2), log=log, rw=rw, **N3.BEST), te)
    o[f'p1_{nm}'], o[f'p3_{nm}'] = r; log(Y, '年', nm, '1着の当て分け 5場', ll(r[0], five), '外の場', ll(r[0], ~five)); o.to_csv(f'{store}/data/exp/nk_fin{PT}_pred_{Y}.csv.gz', index=False, float_format='%.6g')
log('できた', len(o))
