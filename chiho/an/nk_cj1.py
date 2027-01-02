"""地方：CJ1（検証計画「中央での成績を地方のAIにつなぐ」）。Y年の14場の全部の馬の見込みを、順を学ぶ木のモデル（jsoft。作り・着の重み・学ぶ範囲は本番と同じ）の材料に、中央での成績（cj_feat.py の26種類）を足して出す。
  V1c（p1_V1c・p3_V1c）＝今の分（2017年〜Y−1年）で学ぶ（5場用。くらべる相手は nk_ld2_pred の V1）。V6c（p1_V6c・p3_V6c）＝昔の分（枝 old。重み半分。中央の成績は空）も足して学ぶ（外の場用。くらべる相手は nk_ld3_pred の V6b）。乱数3つ。
見込みは馬場を良・天候を晴にした形。出力：STORE/data/exp/nk_cj1_pred_年.csv.gz（中_走 の有り無しも）
使い方：python chiho/an/nk_cj1.py STORE 年（chiho-exp で年ごとに並べて動かす）"""
import os, sys, json, glob, tempfile, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen, zen_feat as ZF, cj_feat as CJ, jsoft
store, Y = sys.argv[1], int(sys.argv[2]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True); old = os.environ.get('CHIHO_OLD') or '/tmp/old'
if not os.path.exists(f'{old}/race'): zen.fetch(store, old, 'old')
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log, old=old); F = F['順']; oy = sorted(H.loc[H['昔'] == 1, '年'].unique().tolist()); log('昔の分の年', oy, '頭', int((H['昔'] == 1).sum()))
if oy[0] > 2006 or len(oy) < 11: raise SystemExit('昔のデータがそろっていない（2006〜2016年が要る）')
H = H[(H['年'] <= Y) | (H['昔'] == 1)].reset_index(drop=True); CJ.add(H, f'{store}/jra/data', [f'{store}/data_all'], log=log); F = F + CJ.NAMES
te = H[(H['年'] == Y) & (H['昔'] == 0)].copy(); tr = H[(H['年'] < Y) | (H['昔'] == 1)]; tr = tr[list(dict.fromkeys(F + ['勝', '着', '年月日', '場', 'R', '馬番', '昔']))].reset_index(drop=True); del H
o = te[['まとまり'] + ZF.KEY + ['馬番', '年', '来かた', '戦目', '中_走', '中_間']].copy(); w = te['勝'].values == 1; five = (te['まとまり'] == '5').values; ll = lambda p, k: round(float(-np.log(np.clip(p[w & k], 1e-9, 1)).mean()), 4); os.makedirs(f'{store}/data/exp', exist_ok=True)
te['馬場c'] = float(codes['馬場c']['良']); te['天候c'] = float(codes['天候c']['晴']); te['同馬場走'] = te['良走'].astype('float32'); te['同馬場着率'] = te['良着率'].astype('float32'); NF = json.load(open(f'{HERE}/nar_fix.json', encoding='utf-8'))
for nm, X in (('V1c', tr[tr['昔'] == 0].reset_index(drop=True)), ('V6c', tr)):
    FE = [c for c in F if X[c].nunique(dropna=True) >= 2]; log(nm, '学ぶ頭', len(X), '予想する頭', len(te), '材料', len(FE))
    ms = jsoft.fit(X, FE, ZF.CAT, wt=tuple(NF['重み']), params=NF['木'], log=log, rw=np.where(X['昔'] == 1, .5, 1.0) if nm == 'V6c' else None); o[f'p1_{nm}'], o[f'p3_{nm}'] = jsoft.predict(ms, te, FE); log(Y, '年', nm, '1着の当て分け 5場', ll(o[f'p1_{nm}'].values, five), '外の場', ll(o[f'p1_{nm}'].values, ~five)); o.to_csv(f'{store}/data/exp/nk_cj1_pred_{Y}.csv.gz', index=False, float_format='%.6g')
    g = pd.Series(np.mean([b.feature_importance('gain') for b in ms], axis=0), index=FE); log(nm, '効いた割合（中央の成績の分）', round(float(g[CJ.NAMES].sum() / g.sum() * 100), 2), '％', (g / g.sum() * 100)[CJ.NAMES].sort_values(ascending=False).round(2).head(8).to_dict())
log('できた', len(o))
