"""地方：LD3（検証計画「2016年より前のレースも学ぶ」）。Y年の14場の全部の馬の見込みを、順を学ぶモデル（jsoft）で出す。
  V6a＝今の分（2017年〜Y−1年）＋昔の分（2006〜2016年）を同じ重みで、V6b＝昔の分の重みを半分で学ぶ。くらべる相手の V1 は nk_ld2_pred の p1_V1・p3_V1（同じ材料・同じ作り）。
見込みは馬場を良・天候を晴にした形。昔のデータは非公開の置き場の枝 old。出力：STORE/data/exp/nk_ld3_pred_年.csv.gz
使い方：python chiho/an/nk_ld3.py STORE 年（chiho-exp で年ごとに並べて動かす）"""
import os, sys, json, subprocess, tempfile, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen_feat as ZF, jsoft
store, Y = sys.argv[1], int(sys.argv[2]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True); old = os.environ.get('CHIHO_OLD') or '/tmp/old'
if not os.path.exists(f'{old}/race'):
    os.makedirs(old, exist_ok=True); subprocess.run(['git', '-C', store, 'fetch', '-q', '--depth', '1', 'origin', 'old'], check=True)
    a = subprocess.Popen(['git', '-C', store, 'archive', 'FETCH_HEAD'], stdout=subprocess.PIPE); subprocess.run(['tar', '-x', '-C', old], stdin=a.stdout, check=True); a.wait()
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log, old=old); F = F['順']
oy = sorted(H.loc[H['昔'] == 1, '年'].unique().tolist()); print('昔の分の年', oy, flush=True)
if oy[0] > 2006 or len(oy) < 11: raise SystemExit('昔のデータがそろっていない（2006〜2016年が要る）')
te = H[(H['年'] == Y) & (H['昔'] == 0)].copy(); td = te.copy(); td['馬場c'] = float(codes['馬場c']['良']); td['天候c'] = float(codes['天候c']['晴']); td['同馬場走'] = te['良走'].astype('float32'); td['同馬場着率'] = te['良着率'].astype('float32')
m = (H['年'] < Y) | (H['昔'] == 1); log('全部の頭', len(H), '今の分', int(((H['昔'] == 0) & m).sum()), '昔の分', int((H['昔'] == 1).sum()), '予想する頭', len(te), '材料', len(F), '昔の分の空の割合', round(float(H.loc[H['昔'] == 1, F].isna().mean().mean()), 3), '今の分', round(float(H.loc[H['昔'] == 0, F].isna().mean().mean()), 3))
tr = H.loc[m, list(dict.fromkeys(F + ['勝', '着', '年月日', '場', 'R', '馬番', '昔']))]; tr['年月日'] = np.where(tr['昔'] == 1, 'o', 'n') + tr['年月日'].astype(str); del H      # 昔の分と今の分で同じレースは無い（2016年まで／2017年から）が、念のため分ける
NF = json.load(open(f'{HERE}/nar_fix.json', encoding='utf-8')); FE = [c for c in F if tr[c].nunique(dropna=True) >= 2]; w = te['勝'].values == 1; five = (te['まとまり'] == '5').values
ll = lambda p, k: round(float(-np.log(np.clip(p[w & k], 1e-9, 1)).mean()), 4)
o = te[['まとまり'] + ZF.KEY + ['馬番', '年', 'n', '勝', '3着内', '着', '人気', '五場走数']].copy()
for nm, ow in (('V6a', 1.0), ('V6b', .5)):
    ms = jsoft.fit(tr, FE, ZF.CAT, wt=tuple(NF['重み']), params=NF['木'], rw=None if ow == 1 else np.where(tr['昔'] == 1, ow, 1.0)); p1, p3 = jsoft.predict(ms, td, FE); o[f'p1_{nm}'] = p1; o[f'p3_{nm}'] = p3
    log(Y, '年', nm, '学ぶ頭', len(tr), '木の数', [int(b.best_iteration) for b in ms], '1着の当て分け 5場', ll(p1, five), '外の場', ll(p1, ~five))
os.makedirs(f'{store}/data/exp', exist_ok=True); o.to_csv(f'{store}/data/exp/nk_ld3_pred_{Y}.csv.gz', index=False, float_format='%.6g'); log('できた', len(o))
