"""地方：CJ2 の下ごしらえ（検証計画 CJ2）。2012〜2019年（14場。2016年までは枝 old の昔の分。中央の成績は空）で学んで2020年を予想し、中央の成績の材料に足しの候補（cj_feat の NAMES2：タイム指数・角の位置・馬体重・距離別の着差）を入れると良くなるかを見る。2021年からは使わない。
見込みを STORE/data/exp/nk_cj20_pred_組.csv.gz に置く（木なし＝nk_nn31_pred の 木。CJ＝26種類、CJ2＝37種類）。くらべるのは chiho/work/cj20_eval.py。使い方：python chiho/an/nk_cj20.py STORE 組の番号（chiho-exp で動かす。1＝CJ、2＝CJ2）"""
import os, sys, json, tempfile, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen, zen_feat as ZF, cj_feat as CJ, jsoft
store, k = sys.argv[1], int(sys.argv[2]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True); old = os.environ.get('CHIHO_OLD') or '/tmp/old'
if not os.path.exists(f'{old}/race'): zen.fetch(store, old, 'old')
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log, last='20201231', old=old); F = F['順']; H = H[(H['年'] >= 2012) & (H['年'] <= 2020)].reset_index(drop=True); log('年', sorted(H['年'].unique().tolist()), '頭', len(H)); CJ.add(H, f'{store}/jra/data', [f'{store}/data_all'], log=log, ext=True)
tr, te = H[H['年'] < 2020].reset_index(drop=True), H[H['年'] == 2020].copy(); del H; o = te[['まとまり'] + ZF.KEY + ['馬番', 'n', '勝', '3着内', '着', '来かた', '戦目']].copy(); w = te['勝'].values == 1; ll = lambda p: round(float(-np.log(np.clip(p[w], 1e-9, 1)).mean()), 4)
te['馬場c'] = float(codes['馬場c']['良']); te['天候c'] = float(codes['天候c']['晴']); te['同馬場走'] = te['良走'].astype('float32'); te['同馬場着率'] = te['良着率'].astype('float32'); NF = json.load(open(f'{HERE}/nar_fix.json', encoding='utf-8')); os.makedirs(f'{store}/data/exp', exist_ok=True)
nm, X = (('CJ', F + CJ.NAMES), ('CJ2', F + CJ.NAMES + CJ.NAMES2))[k - 1]; FE = [c for c in X if tr[c].nunique(dropna=True) >= 2]; log(nm, '学ぶ頭', len(tr), '予想する頭', len(te), '材料', len(FE))
for t, wt in (('木', tuple(NF['重み'])), ('W5木', tuple(NF['重み（3着内）']['値']))):
    ms = jsoft.fit(tr, FE, ZF.CAT, wt=wt, params=NF['木'], log=log); o[f'p1_{t}{nm}'], o[f'p3_{t}{nm}'] = jsoft.predict(ms, te, FE); log(t, nm, '1着の当て分け', ll(o[f'p1_{t}{nm}'].values)); o.to_csv(f'{store}/data/exp/nk_cj20_pred_{k}.csv.gz', index=False, float_format='%.6g')
    g = pd.Series(np.mean([b.feature_importance('gain') for b in ms], axis=0), index=FE); c = [x for x in CJ.NAMES + CJ.NAMES2 if x in g]; log('効いた割合（中央の成績の分）', round(float(g[c].sum() / g.sum() * 100), 2), '％', (g / g.sum() * 100)[c].sort_values(ascending=False).round(2).head(12).to_dict())
