"""中央：AM1（検証計画「中央：朝の条件で数え直す」）。これまでの6年分（cr1・nt1・sq1）は、予想する行にその日の本当の馬場・天候が入っていた。毎朝の一覧は「良・晴」とみなして予想するので、同じ条件で作り直す。
毎朝と同じ部分（順の木・HGBの3着内・着差・3着内用の木・NN・名前の NN・地方の走りも入れて読む NN）を、Y年はY−1年まで（2017年から）・乱数3つで1回だけ学び、予想だけ替える：
  （印なし）本当の馬場・天候 ／ a＝良・晴に替える（今の朝の作り） ／ x＝NN 3つを馬場・天候の材料なしで学び直す（木と HGB は a と同じ）
使い方：python chiho/jra/jk_am1.py STORE 年（2021〜2026。exp-many で並べて動かす）→ STORE/jra/exp/am1_pred_年.csv.gz"""
import os, sys, time, json, subprocess, gc, numpy as np, pandas as pd
try: import jax      # noqa: F401
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'an')); sys.path.insert(0, HERE)
import jfeat, jsoft, jk_rel, jk_elo, jnn, zen_nn as N1, zen_nn3 as N3, zen_nn4 as N4, seq_runs as SR
from jfeat import FEATS, CATF, KEY, EXTRA, PACE, MKT, TROUBLE, LAPF, UPF, PEDF
N1.CAT = list(CATF); N3.ENT = jnn.ENT; store, Y = sys.argv[1], int(sys.argv[2]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True); root = f'{store}/jra'
FX = json.load(open(f'{HERE}/jra_fix.json', encoding='utf-8')); W3 = FX['1着の付け直し']['木']; W = json.load(open(f'{HERE}/../an/nar_fix.json', encoding='utf-8'))['重み（3着内）']; EP = FX['NNの回数']; C = FX['走りを読むNN']; GT = ['馬場c', '天候c']; BIG = dict(max_leaf_nodes=63, min_samples_leaf=200, learning_rate=0.05, max_iter=2000, l2_regularization=1.0, n_iter_no_change=30)
H = jfeat.build(f'{root}/data', verbose=False, ped=True); H, EF = jk_elo.add_elo(H, KEY); H, VF = jk_elo.add_after(H, KEY); H = H[~H['予測'] & (H['合わない'] == 0) & (H['年'] >= 2017) & (H['年'] <= Y)].copy(); FE = [c for c in FEATS + EXTRA + PACE + TROUBLE + LAPF + UPF + PEDF if c not in MKT and c in H and H[c].notna().any()]; H, RELF = jk_rel.add_rel(H, KEY); H = jnn.names(H, root); O = ['n', '勝', '3着内', '着', '新馬', '走数', '単勝オッズ']
H = H[[c for c in H.columns if c in set(FE + RELF + EF + VF + KEY + ['年', '馬番', '差', '距離'] + jnn.COLS + O)]].reset_index(drop=True); tr = H[H['年'] < Y].reset_index(drop=True); te = H[H['年'] == Y].copy(); del H; gc.collect(); F = [c for c in FE if tr[c].notna().any()]; FF = F + [c for c in RELF if tr[c].notna().any()] + EF + VF; FX2 = [c for c in FF if c not in GT]
ta = te.copy(); ta['馬場c'] = float(jfeat.CATS['馬場c']['良']); ta['天候c'] = float(jfeat.CATS['天候c']['晴']); w = te['勝'].values == 1; o = te[KEY + ['馬番', '年'] + O].copy(); log('学ぶ頭', len(tr), 'レース', tr.groupby(KEY).ngroups, '予想する頭', len(te), '良・晴でない行', round(float(((te['馬場c'] != 0) | (te['天候c'] != 0)).mean()), 3), '良でない行', round(float((te['馬場c'] != 0).mean()), 3), '材料', len(FF), C)
ll = lambda p: round(float(-np.log(np.clip(p[w], 1e-9, 1)).mean()), 5); os.makedirs(f'{root}/exp', exist_ok=True)


def put(nm, p): o[f'p1_{nm}'], o[f'p3_{nm}'] = p[0], p[1]; log(Y, '年', nm, '1着の当て分け（そのまま）', ll(o[f'p1_{nm}'].values)); o.to_csv(f'{root}/exp/am1_pred_{Y}.csv.gz', index=False, float_format='%.6g')


cat = [F.index(c) for c in CATF if c in F]; y2 = (pd.to_numeric(tr['差'], errors='coerce') / pd.to_numeric(tr['距離'], errors='coerce') * 1000).clip(0, 5); ok = y2.notna().values; h = [[], []]; g = [[], []]
for sd in (0, 1, 2):
    m = HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.1, random_state=sd, categorical_features=cat, **BIG).fit(tr[F], tr['3着内']); r = HistGradientBoostingRegressor(early_stopping=True, validation_fraction=0.1, random_state=sd, categorical_features=cat, **BIG).fit(tr.loc[ok, F], y2[ok])
    for i, t in enumerate((te, ta)): h[i].append(m.predict_proba(t[F])[:, 1]); g[i].append(r.predict(t[F]))
for i, s in enumerate(('', 'a')): o['h_' + (s or 'r')] = np.mean(h[i], axis=0); o['mg_' + (s or 'r')] = np.mean(g[i], axis=0)
log('HGB の3着内・着差'); del m, r; gc.collect()
for nm, k in (('木', dict(wt=(1., .5, .25))), ('W', dict(wt=tuple(W['値']), own=bool(W['止め方も'])))):
    m = jsoft.fit(tr, FF, CATF, params=W3, **k); put(nm + 'r', jsoft.predict(m, te, FF)); put(nm + 'a', jsoft.predict(m, ta, FF)); del m; gc.collect()
B = {**N1.BEST, 'two': N3.BEST['two']}; NM = dict(ents=tuple(N3.ENT), ewd=N3.BEST['ewd'])
for nm, c in (('NN', {}), ('NA', NM)):
    m = N3.fit(tr, FF, seeds=(0, 1, 2), **{**B, **c, 'epochs': EP}); put(nm + 'r', N3.predict(m, te)); put(nm + 'a', N3.predict(m, ta)); m = N3.fit(tr, FX2, seeds=(0, 1, 2), **{**B, **c, 'epochs': EP}); put(nm + 'x', N3.predict(m, ta)); del m; gc.collect()
T, sq = SR.build([SR.nar([f'{store}/data_all'], last=f'{Y}1231', log=log), SR.jra(f'{root}/data', f'{root}/ses', years=list(range(2016, Y + 1)), log=log)], K=C['K'], pop=False, log=log)
for X in (tr, te, ta): X['行'] = SR.rows(T, '中央' + X['場'].astype(str), X['年月日'], X['R'], X['馬番'])
B = {**B, **(NM if C['名前'] else {}), 'epochs': C['回数'], 'K': C['K'], 'rh': tuple(C['rh'])}; gi = sq['B']['gi'].copy(); s0 = {**sq, 'B': {**sq['B'], 'gi': np.zeros_like(gi)}}; m = N4.fit(tr, FF, sq, seeds=(0, 1, 2), log=log, **B); put('SQMr', N4.predict(m, te, sq)); g2 = gi.copy(); g2[te['行'].values] = 0; put('SQMa', N4.predict(m, ta, {**sq, 'B': {**sq['B'], 'gi': g2}})); put('SQMx', N4.predict(N4.fit(tr, FX2, s0, seeds=(0, 1, 2), log=log, **B), ta, s0)); log('できた', len(o))
