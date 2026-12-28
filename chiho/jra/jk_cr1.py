"""中央競馬：CR1（検証計画「前走の最後のコーナーの読み違いを直す」）。毎朝の一覧と同じ作り（順を学ぶモデル・HGBの3着内・着差のモデル。乱数3つ）を、
今（2周するレースの最後のコーナーが2コーナーになっている）と、直し（結果のページの4コーナー）の2つで、同じ回・同じ行で作る。Y年はY−1年まで（2017年から）。
出力：STORE/jra/exp/cr1_pred_年.csv.gz（p1_・p3_・h_・mg_ の old・new と、new で学んだモデルに old の値を入れた mix、材料が変わったかの 変）。くらべは jk_cr1cmp.py。
使い方：python jk_cr1.py STORE [年…]"""
import os, sys, time, json, gc, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jfeat, jsoft, jk_rel, jk_elo
from jfeat import FEATS, CATF, KEY, EXTRA, PACE, MKT, TROUBLE, LAPF, UPF, PEDF

t0 = time.time()
store = sys.argv[1]
YEARS = [int(v) for v in sys.argv[2:]] or list(range(2021, 2027))


def log(*a):
    print(f'[{time.time() - t0:6.0f}秒]', *a, flush=True)


CH = ['終角率1', '上げ1', '上げ3']
W3 = json.load(open(f'{HERE}/jra_fix.json', encoding='utf-8'))['1着の付け直し']['木']
BIG = dict(max_leaf_nodes=63, min_samples_leaf=200, learning_rate=0.05, max_iter=2000, l2_regularization=1.0, n_iter_no_change=30)
jfeat.LAST4 = False
O = jfeat.build(f'{store}/jra/data', verbose=False, ped=False)[KEY + ['馬番'] + CH].copy(); log('今の材料', len(O))
jfeat.LAST4 = True
H = jfeat.build(f'{store}/jra/data', verbose=False, ped=True); log('直した材料', len(H))
O = O.rename(columns={c: 'o_' + c for c in CH}).drop_duplicates(KEY + ['馬番'])
n0 = len(H); H = H.merge(O, on=KEY + ['馬番'], how='left'); assert len(H) == n0
H['変'] = np.any([~((H[c] == H['o_' + c]) | (H[c].isna() & H['o_' + c].isna())) for c in CH], axis=0).astype(int)
log('材料が変わった行', int(H['変'].sum()), H.groupby('年')['変'].sum().to_dict(), {c: int((~((H[c] == H['o_' + c]) | (H[c].isna() & H['o_' + c].isna()))).sum()) for c in CH})
del O; gc.collect()
H, EF = jk_elo.add_elo(H, KEY)
H, VF = jk_elo.add_after(H, KEY); log('強さの点数', len(EF), '相手のその後', len(VF))
H = H[~H['予測'] & (H['合わない'] == 0) & (H['年'] >= 2017)].copy()
FE = [c for c in FEATS + EXTRA + PACE + TROUBLE + LAPF + UPF + PEDF if c not in MKT and c in H and H[c].notna().any()]
H, RELF = jk_rel.add_rel(H, KEY)
OUT = ['n', '勝', '3着内', '単勝オッズ', '新馬', '走数', '変']
H = H[[c for c in H.columns if c in set(FE + RELF + EF + VF + ['o_' + c for c in CH] + KEY + ['年', '着', '馬番', '差', '距離'] + OUT)]].copy(); gc.collect()


def swap(X):
    """3つの材料を今の値（間違い）に戻した表"""
    X = X.copy()
    for c in CH: X[c] = X['o_' + c]
    return X


def three(tr, tes, F):
    """HGBの3着内・着差のモデル（乱数3つ）。tes の表ごとの見込み"""
    cat = [F.index(c) for c in CATF if c in F]
    y2 = (pd.to_numeric(tr['差'], errors='coerce') / pd.to_numeric(tr['距離'], errors='coerce') * 1000).clip(0, 5); ok = y2.notna().values
    h = [[] for _ in tes]; g = [[] for _ in tes]
    for sd in (0, 1, 2):
        m = HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.1, random_state=sd, categorical_features=cat, **BIG).fit(tr[F], tr['3着内'])
        r = HistGradientBoostingRegressor(early_stopping=True, validation_fraction=0.1, random_state=sd, categorical_features=cat, **BIG).fit(tr.loc[ok, F], y2[ok])
        for i, t in enumerate(tes): h[i].append(m.predict_proba(t[F])[:, 1]); g[i].append(r.predict(t[F]))
    return [np.mean(x, axis=0) for x in h], [np.mean(x, axis=0) for x in g]


for y in YEARS:
    tr = H[H['年'] < y]; te = H[H['年'] == y]
    if not len(te): continue
    o = te[KEY + ['馬番', '年'] + OUT].copy()
    F = [c for c in FE if tr[c].notna().any()]; FF = F + [c for c in RELF if tr[c].notna().any()] + EF + VF
    for vn, a, tes in (('old', swap(tr), {'old': swap(te)}), ('new', tr, {'new': te, 'mix': swap(te)})):
        hs, gs = three(a, list(tes.values()), F); log(y, '年', vn, 'HGBの3着内・着差のモデル')
        md = jsoft.fit(a, FF, CATF, wt=(1.0, 0.5, 0.25), params=W3)
        for (k, t), h_, g_ in zip(tes.items(), hs, gs):
            o['h_' + k] = h_; o['mg_' + k] = g_; o['p1_' + k], o['p3_' + k] = jsoft.predict(md, t, FF)
            w = te['勝'].values == 1
            log(y, '年', k, '材料', len(FF), '1着の当て分け（そのまま）', round(float(-np.log(np.clip(o['p1_' + k].values[w], 1e-9, 1)).mean()), 5))
        del a, md; gc.collect()
    os.makedirs(f'{store}/jra/exp', exist_ok=True)
    o.to_csv(f'{store}/jra/exp/cr1_pred_{y}.csv.gz', index=False)
log('できた')
