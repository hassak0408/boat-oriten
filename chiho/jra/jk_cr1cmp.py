"""CR1 のくらべ（検証計画「前走の最後のコーナーの読み違いを直す」）。jk_cr1.py の見込み（old＝今、new＝直し、mix＝直しで学んだモデルに今の間違った値）を、
今の一覧と同じ形（1着 ∝ 順を学ぶモデルの1着^a × HGBの3着内^b、3着内 ∝（順を学ぶモデルの3着内。中央で初めて走る馬だけ HGB）^c × exp(−f×着差)）に、本番の値のまま合わせてくらべる。
使い方：python jk_cr1cmp.py STORE"""
import sys, os, glob, json, numpy as np, pandas as pd
ST = sys.argv[1]; KEY = ['年月日', '場', 'R']; HERE = os.path.dirname(os.path.abspath(__file__))
FX = json.load(open(f'{HERE}/jra_fix.json', encoding='utf-8')); a, b, c, f = FX['1着の付け直し']['a'], FX['1着の付け直し']['b'], FX['3着内の付け直し']['c'], FX['着差のモデル']['f']
D = pd.concat([pd.read_csv(p, dtype={k: str for k in KEY}) for p in sorted(glob.glob(f'{ST}/jra/exp/cr1_pred_*.csv.gz'))], ignore_index=True)
D = D[D['n'] >= 5].sort_values(KEY + ['馬番']).reset_index(drop=True)
D = D[(D.groupby(KEY)['勝'].transform('sum') >= 1)].reset_index(drop=True)
D['g'] = D.groupby(KEY, sort=False).ngroup(); G = D['g'].values; NG = D['g'].nunique()
S = lambda v: np.bincount(G, v, NG)[G]
n3 = lambda v: np.clip(v * np.minimum(3, D['n'].values) / S(v), 1e-4, 0.97)
first = ((D['走数'] == 0) & (D['新馬'] == 0)).values
V = ['old', 'new', 'mix']
for v in V:
    hh = n3(D['h_' + v].values); p = np.clip(D['p1_' + v].values / S(D['p1_' + v].values), 1e-6, 1)
    x = np.exp(a * np.log(p) + b * np.log(hh)); D['q1_' + v] = x / S(x)
    m = D['mg_' + v].values; m = m - (S(m) / S(np.ones(len(D))))
    q = n3(np.where(first, hh, n3(D['p3_' + v].values))); D['q3_' + v] = n3(q ** c * np.exp(-f * m))
    D['r1_' + v] = D.groupby('g')['q1_' + v].rank(ascending=False, method='first'); D['r3_' + v] = D.groupby('g')['q3_' + v].rank(ascending=False, method='first')
R = D.groupby('g').agg(年月日=('年月日', 'first'), 年=('年', 'first'), 変=('変', 'max'), 変馬=('変', 'sum'))
for v in V:
    w = D['勝'].values == 1; t = D['3着内'].values == 1
    R['top_' + v] = D[w & (D['r1_' + v] == 1)].groupby('g').size().reindex(R.index).fillna(0).clip(upper=1)
    r3 = D['r3_' + v].values
    h1 = pd.Series(np.where((r3 == 1) & t, 1, 0)).groupby(G).max(); h2 = pd.Series(np.where((r3 == 2) & t, 1, 0)).groupby(G).max(); h3 = pd.Series(np.where((r3 == 3) & t, 1, 0)).groupby(G).max()
    R['wide_' + v] = ((h1 == 1) & ((h2 == 1) | (h3 == 1))).astype(float).values
    R['ll_' + v] = pd.Series(np.where(w, -np.log(np.clip(D['q1_' + v].values, 1e-6, 1)), 0)).groupby(G).sum().values / pd.Series(w.astype(float)).groupby(G).sum().values
    y = D['3着内'].values; q = D['q3_' + v].values
    R['l3_' + v] = pd.Series(-(y * np.log(q) + (1 - y) * np.log(1 - q))).groupby(G).mean().values
    R['pick_' + v] = D[D['r1_' + v] == 1].set_index('g')['馬番'].reindex(R.index).values
rng = np.random.default_rng(1228)


def cmp(X, lab, new='new', old='old'):
    dd = np.unique(X['年月日'].values, return_inverse=True)[1]; nd = dd.max() + 1; W = rng.poisson(1.0, (2000, nd)); N = np.bincount(dd, None, nd)
    out = [f'{lab}（{len(X)}レース）']
    for k, nm, sc in (('top', 'AIの1番手の1着', 100), ('wide', 'ワイド2点のどちらか', 100), ('ll', '1着の当て分け', 1), ('l3', '3着内の当て分け', 1)):
        e = (X[f'{k}_{new}'] - X[f'{k}_{old}']).values; s = (W @ np.bincount(dd, e, nd)) / (W @ N); lo, hi = np.percentile(s, [2.5, 97.5]); z = 2 if sc == 100 else 5
        out.append(f"  {nm} {X[f'{k}_{old}'].mean() * sc:.{z}f} → {X[f'{k}_{new}'].mean() * sc:.{z}f}　差 {e.mean() * sc:+.{z}f}（95%幅 {lo * sc:+.{z}f}〜{hi * sc:+.{z}f}）")
    print('\n'.join(out))


print('レース', len(R), '／関係するレース', int((R['変'] == 1).sum()), '／関係する馬', int(D['変'].sum()), '／年ごと', R[R['変'] == 1].groupby('年').size().to_dict())
Q = R[R['変'] == 1]
print('=== 判断に使う：関係するレース、直し − 今'); cmp(Q, '合わせ'); cmp(Q[Q['年'] <= 2023], 'A 2021〜23'); cmp(Q[Q['年'] >= 2024], 'B 2024〜26')
print('=== 数字だけ：直しで学んだモデルに、正しい値 − 間違った値（学び直しの揺れなし）'); cmp(Q, '合わせ', 'new', 'mix'); cmp(Q[Q['年'] <= 2023], 'A', 'new', 'mix'); cmp(Q[Q['年'] >= 2024], 'B', 'new', 'mix')
print('=== 数字だけ：全部のレース、直し − 今'); cmp(R, '合わせ')
ch = Q[Q['pick_old'] != Q['pick_new']]; print('1番手が替わったレース', len(ch), '今の1番手の1着', int(ch['top_old'].sum()), '直しの1番手の1着', int(ch['top_new'].sum()))
c2 = R[(R['変'] == 0) & (R['pick_old'] != R['pick_new'])]; print('（くらべ：関係しないレースで1番手が替わった＝学び直しの揺れ）', len(c2), '／', int((R['変'] == 0).sum()), '今', int(c2['top_old'].sum()), '直し', int(c2['top_new'].sum()))
X = D[D['変'] == 1]
for lab, Y in (('合わせ', X), ('A', X[X['年'] <= 2023]), ('B', X[X['年'] >= 2024])):
    print('関係する馬', lab, len(Y), '1着 実際', int(Y['勝'].sum()), {v: round(Y['勝'].sum() / Y['q1_' + v].sum(), 3) for v in V}, '3着内 実際', int(Y['3着内'].sum()), {v: round(Y['3着内'].sum() / Y['q3_' + v].sum(), 3) for v in V})
