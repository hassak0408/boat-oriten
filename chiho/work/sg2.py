# SG2：中央の出遅れ癖（hdump の発走不利5＝前の5走で注記に発走の不利が書かれた回数）が AI の外に残っているか（検証計画 SG2。決めごとは数える前に書いた：39cbf80）
import glob, numpy as np, pandas as pd
from scipy.optimize import minimize
src = open('hc1.py', encoding='utf-8').read(); exec(src[:src.index('def tab(')])
HD = pd.concat([pd.read_csv(f, dtype={'年月日': str, '場': str, 'R': str}, usecols=['年月日', '場', 'R', '馬番', '発走不利5', '不利発走']) for f in sorted(glob.glob(f'{ST}/jra/exp/hdump_*.csv.gz'))], ignore_index=True)
HD['日'] = HD['年月日'].str.replace('-', '').str[:8]; HD = HD.drop(columns=['年月日']).drop_duplicates(['日', '場', 'R', '馬番'])
D['馬番'] = pd.to_numeric(D['馬番']); HD['馬番'] = pd.to_numeric(HD['馬番']); n0 = len(D)
D2 = D.merge(HD, on=['日', '場', 'R', '馬番'], how='left'); assert len(D2) == n0
k5 = D2['発走不利5'].fillna(0).to_numpy(); lab = np.where(k5 >= 2, '2回以上', np.where(k5 >= 1, '1回', '0回'))
print('区分', pd.Series(lab).value_counts().to_dict())
print('その走りで発走の不利：', {c: round(float(D2.loc[lab == c, '不利発走'].mean() * 100), 1) for c in ('2回以上', '1回', '0回')})
def ci(d, den, msk):
    du, ix = np.unique(day[msk], return_inverse=True); A_ = np.bincount(ix, d[msk], len(du)); B_ = np.bincount(ix, den[msk], len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ A_) / (W @ B_)
    return A_.sum() / B_.sum(), np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)
L1 = lambda q: -np.log(np.clip(q, 1e-12, 1)) * y1
X = np.column_stack([(lab == '2回以上'), (lab == '1回')]).astype(float)
def fit1(m):
    gm = G[m]; u, gi = np.unique(gm, return_inverse=True); n = len(u); Xm = X[m]; lp = np.log(P1[m]); ym = y1[m]
    def f(t):
        z = lp + Xm @ t; z = z - pd.Series(z).groupby(gi).transform('max').to_numpy(); e = np.exp(z); q = e / np.bincount(gi, e, n)[gi]
        return -np.log(q[ym == 1]).sum() / n + 1e-4 * (t ** 2).sum(), (Xm.T @ (q - ym)) / n + 2e-4 * t
    return minimize(f, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B').x
res = []
for tr, te in (('A', 'B'), ('B', 'A')):
    t = fit1(per == tr); q = P1 * np.exp(X @ t); q = q / gs(q); r = ci(L1(q) - L1(P1), y1, per == te); res.append(r)
    print(f'{tr}で学んで{te}：1着の当て分けの差 {r[0]:+.5f}（{r[1]:+.5f}〜{r[2]:+.5f}）・値 2回以上 {t[0]:+.3f}・1回 {t[1]:+.3f}')
print('判断：', 'AIの外に残っている' if all(r[0] < 0 and r[2] < 0 for r in res) else '入れない（AIの外には残っていない）')
for c in ('2回以上', '1回', '0回'):
    m = lab == c
    print(f'  {c}：{int(m.sum()):,}頭  1着 実際÷見込み A {y1[m & (per == "A")].sum() / P1[m & (per == "A")].sum():.2f}・B {y1[m & (per == "B")].sum() / P1[m & (per == "B")].sum():.2f}  3着内 A {y3[m & (per == "A")].sum() / P3[m & (per == "A")].sum():.2f}・B {y3[m & (per == "B")].sum() / P3[m & (per == "B")].sum():.2f}')
