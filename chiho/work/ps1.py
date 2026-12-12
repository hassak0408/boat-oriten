# PS1：中央の流れ（シナリオ）別に、上がる馬・下がる馬を出せるか（検証計画 PS1。決めごとは数える前に書いた：9683a92）
import glob, numpy as np, pandas as pd
from scipy.optimize import minimize
src = open('hc1.py', encoding='utf-8').read(); exec(src[:src.index('def tab(')])
HD = pd.concat([pd.read_csv(f, dtype={'年月日': str, '場': str, 'R': str}, usecols=['年月日', '場', 'R', '馬番', '芝ダ', '距離', 'ペース比', '先行率5', '先頭率5']) for f in sorted(glob.glob(f'{ST}/jra/exp/hdump_*.csv.gz'))], ignore_index=True)
HD['日'] = HD['年月日'].str.replace('-', '').str[:8]; HD = HD.drop(columns=['年月日']).drop_duplicates(['日', '場', 'R', '馬番'])
HD = HD.rename(columns={'芝ダ': '芝ダh'})
D['馬番'] = pd.to_numeric(D['馬番']); HD['馬番'] = pd.to_numeric(HD['馬番'])
n0 = len(D); D2 = D.merge(HD, on=['日', '場', 'R', '馬番'], how='left'); assert len(D2) == n0
pr = D2['ペース比'].to_numpy(); print('ペース比が無い行', int(np.isnan(pr).sum()), '／', n0)
dist = pd.to_numeric(D2['距離'], errors='coerce'); band = np.select([dist <= 1400, dist <= 1800], ['〜1400', '1401〜1800'], '1801〜')
grp = D2['芝ダh'].astype(str) + '・' + band
q1 = pd.Series(pr).groupby(grp).transform(lambda v: v.quantile(.25)).to_numpy(); q3_ = pd.Series(pr).groupby(grp).transform(lambda v: v.quantile(.75)).to_numpy()
sc = np.where(np.isnan(pr), '無い', np.where(pr <= q1, '速い', np.where(pr >= q3_, '遅い', 'ふつう')))
print('流れ（レース）', pd.Series(sc).groupby(G).first().value_counts().to_dict())
s1 = np.nan_to_num(D2['先行率5'].to_numpy()); s2 = np.nan_to_num(D2['先頭率5'].to_numpy()); miss = np.isnan(D2['先行率5'].to_numpy()).astype(float)
SC = ['速い', 'ふつう', '遅い']; names = [f'{s}・{v}' for s in SC for v in ('先行率5', '先頭率5', '無い')]
X = np.column_stack([(sc == s) * v for s in SC for v in (s1, s2, miss)]).astype(float)
def fit1(m):
    gm = G[m]; u, gi = np.unique(gm, return_inverse=True); n = len(u); Xm = X[m]; lp = np.log(P1[m]); ym = y1[m]
    def f(t):
        z = lp + Xm @ t; z = z - pd.Series(z).groupby(gi).transform('max').to_numpy(); e = np.exp(z); q = e / np.bincount(gi, e, n)[gi]
        return -np.log(q[ym == 1]).sum() / n + 1e-5 * (t ** 2).sum(), (Xm.T @ (q - ym)) / n + 2e-5 * t
    return minimize(f, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B').x
def ci(d, den, msk):
    du, ix = np.unique(day[msk], return_inverse=True); A_ = np.bincount(ix, d[msk], len(du)); B_ = np.bincount(ix, den[msk], len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ A_) / (W @ B_)
    return A_.sum() / B_.sum(), np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)
L1 = lambda q: -np.log(np.clip(q, 1e-12, 1)) * y1
res = []; TT = {}
ok_rows = sc != '無い'
for tr, te in (('A', 'B'), ('B', 'A')):
    t = fit1((per == tr) & ok_rows); TT[tr] = t
    q = P1 * np.exp(X @ t); q = q / gs(q); me = (per == te) & ok_rows
    r = ci(L1(q) - L1(P1), y1, me); res.append(r)
    top = lambda v: pd.DataFrame({'g': G[me], 'v': v[me], 'y': y1[me]}).sort_values('v').groupby('g').tail(1)['y'].mean() * 100
    print(f'{tr}で学んで{te}：流れを知ったときの1着の当て分けの差 {r[0]:+.5f}（{r[1]:+.5f}〜{r[2]:+.5f}）・AIの1番手の1着 {top(P1):.2f}% → {top(q):.2f}%')
    print('   値', {k: round(float(v), 3) for k, v in zip(names, t)})
sa = all(np.sign(TT['A'][names.index(k)]) == np.sign(TT['B'][names.index(k)]) for k in ('速い・先行率5', '遅い・先行率5'))
sb = TT['A'][names.index('遅い・先行率5')] > 0 and TT['B'][names.index('遅い・先行率5')] > 0 and TT['A'][names.index('速い・先行率5')] < 0 and TT['B'][names.index('速い・先行率5')] < 0
okb = all(r[0] < 0 and r[2] < 0 for r in res)
print('判断：', '流れ別の見込みをページに出す形を作る' if (sa and sb and okb) else '出さない', f'（向き {sa and sb}・当て分け {okb}）')
tall = fit1(ok_rows); print('全部の期間の値', {k: round(float(v), 3) for k, v in zip(names, tall)})
np.save('/tmp/ps1_vals.npy', tall)
# 数だけ：流れ別に、前に行く馬（先行率5≥0.6）と後ろの馬（先行率5=0・記録あり）の1着の 実際÷見込み
for s in SC:
    for nm_, mk in (('前に行く馬', s1 >= 0.6), ('後ろの馬', (s1 == 0) & (miss == 0))):
        m = (sc == s) & mk
        print(f'  {s}の流れ・{nm_}：{int(m.sum()):,}頭  1着 実際÷見込み A {y1[m & (per == "A")].sum() / P1[m & (per == "A")].sum():.2f}・B {y1[m & (per == "B")].sum() / P1[m & (per == "B")].sum():.2f}')
