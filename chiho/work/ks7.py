# KS7：中央の体の大きさ（前走の馬体重と斤量÷体重）が AI の外に残っているか（検証計画 KS7。決めごとは数える前に書いた）
import glob, numpy as np, pandas as pd
from scipy.optimize import minimize
src = open('hc1.py', encoding='utf-8').read(); exec(src[:src.index('def tab(')])
Hh = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=['年月日', '場', 'R', '馬番', '馬名', '馬体重', '斤量']) for yy in range(2019, 2027) for f in glob.glob(f'{ST}/jra/data/{yy}/*_horses.csv.gz')], ignore_index=True)
Hh['日'] = Hh['年月日'].str.replace('-', '').str[:8]; Hh['R'] = Hh['R'].astype(str); Hh['馬番'] = pd.to_numeric(Hh['馬番'], errors='coerce')
Hh['w'] = pd.to_numeric(Hh['馬体重'], errors='coerce'); Hh['斤'] = pd.to_numeric(Hh['斤量'], errors='coerce')
Hh = Hh.drop_duplicates(['日', '場', 'R', '馬番']).sort_values(['馬名', '日', 'R']); Hh['前体重'] = Hh.groupby('馬名')['w'].shift(1)
D['馬番'] = pd.to_numeric(D['馬番']); n0 = len(D)
D2 = D.merge(Hh[['日', '場', 'R', '馬番', '前体重', '斤']], on=['日', '場', 'R', '馬番'], how='left'); assert len(D2) == n0
w = D2['前体重'].to_numpy(); r = D2['斤'].to_numpy() / w; print('前走の馬体重がある馬', f'{(~np.isnan(w)).mean() * 100:.1f}%')
lw = np.select([np.isnan(w), w < 420, w < 450, w < 480, w < 510], ['無い', '〜420', '420〜450', '450〜480', '480〜510'], '510〜')
lr = np.select([np.isnan(r), r < 0.11, r < 0.12, r < 0.13], ['無い', '〜0.11', '0.11〜0.12', '0.12〜0.13'], '0.13〜')
cw = ['〜420', '420〜450', '480〜510', '510〜', '無い']; cr = ['〜0.11', '0.12〜0.13', '0.13〜', '無い']
X = np.column_stack([(lw == c).astype(float) for c in cw] + [(lr == c).astype(float) for c in cr]); names = ['体重・' + c for c in cw] + ['斤量比・' + c for c in cr]
def ci(d, den, msk):
    du, ix = np.unique(day[msk], return_inverse=True); A_ = np.bincount(ix, d[msk], len(du)); B_ = np.bincount(ix, den[msk], len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); rr = (W @ A_) / (W @ B_); return A_.sum() / B_.sum(), np.nanpercentile(rr, 2.5), np.nanpercentile(rr, 97.5)
L1 = lambda q: -np.log(np.clip(q, 1e-12, 1)) * y1
def fit1(m):
    gm = G[m]; u, gi = np.unique(gm, return_inverse=True); n = len(u); Xm = X[m]; lp = np.log(P1[m]); ym = y1[m]
    def f(t):
        z = lp + Xm @ t; z = z - pd.Series(z).groupby(gi).transform('max').to_numpy(); e = np.exp(z); q = e / np.bincount(gi, e, n)[gi]
        return -np.log(q[ym == 1]).sum() / n + 1e-4 * (t ** 2).sum(), (Xm.T @ (q - ym)) / n + 2e-4 * t
    return minimize(f, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B').x
res = []
for tr, te in (('A', 'B'), ('B', 'A')):
    t = fit1(per == tr); q = P1 * np.exp(X @ t); q = q / gs(q); rr = ci(L1(q) - L1(P1), y1, per == te); res.append(rr)
    print(f'{tr}で学んで{te}：1着の当て分けの差 {rr[0]:+.5f}（{rr[1]:+.5f}〜{rr[2]:+.5f}）・値 {dict(zip(names, np.round(t, 3)))}')
print('判断：', 'AIの外に残っている' if all(x[0] < 0 and x[2] < 0 for x in res) else '入れない（AIの外には残っていない）')
for nm, lab in (('前走の馬体重', lw), ('斤量÷前走の馬体重', lr)):
    T = pd.DataFrame({'c': lab, 'per': per, 'y': y1, 'p': P1}).groupby(['c', 'per']).agg(頭=('y', 'size'), 勝=('y', 'sum'), 見=('p', 'sum'))
    T['実÷見'] = (T['勝'] / T['見']).round(3); print(f'数だけ（{nm}）'); print(T.reset_index().pivot(index='c', columns='per', values=['頭', '実÷見']).to_string())
