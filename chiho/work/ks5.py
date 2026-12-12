# KS5：体の大きさの直しの値を決める（1着は全部の期間で）。3着内に掛けるかを確かめる（検証計画 KS5。決めごとは数える前に書いた：b853984）
import glob, json, numpy as np, pandas as pd
from scipy.optimize import minimize
from nqbase import build, Fit, ST, K
D, _ = build()
H = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬番', '馬名', '生年月日', '馬体重', '負担重量']) for f in sorted(glob.glob(f'{ST}/data/race/20*/*horselist*.csv.gz'))], ignore_index=True)
H['馬番'] = pd.to_numeric(H['馬番'], errors='coerce'); H = H.drop_duplicates(K + ['馬番'], keep='last')
H['w'] = pd.to_numeric(H['馬体重'], errors='coerce'); H['斤'] = pd.to_numeric(H['負担重量'], errors='coerce')
H['馬'] = H['馬名'] + '|' + H['生年月日']; H = H.sort_values(['馬', '競走年月日', 'レース番号']); H['前体重'] = H.groupby('馬')['w'].shift(1)
D = D.merge(H[K + ['馬番', '前体重', '斤']], on=K + ['馬番'], how='left'); F = Fit(D)
w = D['前体重'].to_numpy(); r = D['斤'].to_numpy() / w
lw = np.select([np.isnan(w), w < 420, w < 450, w < 480, w < 510], ['無い', '〜420', '420〜450', '450〜480', '480〜510'], '510〜')
lr = np.select([np.isnan(r), r < 0.11, r < 0.12, r < 0.13], ['無い', '〜0.11', '0.11〜0.12', '0.12〜0.13'], '0.13〜')
cw = ['〜420', '420〜450', '480〜510', '510〜', '無い']; cr = ['〜0.11', '0.12〜0.13', '0.13〜', '無い']
names = ['体重・' + c for c in cw] + ['斤量比・' + c for c in cr]
X = np.column_stack([(lw == c).astype(float) for c in cw] + [(lr == c).astype(float) for c in cr])
t_all = F.fit(X, np.ones(len(D), bool), 1e-4); V1 = {n: round(float(v), 4) for n, v in zip(names, t_all)}
print('1着の値（2021〜2026年の全部）', V1)
q = F.p * np.exp(X @ t_all); q = q / F.gs(q); y = F.y; print('1着の当て分け（全部で決めて全部に当てた）', round(float(-np.log(F.p[y == 1]).mean()), 5), '→', round(float(-np.log(q[y == 1]).mean()), 5))
# 3着内（Q3 の形）
p3 = D['p3'].to_numpy(); y3 = D['3着内'].to_numpy().astype(float); nn = np.minimum(3, D['n'].to_numpy())
def adj3(t):
    v = 1 / (1 + (1 - p3) / p3 * np.exp(-(X @ t))); return np.clip(v * nn / F.gs(v), 1e-4, 0.97)
L3 = lambda qq: -(y3 * np.log(qq) + (1 - y3) * np.log(1 - qq))
res = []
for tr, te in (('A', 'B'), ('B', 'A')):
    m = F.per == tr; mt = F.per == te
    t3 = minimize(lambda t: float(L3(adj3(t))[m].mean()) + 1e-4 * float((t ** 2).sum()), np.zeros(X.shape[1]), method='L-BFGS-B').x
    d = L3(adj3(t3)) - L3(p3)
    du, ix = np.unique(F.day[mt], return_inverse=True); a = np.bincount(ix, d[mt], len(du)); b = np.bincount(ix, np.ones(mt.sum()), len(du))
    Wt = F.rng.poisson(1.0, (2000, len(du))).astype(float); rr = (Wt @ a) / (Wt @ b)
    res.append((a.sum() / b.sum(), np.percentile(rr, 2.5), np.percentile(rr, 97.5)))
    print(f'3着内 {tr}で学んで{te}：当て分けの差 {res[-1][0]:+.5f}（{res[-1][1]:+.5f}〜{res[-1][2]:+.5f}）・値 {dict(zip(names, np.round(t3, 3)))}')
ok3 = all(x[0] < 0 and x[2] < 0 for x in res); print('3着内の判断：', '3着内にも掛ける' if ok3 else '1着だけ')
V3 = None
if ok3:
    t3a = minimize(lambda t: float(L3(adj3(t)).mean()) + 1e-4 * float((t ** 2).sum()), np.zeros(X.shape[1]), method='L-BFGS-B').x
    V3 = {n: round(float(v), 4) for n, v in zip(names, t3a)}; print('3着内の値（全部の期間）', V3)
json.dump({'1着': V1, '3着内': V3}, open('/tmp/ks5_vals.json', 'w', encoding='utf-8'), ensure_ascii=False)
