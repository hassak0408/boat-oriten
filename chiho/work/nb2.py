# NB2：地方の1着の見込みの帯の直し（検証計画 NB2。決めごとは数える前に書いた：8c966e3）
import numpy as np, pandas as pd
from nqbase import build, Fit
B = [0, .05, .10, .20, .30, .40, .50, 1.01]; L = ['〜5', '5〜10', '10〜20', '20〜30', '30〜40', '40〜50', '50〜']
D, _ = build(); F = Fit(D); p, y, per = F.p, F.y, F.per
band = pd.cut(p, B, labels=False, right=False)
res = []
for tr, te in (('A', 'B'), ('B', 'A')):
    m = per == tr; v = ((np.bincount(band[m], y[m], 7) + 50) / (np.bincount(band[m], p[m], 7) + 50))
    q = p * v[band]; q = q / F.gs(q); mt = per == te
    r = F.ci((-np.log(q) + np.log(p)) * y, mt); res.append(r)
    top = lambda w: pd.DataFrame({'g': F.G[mt], 'v': w[mt], 'y': y[mt]}).sort_values('v').groupby('g').tail(1)['y'].mean() * 100
    bt = pd.cut(q[mt], B, labels=L, right=False); rr = pd.DataFrame({'b': bt, 'y': y[mt], 'q': q[mt]}).groupby('b', observed=True).agg(頭=('y', 'size'), 勝=('y', 'sum'), 見=('q', 'sum'))
    print(f'{tr}で学んで{te}：1着の当て分けの差 {r[0]:+.5f}（{r[1]:+.5f}〜{r[2]:+.5f}）・値 {dict(zip(L, np.round(v, 3)))}・AIの1番手の1着 {top(p):.2f}% → {top(q):.2f}%')
    print('   直したあとの帯の実際÷見込み', (rr['勝'] / rr['見']).round(3).to_dict())
print('判断：', '入れる形を試す（全部の期間で値を決め直し、連対・馬連の直しも作り直す）' if all(r[0] < 0 and r[2] < 0 for r in res) else '入れない')
v = ((np.bincount(band, y, 7) + 50) / (np.bincount(band, p, 7) + 50)); print('全部の期間で決めた値', dict(zip(L, np.round(v, 4))))
