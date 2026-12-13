# KN2：地方の3着内の見込みの帯の直し（検証計画 KN2。決めごとは数える前に書いた：cc2d26d）
import json, numpy as np, pandas as pd
src = open('ft1.py', encoding='utf-8').read(); exec(src[:src.index("print(f'{len(np.unique(G)):,}レース")])
BB = np.array([0, .05, .10, .20, .30, .40, .50, .60, .70, .80, 1.01]); NB_ = len(BB) - 1
band = np.clip(np.searchsorted(BB, p3, side='right') - 1, 0, NB_ - 1)
L3 = lambda q: -(y3 * np.log(q) + (1 - y3) * np.log(1 - q))
def top_rate(q, m, k):
    T_ = pd.DataFrame({'g': G[m], 'q': q[m], 'y': y3[m]}); T_['r'] = T_.groupby('g')['q'].rank(ascending=False, method='first')
    return T_.loc[T_['r'] <= k, 'y'].mean() * 100
res = []
for tr, te in (('A', 'B'), ('B', 'A')):
    m = per == tr; v = (np.bincount(band[m], y3[m], NB_) + 50) / (np.bincount(band[m], p3[m], NB_) + 50)
    q = n3(p3 * v[band]); mt = per == te; d = L3(q) - L3(p3)
    du, ix = np.unique(day[mt], return_inverse=True); a = np.bincount(ix, d[mt], len(du)); b = np.bincount(ix, np.ones(mt.sum()), len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); rr = (W @ a) / (W @ b); r = (a.sum() / b.sum(), np.percentile(rr, 2.5), np.percentile(rr, 97.5)); res.append(r)
    bq = np.clip(np.searchsorted(BB, q, side='right') - 1, 0, NB_ - 1)
    after = {f'{int(BB[i]*100)}〜': round(float(y3[mt & (bq == i)].sum() / q[mt & (bq == i)].sum()), 3) for i in range(NB_) if (mt & (bq == i)).sum() > 0}
    print(f'{tr}で学んで{te}：3着内の当て分けの差 {r[0]:+.5f}（{r[1]:+.5f}〜{r[2]:+.5f}）')
    print('   値', dict(zip([f'{int(x*100)}〜' for x in BB[:-1]], np.round(v, 3))))
    print('   直したあとの実際÷見込み', after)
    print(f'   AIの1番手の3着内 {top_rate(p3, mt, 1):.2f}% → {top_rate(q, mt, 1):.2f}%・上位3頭 {top_rate(p3, mt, 3):.2f}% → {top_rate(q, mt, 3):.2f}%')
ok = all(r[0] < 0 and r[2] < 0 for r in res); print('判断：', '入れる形を試す' if ok else '入れない')
v = (np.bincount(band, y3, NB_) + 50) / (np.bincount(band, p3, NB_) + 50); print('全部の期間で決めた値', [round(float(x), 4) for x in v])
json.dump({'帯': [float(x) for x in BB], '値': [round(float(x), 4) for x in v]}, open('/tmp/kn2_vals.json', 'w'))
