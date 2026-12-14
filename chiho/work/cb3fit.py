# CB3 の続き：連対の表（rentai_calib）とワイドの表（wide_calib）を作り直す形を、A で作って B に当てる・逆で確かめる（検証計画 CB3 の判断どおり）
import json, sys, numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
src = open('cb3.py', encoding='utf-8').read(); exec(src[:src.index('# 連対\n')])
rr_ = p / (1 - p).clip(1e-9); p2h = np.clip(p + p * (gs(rr_) - rr_), 1e-4, 0.999); ok2 = ~np.isnan(D['着'].to_numpy())
p2old = np.interp(p2h, RC['見込み'], RC['直した見込み'])
GR2 = np.round(np.arange(0, 1.0001, 0.01), 4); GRW = np.round(np.arange(0, 1.0001, 0.005), 4)
def iso_table(x, y, grid):
    ir = IsotonicRegression(y_min=1e-4, y_max=0.999, increasing=True, out_of_bounds='clip').fit(x, y); return np.clip(ir.predict(grid), 1e-4, 0.999)
L = lambda y, q: -(y * np.log(np.clip(q, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(np.clip(1 - q, 1e-6, 1)))
def ci(d, m, dd):
    du, ix = np.unique(dd[m], return_inverse=True); a = np.bincount(ix, d[m], len(du)); b = np.bincount(ix, np.ones(m.sum()), len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ b); return a.sum() / b.sum(), np.percentile(r, 2.5), np.percentile(r, 97.5)
res2 = []
for tr, te in (('A', 'B'), ('B', 'A')):
    m = (per == tr) & ok2; T = iso_table(p2h[m], y2[m], GR2); q = np.interp(p2h, GR2, T); mt = (per == te) & ok2
    r = ci(L(y2, q) - L(y2, p2old), mt, day); res2.append(r); print(f'連対 {tr}で作って{te}：当て分けの差 {r[0]:+.5f}（{r[1]:+.5f}〜{r[2]:+.5f}）')
ok_r = all(x[0] < 0 and x[2] < 0 for x in res2); print('  連対の判断：', '作り直して入れる' if ok_r else '入れない')
# ワイド：全部の組
pr, ph, pp, pd_, top = [], [], [], [], []
fin = D['着'].to_numpy()
for g_, idx in pd.Series(np.arange(len(D))).groupby(G):
    ii = idx.to_numpy()
    if len(ii) < 5 or np.isnan(fin[ii]).any(): continue
    M = jk_wide.pairprob(p[ii] / p[ii].sum(), WC['λ2'], WC['λ3']); iu = np.triu_indices(len(ii), 1); raw = M[iu]
    hit = ((fin[ii][iu[0]] <= 3) & (fin[ii][iu[1]] <= 3)).astype(float); o = np.argsort(-raw, kind='stable')[:3]; t = np.zeros(len(raw), bool); t[o] = True
    pr.append(raw); ph.append(hit); pp.append(np.full(len(raw), per[ii[0]])); pd_.append(np.full(len(raw), day[ii[0]])); top.append(t)
pr, ph, pp, pd_, top = map(np.concatenate, (pr, ph, pp, pd_, top)); wold = np.interp(pr, WC['見込み'], WC['直した見込み'])
print('ワイドの組', len(pr))
resw = []
for tr, te in (('A', 'B'), ('B', 'A')):
    m = pp == tr; T = iso_table(pr[m], ph[m], GRW); q = np.interp(pr, GRW, T); mt = pp == te
    r = ci(L(ph, q) - L(ph, wold), mt, pd_); r3 = ci(L(ph, q) - L(ph, wold), mt & top, pd_); resw.append((r, r3))
    print(f'ワイド {tr}で作って{te}：全部の組 {r[0]:+.5f}（{r[1]:+.5f}〜{r[2]:+.5f}）・上位3組 {r3[0]:+.5f}（{r3[1]:+.5f}〜{r3[2]:+.5f}）')
    qt = q[mt & top]; print(f'   上位3組の見込みの平均 {wold[mt & top].mean() * 100:.1f}% → {qt.mean() * 100:.1f}%・実際 {ph[mt & top].mean() * 100:.1f}%')
ok_w = all(x[0][0] < 0 and x[0][2] < 0 for x in resw); print('  ワイドの判断：', '作り直して入れる' if ok_w else '入れない')
out = {}
if ok_r: out['rentai'] = {'見込み': GR2.tolist(), '直した見込み': [round(float(v), 4) for v in iso_table(p2h[ok2], y2[ok2], GR2)]}
if ok_w: out['wide'] = {'見込み': GRW.tolist(), '直した見込み': [round(float(v), 4) for v in iso_table(pr, ph, GRW)]}
json.dump(out, open('/tmp/cb3_tables.json', 'w'), ensure_ascii=False); print('書いた', list(out))
