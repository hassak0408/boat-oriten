# FT1：5場で初めて走る馬の3着内の見込みの帯ごとの合い方（検証計画 FT1。決めごとは数える前に書いた：886052d）
import json, numpy as np, pandas as pd
from nqbase import build, Fit
OF = json.load(open('/home/claude/boat-oriten/chiho/an/origin_fix.json', encoding='utf-8'))
D, _ = build(); F = Fit(D); G = F.G; gs = F.gs; per = F.per; day = F.day; rng = np.random.default_rng(1212)
nn = np.minimum(3, D['n'].to_numpy()); n3 = lambda v: np.clip(v * nn / gs(v), 1e-4, 0.97)
p3 = D['p3'].to_numpy() * D['組'].fillna('').map(OF['掛ける値']).fillna(1.0).to_numpy(); p3 = n3(p3)          # 来かた×戦目の直し
v3 = OF.get('3着内の掛ける値（来た場）', {})
if v3 and '前場' in D:
    fr = ((D['来かた'] == 'ほかの地方') & (D['戦目'] == 1)).to_numpy(); k3 = np.where(fr, D['前場'].astype(str).map(v3).fillna(1.0).to_numpy(), 1.0)
    p3 = p3 * k3; rc = pd.Series(k3 != 1.0).groupby(G).transform('any').to_numpy(); p3 = np.where(rc, n3(p3), p3)
y3 = D['3着内'].to_numpy().astype(float); ft = (D['戦目'] == 1).to_numpy()
print(f'{len(np.unique(G)):,}レース・{len(D):,}頭、うち5場で初めての馬 {int(ft.sum()):,}頭（{ft.mean() * 100:.1f}%）')
BB = [0, .1, .3, .5, .7, 1.01]; BL = ['〜10', '10〜30', '30〜50', '50〜70', '70〜']
band = np.clip(np.searchsorted(BB, p3, side='right') - 1, 0, 4)
T = pd.DataFrame({'初': np.where(ft, '初めて', 'ほか'), 'b': np.array(BL)[band], 'per': per, 'y': y3, 'p': p3}).groupby(['初', 'b', 'per']).agg(頭=('y', 'size'), 来=('y', 'sum'), 見=('p', 'sum'))
T['実÷見'] = (T['来'] / T['見']).round(3); print('数だけ（3着内の帯）'); print(T.reset_index().pivot_table(index=['初', 'b'], columns='per', values=['頭', '実÷見']).to_string())
K_ = D.loc[ft, '来かた'].fillna('無い'); TK = pd.DataFrame({'k': K_, 'per': per[ft], 'y': y3[ft], 'p': p3[ft]}).groupby(['k', 'per']).agg(頭=('y', 'size'), 来=('y', 'sum'), 見=('p', 'sum'))
TK['実÷見'] = (TK['来'] / TK['見']).round(3); print('数だけ（来かたごと、初めての馬）'); print(TK.reset_index().pivot(index='k', columns='per', values=['頭', '実÷見']).to_string())
L3 = lambda q: -(y3 * np.log(q) + (1 - y3) * np.log(1 - q))
res = []
for tr, te in (('A', 'B'), ('B', 'A')):
    m = (per == tr) & ft; v = (np.bincount(band[m], y3[m], 5) + 20) / (np.bincount(band[m], p3[m], 5) + 20)
    q = np.where(ft, p3 * v[band], p3); rc = pd.Series(ft).groupby(G).transform('any').to_numpy(); q = np.where(rc, n3(q), p3)
    mt = per == te; d = L3(q) - L3(p3)
    du, ix = np.unique(day[mt], return_inverse=True); a = np.bincount(ix, d[mt], len(du)); b = np.bincount(ix, np.ones(mt.sum()), len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); rr = (W @ a) / (W @ b); r = (a.sum() / b.sum(), np.percentile(rr, 2.5), np.percentile(rr, 97.5)); res.append(r)
    print(f'{tr}で学んで{te}：3着内の当て分けの差 {r[0]:+.5f}（{r[1]:+.5f}〜{r[2]:+.5f}）・値 {dict(zip(BL, np.round(v, 3)))}')
print('判断：', '入れる形を試す' if all(r[0] < 0 and r[2] < 0 for r in res) else '入れない')
m = ft; v = (np.bincount(band[m], y3[m], 5) + 20) / (np.bincount(band[m], p3[m], 5) + 20); print('全部の期間で決めた値', dict(zip(BL, np.round(v, 4))))
