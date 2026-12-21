# FV3：地方の不安な1番人気のレースで、ワイドの2番人気-3番人気は得になるか（検証計画 FV3。決めごとは数える前に書いた：dd814cd）。V の決め方は fv2.py と同じ
import glob, numpy as np, pandas as pd
ST = '/home/claude/chiho-keiba'; rng = np.random.default_rng(1221)
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{ST}/data/exp/nk_z2r_pred_20*.csv.gz'))], ignore_index=True).drop_duplicates(['競馬場', '競走年月日', 'レース番号', '馬番'])
K = ['競馬場', '競走年月日', 'レース番号']
c1 = d[d['人気'] == 1].groupby(K).size(); d = d.set_index(K).loc[c1[c1 == 1].index].reset_index()
fav = d[d['人気'] == 1].copy(); fav['V'] = fav['f'] <= fav.groupby('年')['f'].transform(lambda s: s.quantile(0.10))
pop = d[d['人気'].isin([1, 2, 3])].pivot_table(index=K, columns='人気', values='馬番', aggfunc='first')
R = fav[K + ['年', 'V']].merge(pop.reset_index(), on=K).dropna(subset=[1, 2, 3])
R['期'] = np.select([R['年'] <= 2020, R['年'] <= 2023], ['C（2018〜20・参考）', 'A（2021〜23）'], 'B（2024〜26）')
P = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(f'{ST}/data/race/20[12]*/01_*payback*.csv.gz'))], ignore_index=True)
P = P[P['競走年月日'].str[:4].astype(int) >= 2018].drop_duplicates(K, keep='last')
WP = {}
for _, x in P.iterrows():
    w = {}
    for i in (1, 2, 3):
        try: pr = frozenset((int(float(x[f'ワイド組番{i}馬番1'])), int(float(x[f'ワイド組番{i}馬番2'])))); w[pr] = w.get(pr, 0) + float(str(x[f'ワイド払戻金{i}（円）']).replace(',', ''))
        except (TypeError, ValueError, KeyError): pass
    if w: WP[(x['競馬場'], int(x['競走年月日']), int(float(x['レース番号'])))] = w
R['key'] = list(zip(R['競馬場'], R['競走年月日'].astype(int), R['レース番号'].astype(int)))
R = R[R['key'].map(lambda k: k in WP and len(WP[k]) == 3)].copy()
for a, b in ((2, 3), (1, 2), (1, 3)):
    R[f'w{a}{b}'] = [WP[k].get(frozenset((int(x), int(y))), 0.0) for k, x, y in zip(R['key'], R[a], R[b])]
R['日'] = R['競走年月日'].astype(str)
def show(g, col, nm):
    du, ix = np.unique(g['日'].to_numpy(), return_inverse=True); W = rng.poisson(1.0, (2000, len(du))).astype(float)
    bs = (W @ np.bincount(ix, g[col].to_numpy(float), len(du))) / (W @ np.bincount(ix, None, len(du)))
    return f'{nm} {len(g):,}点・的中 {(g[col] > 0).mean() * 100:.1f}%・払戻の割合 {g[col].mean():.1f}%（{np.percentile(bs, 2.5):.1f}〜{np.percentile(bs, 97.5):.1f}）'
for per in ('A（2021〜23）', 'B（2024〜26）', 'C（2018〜20・参考）'):
    S = R[R['期'] == per]; print(f'== {per}')
    for col, lab in (('w23', 'ワイド 2番人気-3番人気'), ('w12', '数だけ：1番人気-2番人気'), ('w13', '数だけ：1番人気-3番人気')):
        print('  ' + lab + '：' + show(S[S['V']], col, '不安') + '／' + show(S[~S['V']], col, 'ほか'))
