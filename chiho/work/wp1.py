# WP1：ワイドの組の見込みに3着内の見込みを入れる（検証計画 WP1。決めごとは数える前に書いた：53dbd0c）
import glob, json, sys, numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, '/home/claude/boat-oriten/chiho/jra'); import jk_wide
from nqbase import build, ST, K
AN = '/home/claude/boat-oriten/chiho/an'; NF = json.load(open(f'{AN}/nar_fix.json', encoding='utf-8')); V = NF['体の大きさの直し']['値']
KB = NF['3着内の帯の直し']; WC = json.load(open(f'{AN}/wide_calib.json', encoding='utf-8'))
rng = np.random.default_rng(1215)
D, _ = build()
H = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬番', '馬名', '生年月日', '馬体重', '負担重量', '着順']) for f in sorted(glob.glob(f'{ST}/data/race/20*/*horselist*.csv.gz'))], ignore_index=True)
H['馬番'] = pd.to_numeric(H['馬番'], errors='coerce'); H = H.drop_duplicates(K + ['馬番'], keep='last')
H['w'] = pd.to_numeric(H['馬体重'], errors='coerce'); H['斤'] = pd.to_numeric(H['負担重量'], errors='coerce'); H['着'] = pd.to_numeric(H['着順'], errors='coerce')
H['馬'] = H['馬名'] + '|' + H['生年月日']; H = H.sort_values(['馬', '競走年月日', 'レース番号']); H['前体重'] = H.groupby('馬')['w'].shift(1)
D = D.merge(H[K + ['馬番', '前体重', '斤', '着']], on=K + ['馬番'], how='left')
w = D['前体重'].to_numpy(); r = D['斤'].to_numpy() / w
lw = np.select([np.isnan(w), w < 420, w < 450, w < 480, w < 510], ['無い', '〜420', '420〜450', '450〜480', '480〜510'], '510〜')
lr = np.select([np.isnan(r), r < 0.11, r < 0.12, r < 0.13], ['無い', '〜0.11', '0.11〜0.12', '0.12〜0.13'], '0.13〜')
G = D['g'].to_numpy(); NG = G.max() + 1; gs = lambda v: np.bincount(G, v, NG)[G]
p = D['p1'].to_numpy() * np.exp(np.array([V.get('体重・' + a, 0.0) + V.get('斤量比・' + b, 0.0) for a, b in zip(lw, lr)])); p = p / gs(p)
n_ = gs(np.ones(len(D)))
p3 = D['p3'].to_numpy().copy()
if KB.get('使う'):
    bd = np.clip(np.searchsorted(np.array(KB['帯']), p3, side='right') - 1, 0, len(KB['値']) - 1); p3 = p3 * np.array(KB['値'])[bd]
    p3 = np.clip(p3 * np.minimum(3, n_) / gs(p3), 1e-4, 0.97)
per = np.where(D['年'] <= 2023, 'A', 'B'); day = D['競走年月日'].astype(str).str[:8].to_numpy(); fin = D['着'].to_numpy()
lg = lambda x: np.log(np.clip(x, 1e-4, 1 - 1e-4) / (1 - np.clip(x, 1e-4, 1 - 1e-4)))
rows = []
for g_, idx in pd.Series(np.arange(len(D))).groupby(G):
    ii = idx.to_numpy()
    if len(ii) < 5: continue
    M = jk_wide.pairprob(p[ii] / p[ii].sum(), WC['λ2'], WC['λ3']); iu = np.triu_indices(len(ii), 1)
    v = np.interp(M[iu], WC['見込み'], WC['直した見込み'])
    a, b = ii[iu[0]], ii[iu[1]]
    y = ((fin[a] <= 3) & (fin[b] <= 3)).astype(float)
    rows.append(np.column_stack([np.full(len(a), g_), v, p3[a], p3[b], y]))
R = np.vstack(rows); g, v, qa, qb, y = R.T
pg = per[np.searchsorted(G, g)] if False else None
first = pd.Series(np.arange(len(D))).groupby(G).first()
gper = per[first.loc[g.astype(int)].to_numpy()]; gday = day[first.loc[g.astype(int)].to_numpy()]
X = np.column_stack([lg(v), lg(qa) + lg(qb), np.abs(lg(qa) - lg(qb)), np.ones(len(v))])
print('組', len(y), 'レース', len(np.unique(g)), 'A', int((gper == 'A').sum()), 'B', int((gper == 'B').sum()), '答えの率', round(y.mean(), 4))

def fit(m):
    Xm, ym = X[m], y[m]
    def f(t):
        z = Xm @ t; q = 1 / (1 + np.exp(-z)); q = np.clip(q, 1e-9, 1 - 1e-9)
        return -(ym * np.log(q) + (1 - ym) * np.log(1 - q)).mean(), Xm.T @ (q - ym) / len(ym)
    return minimize(f, np.array([1.0, 0.0, 0.0, 0.0]), jac=True, method='L-BFGS-B').x
LL = lambda q, yy: -(yy * np.log(np.clip(q, 1e-9, 1)) + (1 - yy) * np.log(np.clip(1 - q, 1e-9, 1)))
for tr, te in (('A', 'B'), ('B', 'A')):
    t = fit(gper == tr); mt = gper == te
    qn = 1 / (1 + np.exp(-(X[mt] @ t))); qc = np.clip(v[mt], 1e-4, 1 - 1e-4)
    d = LL(qn, y[mt]) - LL(qc, y[mt])
    du, ix = np.unique(gday[mt], return_inverse=True); sd = np.bincount(ix, d, len(du)); sn = np.bincount(ix, None, len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); bs = (W @ sd) / (W @ sn)
    print(f'{tr}→{te}：係数 {np.round(t, 3).tolist()}  対数損失の差 {d.mean():+.5f}（{np.percentile(bs, 2.5):+.5f}〜{np.percentile(bs, 97.5):+.5f}）')
    # 数だけ：各レースの一番大きい組の的中
    gg = g[mt]; yy = y[mt]
    for nm, q in (('今の形', qc), ('新しい形', qn)):
        o = pd.DataFrame({'g': gg, 'q': q, 'y': yy}).sort_values(['g', 'q'], ascending=[True, False]).groupby('g').head(1)
        print(f'   {nm}：一番の組 {len(o)}レース・見込み {o.q.mean() * 100:.1f}%・実際 {o.y.mean() * 100:.1f}%')
t = fit(np.ones(len(y), bool)); print('全部の期間で決めた係数', [round(float(x), 4) for x in t])
