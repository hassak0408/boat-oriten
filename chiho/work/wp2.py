# WP2：ページのワイドの組（上位3組）の見込みの高めを直す（検証計画 WP2。決めごとは数える前に書いた：5add2c9）。組の作りは wp1.py と同じ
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

def fit(m, X_, y_, t0):
    Xm, ym = X_[m], y_[m]
    def f(t):
        z = Xm @ t; q = 1 / (1 + np.exp(-z)); q = np.clip(q, 1e-9, 1 - 1e-9)
        return -(ym * np.log(q) + (1 - ym) * np.log(1 - q)).mean(), Xm.T @ (q - ym) / len(ym)
    return minimize(f, t0, jac=True, method='L-BFGS-B').x
LL = lambda q, yy: -(yy * np.log(np.clip(q, 1e-9, 1)) + (1 - yy) * np.log(np.clip(1 - q, 1e-9, 1)))
sig = lambda z: 1 / (1 + np.exp(-z))
gi = g.astype(np.int64)
print('組', len(y), 'レース', len(np.unique(gi)))
for tr, te in (('A', 'B'), ('B', 'A')):
    c = fit(gper == tr, X, y, np.array([1.0, 0.0, 0.0, 0.0]))      # WP1 の係数（前の期間で決める）
    q = sig(X @ c)
    # 各レースで q の大きい順に3組
    o = np.lexsort((-q, gi)); gs_, qs_ = gi[o], q[o]
    first_ = np.r_[True, gs_[1:] != gs_[:-1]]; start = np.maximum.accumulate(np.where(first_, np.arange(len(gs_)), 0)); rk = np.arange(len(gs_)) - start
    keep = rk < 3; idx = o[keep]; rr = rk[keep]
    Q = q[idx]; Y = y[idx]; P = gper[idx]; DY = gday[idx]; G3 = gi[idx]
    lq = np.log(np.clip(Q, 1e-6, 1 - 1e-6) / (1 - np.clip(Q, 1e-6, 1 - 1e-6)))
    Z = np.zeros((len(Q), 6))
    for r_ in range(3): Z[rr == r_, 2 * r_] = 1.0; Z[rr == r_, 2 * r_ + 1] = lq[rr == r_]
    t = fit(P == tr, Z, Y, np.array([0, 1.0, 0, 1.0, 0, 1.0]))
    mt = P == te
    qn = sig(Z[mt] @ t)
    # 上から大きい順にならす（同じレースの中で）
    df = pd.DataFrame({'g': G3[mt], 'r': rr[mt], 'q': qn}).sort_values(['g', 'r'])
    df['q2'] = df.groupby('g')['q'].cummin(); qn2 = df.sort_index()['q2'].to_numpy()
    qc = Q[mt]; yy = Y[mt]
    d = LL(qn2, yy) - LL(qc, yy)
    du, ix = np.unique(DY[mt], return_inverse=True); sd = np.bincount(ix, d, len(du)); sn = np.bincount(ix, None, len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); bs = (W @ sd) / (W @ sn)
    print(f'{tr}→{te}：直し方 {np.round(t, 3).tolist()}  上位3組の対数損失の差 {d.mean():+.5f}（{np.percentile(bs, 2.5):+.5f}〜{np.percentile(bs, 97.5):+.5f}）')
    for r_ in range(3):
        m_ = rr[mt] == r_
        print(f'   {r_ + 1}番目の組：{m_.sum()}組・直す前の見込み {qc[m_].mean() * 100:.1f}%・直したあと {qn2[m_].mean() * 100:.1f}%・実際 {yy[m_].mean() * 100:.1f}%')
