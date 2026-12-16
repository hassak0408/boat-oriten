# WS1：ワイドの相手の選び方（3着内の順か、WP1 の組の見込みの順か。検証計画 WS1。決めごとは数える前に書いた：06ee8a2）。材料の作りは wp1.py と同じ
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

sig = lambda z: 1 / (1 + np.exp(-z))
RACES = []; rows = []
for g_, idx in pd.Series(np.arange(len(D))).groupby(G):
    ii = idx.to_numpy()
    if len(ii) < 5: continue
    M = jk_wide.pairprob(p[ii] / p[ii].sum(), WC['λ2'], WC['λ3']); iu = np.triu_indices(len(ii), 1)
    v = np.interp(M[iu], WC['見込み'], WC['直した見込み'])
    a, b = ii[iu[0]], ii[iu[1]]
    y = ((fin[a] <= 3) & (fin[b] <= 3)).astype(float)
    rows.append(np.column_stack([np.full(len(a), g_), v, p3[a], p3[b], y, a, b]))
R = np.vstack(rows); g, v, qa, qb, y, A_, B_ = R.T; A_ = A_.astype(int); B_ = B_.astype(int)
first = pd.Series(np.arange(len(D))).groupby(G).first()
gper = per[first.loc[g.astype(int)].to_numpy()]
X = np.column_stack([lg(v), lg(qa) + lg(qb), np.abs(lg(qa) - lg(qb)), np.ones(len(v))])
def fit(m):
    Xm, ym = X[m], y[m]
    def f(t):
        z = Xm @ t; q = np.clip(sig(z), 1e-9, 1 - 1e-9)
        return -(ym * np.log(q) + (1 - ym) * np.log(1 - q)).mean(), Xm.T @ (q - ym) / len(ym)
    return minimize(f, np.array([1.0, 0.0, 0.0, 0.0]), jac=True, method='L-BFGS-B').x
C = {'A': fit(gper == 'A'), 'B': fit(gper == 'B')}
Q = {k: sig(X @ c) for k, c in C.items()}
pq = {}      # (レース, 馬a, 馬b) → 行
for k_, (gg, aa, bb) in enumerate(zip(g.astype(int), A_, B_)): pq[(aa, bb)] = k_; pq[(bb, aa)] = k_
out = []
for g_, idx in pd.Series(np.arange(len(D))).groupby(G):
    ii = idx.to_numpy()
    if len(ii) < 5: continue
    o = ii[np.argsort(-p3[ii], kind='stable')]; ax = o[0]
    pr = per[ii[0]]; qq = Q['B' if pr == 'A' else 'A']      # 数える期間でない方で決めた係数
    cur = list(o[1:3])
    cand = [(qq[pq[(ax, j)]], j) for j in o[1:]]
    new = [j for _, j in sorted(cand, key=lambda t: -t[0])[:2]]
    h = lambda js: sum(1 for j in js if fin[ax] <= 3 and fin[j] <= 3)
    out.append((pr, day[ii[0]], h(cur), h(new), int(h(cur) > 0), int(h(new) > 0), int(set(cur) == set(new))))
O = pd.DataFrame(out, columns=['期', '日', '今', '新', '今1', '新1', '同じ'])
for pr in ('A', 'B'):
    S = O[O['期'] == pr]; d = (S['新'] - S['今']).to_numpy()
    du, ix = np.unique(S['日'].to_numpy(), return_inverse=True); sd = np.bincount(ix, d, len(du)); sn = np.bincount(ix, None, len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); bs = (W @ sd) / (W @ sn)
    print(f'{pr}：{len(S)}レース・1レースの当たりの数 今 {S["今"].mean():.4f}・新 {S["新"].mean():.4f}・差 {d.mean():+.4f}（{np.percentile(bs, 2.5):+.4f}〜{np.percentile(bs, 97.5):+.4f}）'
          f'／少なくとも1点 今 {S["今1"].mean() * 100:.1f}%・新 {S["新1"].mean() * 100:.1f}%／相手が同じ {S["同じ"].mean() * 100:.1f}%')
