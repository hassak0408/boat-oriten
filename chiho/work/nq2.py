# NQ2：2つの条件の重なり（NQ1 の7区分の2つずつ、21組のマス）で、本番の作りの1着の見込みがずれていないか（検証計画 NQ2。決めごとは数える前に書いた：e7995fb）
import os, sys, glob, json, numpy as np, pandas as pd
from itertools import combinations
from scipy import sparse
from scipy.optimize import minimize
sys.path.insert(0, '/home/claude/boat-oriten/chiho/jra'); import jk_q1
rng = np.random.default_rng(1212)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']
NF = json.load(open('/home/claude/boat-oriten/chiho/an/nar_fix.json', encoding='utf-8'))
rd = lambda pat, cols=None: pd.concat([pd.read_csv(f, dtype={k: str for k in K}, usecols=cols) for f in sorted(glob.glob(pat))], ignore_index=True)
D = rd(f'{ST}/data/exp/nk_rt1_pred_*.csv.gz', K + ['馬番', '年', 'n', '勝', '五場走数', 'pl_1_n_def'])
M6 = rd(f'{ST}/data/exp/nk_m6b_pred_*.csv.gz', K + ['馬番', 'h_EV', 'mg_EV'])
HQ = pd.read_csv(f'{ST}/data/exp/nq2_h.csv.gz', dtype={k: str for k in K})
for X in (D, M6, HQ): X['馬番'] = pd.to_numeric(X['馬番'])
HQ = HQ.drop(columns=[c for c in ('年', '予測', '五場走数') if c in HQ]).drop_duplicates(K + ['馬番'])
n0 = len(D); D = D.merge(M6, on=K + ['馬番'], how='inner').merge(HQ, on=K + ['馬番'], how='left')
print('行', n0, '→', len(D), '区分の元が無い', int(D['着率1'].isna().sum() if False else D['齢'].isna().sum()))
D = D.sort_values(K + ['馬番']).reset_index(drop=True); D['g'] = D.groupby(K, sort=False).ngroup()
ok = (D.groupby('g')['勝'].transform('sum') == 1) & (D.groupby('g')['g'].transform('size') == D['n'])
D = D[ok].reset_index(drop=True); D['g'] = D.groupby(K, sort=False).ngroup(); G = D['g'].to_numpy(); NG = G.max() + 1
gs = lambda v: np.bincount(G, v, NG)[G]
n3 = lambda v: np.clip(v * np.minimum(3, D['n'].to_numpy()) / gs(v), 1e-4, 0.97)
# 本番の作りの1着（pipe.py の SOFT → 枠の付け直し → NQ1）
l1 = np.log(np.clip(D['pl_1_n_def'].to_numpy() / gs(D['pl_1_n_def'].to_numpy()), 1e-6, 1))
lh = np.log(n3(D['h_EV'].to_numpy())); mm = D['mg_EV'].to_numpy() - gs(D['mg_EV'].to_numpy()) / np.bincount(G, minlength=NG)[G]
s = NF['a'] * l1 + NF['b'] * lh - NF['着差のモデル']['e'] * mm; s = s - pd.Series(s).groupby(G).transform('max').to_numpy()
p = np.exp(s); p = p / gs(p)
wk = pd.to_numeric(D['枠番'], errors='coerce'); wg = np.where(wk <= 2, '内（1〜2枠）', np.where(wk <= 6, '中（3〜6枠）', '外（7〜8枠）'))
wm = pd.Series(D['競馬場'].to_numpy() + '・' + wg).map(NF['枠の付け直し']['1着']).fillna(1.0).to_numpy().copy(); wm[wk.isna().to_numpy()] = 1.0
p = p * wm; p = p / gs(p)
p = jk_q1.apply(pd.Series(p), D, NF['偏りの直し']['値'], pd.Series(G), 'nar').to_numpy(); D['p1'] = p
y = D['勝'].to_numpy().astype(float); per = np.where(D['年'] <= 2023, 'A', 'B'); day = D['競走年月日'].astype(str).str[:8].to_numpy()
print(f'{NG:,}レース・{len(D):,}頭（A {len(np.unique(G[per == "A"])):,}・B {len(np.unique(G[per == "B"])):,}）。本番の作りの1着の当て分け A {-np.log(p[(y == 1) & (per == "A")]).mean():.5f}・B {-np.log(p[(y == 1) & (per == "B")]).mean():.5f}')
# 2つずつの組のマス
KK = jk_q1.keys(D, 'nar'); cols = list(KK.columns); pairs = list(combinations(cols, 2))
lab = {f'{a}×{b}': (a + '×' + b + '・' + KK[a].astype(str) + '×' + KK[b].astype(str)).to_numpy() for a, b in pairs}


def design(train):
    names, rows, cs = [], [], []
    for pk, v in lab.items():
        vc = pd.Series(v[train]).value_counts(); keep = vc[vc >= 200].index
        idx = {c: i + len(names) for i, c in enumerate(keep)}; names += list(keep)
        j = pd.Series(v).map(idx); m = j.notna().to_numpy(); rows.append(np.flatnonzero(m)); cs.append(j[m].astype(int).to_numpy())
    r = np.concatenate(rows); c = np.concatenate(cs)
    return sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(D), len(names))), names


def fit(X, m, lam):
    gm = G[m]; u, gi = np.unique(gm, return_inverse=True); n = len(u); Xm = X[m]; lp = np.log(p[m]); ym = y[m]

    def f(t):
        z = lp + Xm @ t; z = z - pd.Series(z).groupby(gi).transform('max').to_numpy(); e = np.exp(z); q = e / np.bincount(gi, e, n)[gi]
        return -np.log(q[ym == 1]).sum() / n + lam * (t ** 2).sum(), (Xm.T @ (q - ym)) / n + 2 * lam * t
    return minimize(f, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B').x


def adj(X, t):
    q = p * np.exp(X @ t); return q / gs(q)


def ci(d, m):
    du, ix = np.unique(day[m], return_inverse=True); a = np.bincount(ix, d[m], len(du)); b = np.bincount(ix, y[m], len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ b)
    return a.sum() / b.sum(), np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)


res = {}
for lam in (1e-3, 1e-4):
    out = []
    for tr, te in (('A', 'B'), ('B', 'A')):
        X, names = design(per == tr); t = fit(X, per == tr, lam); q = adj(X, t); m = per == te
        d = (-np.log(np.clip(q, 1e-12, 1)) + np.log(p)) * y; r = ci(d, m)
        top = lambda v: pd.DataFrame({'g': G[m], 'v': v[m], 'y': y[m]}).sort_values('v').groupby('g').tail(1)['y'].mean() * 100
        out.append(r[0]); print(f'λ={lam:g} {tr}で学んで{te}：マス {len(names)}・1着の当て分けの差 {r[0]:+.5f}（{r[1]:+.5f}〜{r[2]:+.5f}）・AIの1番手の1着 {top(p):.2f}% → {top(q):.2f}%')
        if lam == 1e-3: big = sorted(zip(names, t), key=lambda x: -abs(x[1]))[:8]; print('   大きい値', [(n_, round(float(v), 3)) for n_, v in big])
    res[lam] = out
ok2 = all(v <= -0.0005 for v in res[1e-3])
print('判断（λ=1e-3、両方の向きで −0.0005 以下か）：', '入れる候補（全部の期間で決め直して本番の試しへ）' if ok2 else '入れない')
# 数だけ：両方の期間で500頭以上のマスの 実際÷見込み（同じ向きで大きい順）
rows = []; nel = 0
for pk, v in lab.items():
    T_ = pd.DataFrame({'c': v, 'per': per, 'y': y, 'p': p}).groupby(['c', 'per']).agg(頭=('y', 'size'), 勝=('y', 'sum'), 見=('p', 'sum')).unstack('per')
    T_ = T_[(T_[('頭', 'A')] >= 500) & (T_[('頭', 'B')] >= 500)]; nel += len(T_)
    for c, r in T_.iterrows():
        ra, rb = r[('勝', 'A')] / r[('見', 'A')], r[('勝', 'B')] / r[('見', 'B')]
        if (ra - 1) * (rb - 1) > 0: rows.append((c, int(r[('頭', 'A')]), round(ra, 3), int(r[('頭', 'B')]), round(rb, 3), min(abs(np.log(ra)), abs(np.log(rb)))))
R = pd.DataFrame(rows, columns=['マス', '頭A', '実÷見A', '頭B', '実÷見B', 'k']).sort_values('k', ascending=False)
print('同じ向きに大きくずれたマス（両方500頭以上）上から10'); print(R.head(10).drop(columns='k').to_string(index=False))
print('両方500頭以上のマス', nel, '／同じ向き', len(R), '／両方で ±10% 以上同じ向き', int(((R['実÷見A'] - 1).abs().ge(0.1) & (R['実÷見B'] - 1).abs().ge(0.1)).sum()))
