# 地方の研究の下ごしらえ（NQ2・BR1・KS と同じ）：本番の作りの1着の見込み（2021〜2026年）を作る。
# 順を学ぶモデルは RT1 の材料入りの朝の形（nk_rt1_pred の pl_1_n_def）、HGB の3着内と着差は nk_m6b_pred、nar_fix.json の a・b・e、枠の付け直し、NQ1 の偏りの直しまで。
# 区分の元の列は nq2_h.csv.gz（nq2_h.py）。出馬表の列（騎手・調教師など）は data/race の月ごとの表から足す。
import glob, json, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/boat-oriten/chiho/jra'); import jk_q1
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']


def build(card_cols=(), jcol='pl_1_n_def'):
    NF = json.load(open('/home/claude/boat-oriten/chiho/an/nar_fix.json', encoding='utf-8'))
    rd = lambda pat, cols=None: pd.concat([pd.read_csv(f, dtype={k: str for k in K}, usecols=cols) for f in sorted(glob.glob(pat))], ignore_index=True)
    D = rd(f'{ST}/data/exp/nk_rt1_pred_*.csv.gz', K + ['馬番', '年', 'n', '勝', '3着内', '五場走数', 'pl_1_n_def', 'pl_3_n_def'] + ([jcol] if jcol not in ('pl_1_n_def',) else []))
    M6 = rd(f'{ST}/data/exp/nk_m6b_pred_*.csv.gz', K + ['馬番', 'h_EV', 'mg_EV'])
    HQ = pd.read_csv(f'{ST}/data/exp/nq2_h.csv.gz', dtype={k: str for k in K})
    for X in (D, M6, HQ): X['馬番'] = pd.to_numeric(X['馬番'], errors='coerce')
    HQ = HQ.drop(columns=[c for c in ('年', '予測', '五場走数') if c in HQ]).drop_duplicates(K + ['馬番'])
    D = D.merge(M6, on=K + ['馬番'], how='inner').merge(HQ, on=K + ['馬番'], how='left')
    HL = None
    if card_cols:
        HL = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬番'] + list(card_cols)) for f in sorted(glob.glob(f'{ST}/data/race/202[0-6]*/*horselist*.csv.gz'))], ignore_index=True)
        HL['馬番'] = pd.to_numeric(HL['馬番'], errors='coerce'); HL = HL.drop_duplicates(K + ['馬番'], keep='last')
        D = D.merge(HL, on=K + ['馬番'], how='left')
    D = D.sort_values(K + ['馬番']).reset_index(drop=True); D['g'] = D.groupby(K, sort=False).ngroup()
    ok = (D.groupby('g')['勝'].transform('sum') == 1) & (D.groupby('g')['g'].transform('size') == D['n'])
    D = D[ok].reset_index(drop=True); D['g'] = D.groupby(K, sort=False).ngroup(); G = D['g'].to_numpy(); NG = G.max() + 1
    gs = lambda v: np.bincount(G, v, NG)[G]
    n3 = lambda v: np.clip(v * np.minimum(3, D['n'].to_numpy()) / gs(v), 1e-4, 0.97)
    l1 = np.log(np.clip(D[jcol].to_numpy() / gs(D[jcol].to_numpy()), 1e-6, 1))
    hh = n3(D['h_EV'].to_numpy()); mm = D['mg_EV'].to_numpy() - gs(D['mg_EV'].to_numpy()) / np.bincount(G, minlength=NG)[G]
    s = NF['a'] * l1 + NF['b'] * np.log(hh) - NF['着差のモデル']['e'] * mm; s = s - pd.Series(s).groupby(G).transform('max').to_numpy()
    p = np.exp(s); p = p / gs(p)
    wk = pd.to_numeric(D['枠番'], errors='coerce'); wg = np.where(wk <= 2, '内', np.where(wk <= 6, '中', '外'))
    full = {'内': '内（1〜2枠）', '中': '中（3〜6枠）', '外': '外（7〜8枠）'}
    wm = pd.Series(D['競馬場'].to_numpy() + '・' + pd.Series(wg).map(full).to_numpy()).map(NF['枠の付け直し']['1着']).fillna(1.0).to_numpy().copy(); wm[wk.isna().to_numpy()] = 1.0
    p = p * wm; p = p / gs(p); p = jk_q1.apply(pd.Series(p), D, NF['偏りの直し']['値'], pd.Series(G), 'nar').to_numpy()
    D['p1'] = p; D['枠群'] = np.where(wk.isna(), '', wg)
    m3 = n3(np.where(D['五場走数'].to_numpy() == 0, hh, n3(D['pl_3_n_def'].to_numpy()))); D['p3'] = n3(m3 ** NF['c'] * np.exp(-NF['着差のモデル']['f'] * mm))
    return D, HL


class Fit:
    """本番の作りの見込み p に exp(Xθ) を掛けて足して1に直す形を、期間ごとに学んで別の期間に当てる"""
    def __init__(self, D, seed=1212):
        from scipy.optimize import minimize
        self.minimize = minimize; self.D = D; self.G = D['g'].to_numpy(); self.NG = self.G.max() + 1
        self.p = D['p1'].to_numpy(); self.y = D['勝'].to_numpy().astype(float)
        self.per = np.where(D['年'] <= 2023, 'A', 'B'); self.day = D['競走年月日'].astype(str).str[:8].to_numpy(); self.rng = np.random.default_rng(seed)

    def gs(self, v): return np.bincount(self.G, v, self.NG)[self.G]

    def fit(self, X, m, lam=1e-4):
        G, p, y = self.G, self.p, self.y; gm = G[m]; u, gi = np.unique(gm, return_inverse=True); n = len(u); Xm = X[m]; lp = np.log(p[m]); ym = y[m]

        def f(t):
            z = lp + Xm @ t; z = z - pd.Series(z).groupby(gi).transform('max').to_numpy(); e = np.exp(z); q = e / np.bincount(gi, e, n)[gi]
            return -np.log(q[ym == 1]).sum() / n + lam * (t ** 2).sum(), (Xm.T @ (q - ym)) / n + 2 * lam * t
        return self.minimize(f, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B').x

    def ci(self, d, m):
        du, ix = np.unique(self.day[m], return_inverse=True); a = np.bincount(ix, d[m], len(du)); b = np.bincount(ix, self.y[m], len(du))
        W = self.rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ b)
        return a.sum() / b.sum(), np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)

    def test(self, X, name, lam=1e-4, cols=None):
        res = []
        for tr, te in (('A', 'B'), ('B', 'A')):
            t = self.fit(X, self.per == tr, lam); q = self.p * np.exp(X @ t); q = q / self.gs(q); m = self.per == te
            r = self.ci((-np.log(q) + np.log(self.p)) * self.y, m); res.append(r)
            tt = dict(zip(cols, np.round(t, 3))) if cols else np.round(t, 3).tolist()
            print(f'{name} {tr}で学んで{te}：1着の当て分けの差 {r[0]:+.5f}（{r[1]:+.5f}〜{r[2]:+.5f}）・値 {tt}')
        ok = all(r[0] < 0 and r[2] < 0 for r in res); print('  判断：', 'AIの外に残っている' if ok else '入れない（AIの外には残っていない）'); return ok

    def ratio(self, lab, name):
        T = pd.DataFrame({'c': lab, 'per': self.per, 'y': self.y, 'p': self.p}).groupby(['c', 'per']).agg(頭=('y', 'size'), 勝=('y', 'sum'), 見=('p', 'sum'))
        T['実÷見'] = (T['勝'] / T['見']).round(3); T = T.reset_index().pivot(index='c', columns='per', values=['頭', '実÷見'])
        print(f'数だけ（{name}）'); print(T.to_string())
