# BR1：馬のバイオリズム（生まれた日からの 23・28・33日の周期）と調子の波（前の走りで見込みより走ったか）が、AIの外に残っているか（検証計画 BR1。決めごとは数える前に書いた：d621281）
import glob, json, sys, numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, '/home/claude/boat-oriten/chiho/jra'); import jk_q1
rng = np.random.default_rng(1212)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']
NF = json.load(open('/home/claude/boat-oriten/chiho/an/nar_fix.json', encoding='utf-8'))
rd = lambda pat, cols=None: pd.concat([pd.read_csv(f, dtype={k: str for k in K}, usecols=cols) for f in sorted(glob.glob(pat))], ignore_index=True)
D = rd(f'{ST}/data/exp/nk_rt1_pred_*.csv.gz', K + ['馬番', '年', 'n', '勝', '3着内', '五場走数', 'pl_1_n_def', 'pl_3_n_def'])
M6 = rd(f'{ST}/data/exp/nk_m6b_pred_*.csv.gz', K + ['馬番', 'h_EV', 'mg_EV'])
HQ = pd.read_csv(f'{ST}/data/exp/nq2_h.csv.gz', dtype={k: str for k in K})
HL = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬番', '馬名', '生年月日']) for f in sorted(glob.glob(f'{ST}/data/race/202[0-6]*/*horselist*.csv.gz'))], ignore_index=True)
for X in (D, M6, HQ, HL): X['馬番'] = pd.to_numeric(X['馬番'], errors='coerce')
HQ = HQ.drop(columns=[c for c in ('年', '予測', '五場走数') if c in HQ]).drop_duplicates(K + ['馬番']); HL = HL.drop_duplicates(K + ['馬番'], keep='last')
D = D.merge(M6, on=K + ['馬番'], how='inner').merge(HQ, on=K + ['馬番'], how='left').merge(HL, on=K + ['馬番'], how='left')
D = D.sort_values(K + ['馬番']).reset_index(drop=True); D['g'] = D.groupby(K, sort=False).ngroup()
ok = (D.groupby('g')['勝'].transform('sum') == 1) & (D.groupby('g')['g'].transform('size') == D['n'])
D = D[ok].reset_index(drop=True); D['g'] = D.groupby(K, sort=False).ngroup(); G = D['g'].to_numpy(); NG = G.max() + 1
gs = lambda v: np.bincount(G, v, NG)[G]
n3 = lambda v: np.clip(v * np.minimum(3, D['n'].to_numpy()) / gs(v), 1e-4, 0.97)
# 本番の作りの1着（NQ2 と同じ）と、本番に近い作りの3着内
l1 = np.log(np.clip(D['pl_1_n_def'].to_numpy() / gs(D['pl_1_n_def'].to_numpy()), 1e-6, 1))
hh = n3(D['h_EV'].to_numpy()); mm = D['mg_EV'].to_numpy() - gs(D['mg_EV'].to_numpy()) / np.bincount(G, minlength=NG)[G]
s = NF['a'] * l1 + NF['b'] * np.log(hh) - NF['着差のモデル']['e'] * mm; s = s - pd.Series(s).groupby(G).transform('max').to_numpy()
p = np.exp(s); p = p / gs(p)
wk = pd.to_numeric(D['枠番'], errors='coerce'); wg = np.where(wk <= 2, '内（1〜2枠）', np.where(wk <= 6, '中（3〜6枠）', '外（7〜8枠）'))
wm = pd.Series(D['競馬場'].to_numpy() + '・' + wg).map(NF['枠の付け直し']['1着']).fillna(1.0).to_numpy().copy(); wm[wk.isna().to_numpy()] = 1.0
p = p * wm; p = p / gs(p); p = jk_q1.apply(pd.Series(p), D, NF['偏りの直し']['値'], pd.Series(G), 'nar').to_numpy(); D['p1'] = p
m3 = n3(np.where(D['五場走数'].to_numpy() == 0, hh, n3(D['pl_3_n_def'].to_numpy()))); D['p3'] = n3(m3 ** NF['c'] * np.exp(-NF['着差のモデル']['f'] * mm))
y = D['勝'].to_numpy().astype(float); per = np.where(D['年'] <= 2023, 'A', 'B'); day = D['競走年月日'].astype(str).str[:8].to_numpy()
print(f'{NG:,}レース・{len(D):,}頭。生年月日が無い {int(D["生年月日"].isna().sum())}頭')
# (1) 生まれた日からの周期
dd = (pd.to_datetime(D['競走年月日'].astype(str).str[:8], format='%Y%m%d') - pd.to_datetime(D['生年月日'], format='%Y%m%d', errors='coerce')).dt.days.to_numpy().astype(float)
okb = ~np.isnan(dd); dd = np.nan_to_num(dd)
BIO = np.column_stack([f(2 * np.pi * dd / P) * okb for P in (23, 28, 33) for f in (np.sin, np.cos)])
# (2) 調子の波：前の5場のレースで 3着内−見込み
D['馬'] = D['馬名'].fillna('') + '|' + D['生年月日'].fillna(''); D['i'] = np.arange(len(D))
S = D[D['馬名'].notna()].sort_values(['馬', '競走年月日', 'レース番号']).copy(); S['r'] = S['3着内'] - S['p3']
gh = S.groupby('馬', sort=False)['r']; S['prev1'] = gh.shift(1); S['mean3'] = gh.transform(lambda v: v.shift(1).rolling(3, min_periods=1).mean())
prev1 = np.full(len(D), np.nan); mean3 = np.full(len(D), np.nan); prev1[S['i'].to_numpy()] = S['prev1'].to_numpy(); mean3[S['i'].to_numpy()] = S['mean3'].to_numpy()
miss = np.isnan(prev1).astype(float); FORM = np.column_stack([np.nan_to_num(prev1), np.nan_to_num(mean3), miss])
print('前の5場のレースがある馬', f'{(1 - miss.mean()) * 100:.1f}%')


def fit(X, m):
    gm = G[m]; u, gi = np.unique(gm, return_inverse=True); n = len(u); Xm = X[m]; lp = np.log(p[m]); ym = y[m]

    def f(t):
        z = lp + Xm @ t; z = z - pd.Series(z).groupby(gi).transform('max').to_numpy(); e = np.exp(z); q = e / np.bincount(gi, e, n)[gi]
        return -np.log(q[ym == 1]).sum() / n + 1e-6 * (t ** 2).sum(), (Xm.T @ (q - ym)) / n + 2e-6 * t
    return minimize(f, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B').x


def ci(d, m):
    du, ix = np.unique(day[m], return_inverse=True); a = np.bincount(ix, d[m], len(du)); b = np.bincount(ix, y[m], len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ b)
    return a.sum() / b.sum(), np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)


for nm, X in (('(1) 生まれた日からの周期（23・28・33日）', BIO), ('(2) 調子の波（前の1走・前の3走の平均）', FORM)):
    res = []
    for tr, te in (('A', 'B'), ('B', 'A')):
        t = fit(X, per == tr); q = p * np.exp(X @ t); q = q / gs(q); m = per == te
        r = ci((-np.log(q) + np.log(p)) * y, m); res.append(r)
        print(f'{nm} {tr}で学んで{te}：1着の当て分けの差 {r[0]:+.5f}（{r[1]:+.5f}〜{r[2]:+.5f}）・値 {np.round(t, 3).tolist()}')
    print('  判断：', 'ある（AIの外に残っている）' if all(r[0] < 0 and r[2] < 0 for r in res) else '無い')
# 数だけ：前走の値を5つに分けた、次のレースの1着の実際÷見込み
has = miss == 0; qcut = pd.qcut(prev1[has], 5, labels=False, duplicates='drop')
T = pd.DataFrame({'q': qcut, 'per': per[has], 'y': y[has], 'p': p[has], 'v': prev1[has]}).groupby(['q', 'per']).agg(頭=('y', 'size'), 勝=('y', 'sum'), 見=('p', 'sum'), 平均=('v', 'mean')).reset_index()
T['実÷見'] = (T['勝'] / T['見']).round(3); print(T.pivot(index='q', columns='per', values=['平均', '頭', '実÷見']).round(3).to_string())
