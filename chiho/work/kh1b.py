# KH1 の確かめ（数だけ。数える前には書いていない）：型の効き目は、見込みの「とがり方」の直し（本番の a・c のような直し）と別の物か。
# 1着：p1' ∝ p1^τ × exp(β×f) と p1^τ だけ。3着内：p3' ∝ p3^c × exp(γ×f)（足して min(3,頭数)、上は0.97）と p3^c だけ。
# 片方の期で決め、もう片方の期で「f を足した分」だけの差を見る。前向き（本番の数）も見る。使い方：python3 kh1b.py nar ／ jra
import os, glob, sys, json, numpy as np, pandas as pd
from scipy.optimize import minimize
rng = np.random.default_rng(1211)
ST = '/home/claude/chiho-keiba'; WHO = sys.argv[1] if len(sys.argv) > 1 else 'nar'
if WHO == 'nar':
    K = ['競馬場', '競走年月日', 'レース番号']; fa, fz = f'{ST}/data/exp/nk_m6_pred_*.csv.gz', f'{ST}/data/exp/nk_z2r_pred_*.csv.gz'; c1, c3 = 'pl_1_EV', 'pl_3_EV'
else:
    K = ['年月日', '場', 'R']; fa, fz = f'{ST}/jra/exp/m8_pred_*.csv.gz', f'{ST}/jra/exp/z2r_pred_*.csv.gz'; c1, c3 = 'p1_EV', 'p3_EV'
rd = lambda pat, cols: pd.concat([pd.read_csv(f, dtype={k: str for k in K}, usecols=lambda c: c in cols) for f in sorted(glob.glob(pat))], ignore_index=True)
A = rd(fa, K + ['馬番', '勝', '3着内', c1, c3]); Z = rd(fz, K + ['馬番', 'f'])
M = A.merge(Z, on=K + ['馬番'], how='inner'); M = M[M[c1].notna() & M[c3].notna() & M['f'].notna()].copy()
M['rid'] = M.groupby(K, sort=False).ngroup()
na = A.groupby(K).size().rename('na'); nz = Z.groupby(K).size().rename('nz')
M = M.join(na, on=K).join(nz, on=K); M['nm'] = M.groupby('rid')['rid'].transform('size'); M = M[(M['nm'] == M['na']) & (M['nm'] == M['nz']) & (M['nm'] >= 5)].copy()
M['勝'] = pd.to_numeric(M['勝'], errors='coerce').fillna(0).astype(int); M['3着内'] = pd.to_numeric(M['3着内'], errors='coerce').fillna(0).astype(int)
M = M[M.groupby('rid')['勝'].transform('sum') == 1].copy()
M['日'] = M[K[1] if WHO == 'nar' else '年月日'].astype(str).str.replace('-', '', regex=False).str[:8]
M['期'] = np.where(M['日'] <= '20231231', 'A', 'B')


class Races:
    def __init__(s, rid, lp1, lp3, f, win, y3, day):
        _, s.rix = np.unique(rid, return_inverse=True); s.NR = s.rix.max() + 1
        s.cap = np.minimum(3, np.bincount(s.rix))[s.rix]; s.lp1, s.lp3, s.f, s.win, s.y3, s.day = lp1, lp3, f, win, y3, day

    def p1(s, t, b):
        v = t * s.lp1 + b * s.f; mx = np.full(s.NR, -np.inf); np.maximum.at(mx, s.rix, v); e = np.exp(v - mx[s.rix]); return e / np.bincount(s.rix, e)[s.rix]

    def p3(s, c, g):
        e = np.exp(c * s.lp3 + g * s.f); return np.clip(e * s.cap / np.bincount(s.rix, e)[s.rix], 1e-4, 0.97)

    def l1(s, p): return -np.log(np.clip(p, 1e-9, None)) * s.win
    def l3(s, q): return -(s.y3 * np.log(q) + (1 - s.y3) * np.log(1 - q))


def mk(D): return Races(D['rid'].to_numpy(), np.log(np.clip(D['P1'].to_numpy(float), 1e-6, None)), np.log(np.clip(D['P3'].to_numpy(float), 1e-4, 0.97)), D['f'].to_numpy(float), D['勝'].to_numpy(int), D['3着内'].to_numpy(int), D['日'].to_numpy())


def fit(R, kind, use_f):
    if kind == 1: obj = lambda x: R.l1(R.p1(x[0], x[1] if use_f else 0.0)).sum() / R.NR
    else: obj = lambda x: R.l3(R.p3(x[0], x[1] if use_f else 0.0)).mean()
    r = minimize(obj, [1.0, 0.0], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-8, maxiter=400)); return r.x if use_f else np.array([r.x[0], 0.0])


def diff_ci(R, kind, x0, x1):
    if kind == 1: d = R.l1(R.p1(*x1)) - R.l1(R.p1(*x0)); u = R.win.astype(float)
    else: d = R.l3(R.p3(*x1)) - R.l3(R.p3(*x0)); u = np.ones(len(d))
    du, ix = np.unique(R.day, return_inverse=True); a = np.bincount(ix, d, len(du)); b = np.bincount(ix, u, len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ b)
    return a.sum() / b.sum() * 1000, np.nanpercentile(r, 2.5) * 1000, np.nanpercentile(r, 97.5) * 1000


M = M.rename(columns={c1: 'P1', c3: 'P3'}); M['P1'] = M['P1'] / M.groupby('rid')['P1'].transform('sum')
RS = {g: mk(M[M['期'] == g]) for g in 'AB'}
print(f'==== {"地方5場（N6）" if WHO == "nar" else "中央（M8）"}：見込みのとがり方を直したうえで、f を足した分 ====')
X = {}
for kind, nm in ((1, '1着'), (3, '3着内')):
    for tr, te in (('A', 'B'), ('B', 'A')):
        x0 = fit(RS[tr], kind, False); x1 = fit(RS[tr], kind, True); X[(kind, tr)] = (x0, x1)
        r, lo, hi = diff_ci(RS[te], kind, x0, x1)
        lab = 'τ' if kind == 1 else 'c'; gl = 'β' if kind == 1 else 'γ'
        print(f' {nm}：{tr}で決める（直しだけ {lab}={x0[0]:.3f}／f も {lab}={x1[0]:.3f}・{gl}={x1[1]:+.3f}）→ {te}で f を足した分の差 {r:+.2f}（1000倍。95%幅 {lo:+.2f}〜{hi:+.2f}）')

# 前向き（本番の数：一覧の p1・三着内・f）。B で決めた値（直し＋f）と（直しだけ）を、本番の数にそのまま f の分だけ当てる：p1 × exp(β f)、p3 × exp(γ f)
rows = []
if WHO == 'nar':
    for fj in sorted(glob.glob(f'{ST}/data/picks/2???????.json')):
        dd = os.path.basename(fj)[:8]; hp = f'{ST}/data/daily/{dd}/race_horselist.csv.gz'
        if dd < '20261118' or not os.path.exists(hp): continue
        H = pd.read_csv(hp, dtype=str, keep_default_na=False)
        fin = {(k[0], int(k[1])): dict(zip(pd.to_numeric(g['馬番'], errors='coerce'), pd.to_numeric(g['着順'], errors='coerce'))) for k, g in H.groupby(['競馬場', 'レース番号'])}
        for r in json.load(open(fj, encoding='utf-8')).get('レース', []):
            fr = fin.get((r['場'], int(r['R']))) or {}
            for h in r['馬']:
                v = fr.get(h['馬番'])
                if v == v and v is not None and h.get('p1') is not None and h.get('f') is not None: rows.append((f"{dd}{r['場']}{r['R']}", dd, h['p1'], h['三着内'] / 100, h['f'], int(v == 1), int(v <= 3)))
else:
    HH = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in glob.glob(f'{ST}/jra/data/2026/*_horses.csv.gz')], ignore_index=True)
    fin = {(k[0], k[1], int(k[2])): dict(zip(pd.to_numeric(g['馬番'], errors='coerce'), pd.to_numeric(g['着順'], errors='coerce'))) for k, g in HH[HH['年月日'] >= '20261031'].groupby(['年月日', '場', 'R'])}
    for fj in sorted(glob.glob(f'{ST}/data/picks/2*_jra.json')):
        dd = os.path.basename(fj)[:8]
        for r in json.load(open(fj, encoding='utf-8')).get('レース', []):
            fr = fin.get((dd, r['場'], int(r['R']))) or {}
            for h in r['馬']:
                v = fr.get(h['馬番'])
                if v == v and v is not None and h.get('p1') is not None and h.get('f') is not None: rows.append((f"{dd}{r['場']}{r['R']}", dd, h['p1'], h['三着内'] / 100, h['f'], int(v == 1), int(v <= 3)))
F = pd.DataFrame(rows, columns=['rid', '日', 'P1', 'P3', 'f', '勝', '3着内'])
F = F[F.groupby('rid')['rid'].transform('size') >= 5]; F = F[F.groupby('rid')['勝'].transform('sum') == 1].copy()
F['P1'] = F['P1'] / F.groupby('rid')['P1'].transform('sum'); F['P3'] = F['P3'].clip(0.005, 0.97)
RF = mk(F)
for kind, nm in ((1, '1着'), (3, '3着内')):
    x0, x1 = X[(kind, 'B')]; g = x1[1]
    r, lo, hi = diff_ci(RF, kind, np.array([1.0, 0.0]), np.array([1.0, g]))
    gl = 'β' if kind == 1 else 'γ'
    print(f' 前向き（本番の数、{F["日"].min()}〜{F["日"].max()}・{RF.NR}レース）{nm}：{gl}={g:+.3f} を足すと差 {r:+.2f}（95%幅 {lo:+.2f}〜{hi:+.2f}）')
PRE = {'nar': (0.20, -0.40), 'jra': (0.20, -0.40)}[WHO]      # KH1 の決めごとどおり B で決めた値（kh1.py の出力）
for kind, nm, g in ((1, '1着', PRE[0]), (3, '3着内', PRE[1])):
    r, lo, hi = diff_ci(RF, kind, np.array([1.0, 0.0]), np.array([1.0, g]))
    print(f' 前向き（本番の数）{nm}：KH1 で B に決めた {"β" if kind == 1 else "γ"}={g:+.2f} をそのまま足すと差 {r:+.2f}（95%幅 {lo:+.2f}〜{hi:+.2f}）')
