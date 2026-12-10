# KH1：型（f）を AI の見込みに入れると、指数はもっと当たるか（検証計画 KH1。決めごとは数える前に書いた：634de28）
# 使い方：python3 kh1.py nar ／ python3 kh1.py jra
import os, glob, sys, json, numpy as np, pandas as pd
rng = np.random.default_rng(1210)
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
M = M[M.groupby('rid')['勝'].transform('sum') == 1].copy()          # 同着の無いレース
M['日'] = M[K[1] if WHO == 'nar' else '年月日'].astype(str).str.replace('-', '', regex=False).str[:8]
M['期'] = np.where(M['日'] <= '20231231', 'A', 'B')
M = M.sort_values(['rid']).reset_index(drop=True)
rid = M['rid'].to_numpy(); _, rix = np.unique(rid, return_inverse=True); NR = rix.max() + 1
n_r = np.bincount(rix); cap = np.minimum(3, n_r)[rix]
lp1 = np.log(np.clip(M[c1].to_numpy(float), 1e-6, None)); f = M['f'].to_numpy(float)
p3r = np.clip(M[c3].to_numpy(float), 1e-4, 0.97)
win = M['勝'].to_numpy(int); y3 = M['3着内'].to_numpy(int); per = M['期'].to_numpy(); day = M['日'].to_numpy()


def p1_of(b):
    s = lp1 + b * f; mx = np.full(NR, -np.inf); np.maximum.at(mx, rix, s); e = np.exp(s - mx[rix]); return e / np.bincount(rix, e)[rix]


def p3_of(g):
    lg = np.log(p3r / (1 - p3r)) + g * f; q = 1 / (1 + np.exp(-lg)); return np.clip(q * cap / np.bincount(rix, q)[rix], 1e-4, 0.97)


ll1 = lambda p: -np.log(np.clip(p, 1e-9, None)) * win            # 勝ち馬の行だけ値（レースごとに1つ）
ll3 = lambda q: -(y3 * np.log(q) + (1 - y3) * np.log(1 - q))
G = np.round(np.arange(-1.0, 2.0001, 0.05), 2)


def fit(fun, loss, m, unit):
    best = None
    for g in G:
        v = loss(fun(g))[m].sum() / unit[m].sum()
        if best is None or v < best[1]: best = (g, v)
    return best[0]


def boot_diff(d, u, m):
    du, ix = np.unique(day[m], return_inverse=True)
    a = np.bincount(ix, d[m], len(du)); b = np.bincount(ix, u[m], len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ b)
    return a.sum() / b.sum(), np.percentile(r, 2.5), np.percentile(r, 97.5)


print(f'==== {"地方5場（N6）" if WHO == "nar" else "中央（M8）"}：{NR:,}レース・{len(M):,}頭（A {len(np.unique(rid[per == "A"])):,}・B {len(np.unique(rid[per == "B"])):,}レース） ====')
base1, base3 = p1_of(0.0), p3_of(0.0); out = {}
for nm, fun, loss, base, unit in (('1着（指数）', p1_of, ll1, base1, win.astype(float)), ('3着内（並び）', p3_of, ll3, base3, np.ones(len(M)))):
    res = []
    for tr, te in (('A', 'B'), ('B', 'A')):
        g = fit(fun, loss, per == tr, unit); new = fun(g); m = per == te
        d = loss(new) - loss(base); r, lo, hi = boot_diff(d, unit, m)
        res.append((tr, te, g, r, lo, hi)); out[(nm, tr)] = g
        print(f' {nm}：{tr}で決めた値 {g:+.2f} を {te} に当てる → 当て分けの差 {r * 1000:+.2f}（1000倍。95%幅 {lo * 1000:+.2f}〜{hi * 1000:+.2f}）・今の当て分け {loss(base)[m].sum() / unit[m].sum():.4f}')
    ok = all(x[5] < 0 for x in res) and np.sign(res[0][2]) == np.sign(res[1][2]) and res[0][2] != 0
    print(f'  判断：{"入れる" if ok else "入れない"}')

# 数だけ：入れ替わり（B に A で決めた β・γ を当てた時）
for tr, te in (('A', 'B'), ('B', 'A')):
    m = per == te; b = out[('1着（指数）', tr)]; g = out[('3着内（並び）', tr)]
    D = pd.DataFrame({'rid': rid, 'p0': base1, 'p1': p1_of(b), 'q0': base3, 'q1': p3_of(g), 'w': win, 'y3': y3})[m]
    i0 = D.groupby('rid')['p0'].idxmax(); i1 = D.groupby('rid')['p1'].idxmax(); chg = i0 != i1
    print(f' 数だけ（{tr}の値を{te}に）：指数の1位が入れ替わる {int(chg.sum()):,}／{len(i0):,}レース（{chg.mean() * 100:.1f}%）。そこで前の1位の1着 {int(D.loc[i0[chg], "w"].sum())}・新しい1位の1着 {int(D.loc[i1[chg], "w"].sum())}。'
          f'1位の1着の率 今 {D.loc[i0, "w"].mean() * 100:.1f}% → {D.loc[i1, "w"].mean() * 100:.1f}%', end='')
    D['r0'] = D.groupby('rid')['q0'].rank(ascending=False, method='first'); D['r1'] = D.groupby('rid')['q1'].rank(ascending=False, method='first')
    print(f'／3着内の上位3頭の3着内 今 {int(D.loc[D["r0"] <= 3, "y3"].sum()):,} → {int(D.loc[D["r1"] <= 3, "y3"].sum()):,}')

if WHO == 'nar':      # 数だけ：前向き（一覧の p1・f。本番の直しの入った数）。B で決めた β を当てる
    b = out[('1着（指数）', 'B')]; rows = []
    for fj in sorted(glob.glob(f'{ST}/data/picks/2???????.json')):
        dd = os.path.basename(fj)[:8]; hp = f'{ST}/data/daily/{dd}/race_horselist.csv.gz'
        if dd < '20261118' or not os.path.exists(hp): continue
        H = pd.read_csv(hp, dtype=str, keep_default_na=False); fin = {}
        for k, g in H.groupby(['競馬場', 'レース番号']):
            fin[(k[0], int(k[1]))] = dict(zip(pd.to_numeric(g['馬番'], errors='coerce'), pd.to_numeric(g['着順'], errors='coerce')))
        for r in json.load(open(fj, encoding='utf-8')).get('レース', []):
            fr = fin.get((r['場'], int(r['R'])))
            if not fr: continue
            hs = [h for h in r['馬'] if fr.get(h['馬番']) == fr.get(h['馬番']) and h.get('p1') is not None and h.get('f') is not None]
            if len(hs) < 5 or sum(fr[h['馬番']] == 1 for h in hs) != 1: continue
            p = np.array([h['p1'] for h in hs]); p = p / p.sum(); ff = np.array([h['f'] for h in hs]); q = p * np.exp(b * ff); q = q / q.sum()
            w = np.array([fr[h['馬番']] == 1 for h in hs])
            rows.append((dd, -np.log(p[w][0]), -np.log(q[w][0]), int(w[np.argmax(p)]), int(w[np.argmax(q)])))
    F = pd.DataFrame(rows, columns=['日', 'l0', 'l1', 'w0', 'w1'])
    print(f' 前向き（{F["日"].min()}〜{F["日"].max()}・{len(F)}レース、β {b:+.2f}）：当て分け 今 {F["l0"].mean():.4f} → {F["l1"].mean():.4f}（差 {(F["l1"] - F["l0"]).mean() * 1000:+.1f}）・1位の1着 {F["w0"].sum()} → {F["w1"].sum()}')
