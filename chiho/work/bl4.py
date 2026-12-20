# BL4：AIと単勝オッズの食い違いで単勝を買う形（BL3）を、2026年3〜11月の地方の確定オッズで確かめる（検証計画 BL4。決めごとは数える前に書いた：162941d）。AIの作りは wd10.py と同じ
import glob, json, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/boat-oriten/chiho/jra'); import jk_wide
from nqbase import build, ST, K
AN = '/home/claude/boat-oriten/chiho/an'; V = json.load(open(f'{AN}/nar_fix.json', encoding='utf-8'))['体の大きさの直し']['値']
WC = json.load(open(f'{AN}/wide_calib.json', encoding='utf-8'))
WD8 = dict(c=0.3397, a=0.5826, b=0.5940); WD9 = dict(c=0.4509, ai=0.4785, ww=0.1531, w3=0.5749)
L = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
rng = np.random.default_rng(1220)
D, _ = build()
D = D[(D['競走年月日'].astype(str) >= '20260301') & (D['競走年月日'].astype(str) <= '20261130')].copy()
H = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬番', '馬名', '生年月日', '馬体重', '負担重量']) for f in sorted(glob.glob(f'{ST}/data/race/202*/*horselist*.csv.gz'))], ignore_index=True)
H['馬番'] = pd.to_numeric(H['馬番'], errors='coerce'); H = H.drop_duplicates(K + ['馬番'], keep='last')
H['w'] = pd.to_numeric(H['馬体重'], errors='coerce'); H['斤'] = pd.to_numeric(H['負担重量'], errors='coerce')
H['馬'] = H['馬名'] + '|' + H['生年月日']; H = H.sort_values(['馬', '競走年月日', 'レース番号']); H['前体重'] = H.groupby('馬')['w'].shift(1)
for c in K: D[c] = D[c].astype(str); H[c] = H[c].astype(str)
D = D.merge(H[K + ['馬番', '前体重', '斤']], on=K + ['馬番'], how='left')
w0 = D['前体重'].to_numpy(); r = D['斤'].to_numpy() / w0
lw = np.select([np.isnan(w0), w0 < 420, w0 < 450, w0 < 480, w0 < 510], ['無い', '〜420', '420〜450', '450〜480', '480〜510'], '510〜')
lr = np.select([np.isnan(r), r < 0.11, r < 0.12, r < 0.13], ['無い', '〜0.11', '0.11〜0.12', '0.12〜0.13'], '0.13〜')
D['p'] = D['p1'].to_numpy() * np.exp([V.get('体重・' + a, 0.0) + V.get('斤量比・' + b, 0.0) for a, b in zip(lw, lr)])

from scipy.optimize import minimize
O = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(f'{ST}/data/odds/2026*/*_odds.csv.gz'))], ignore_index=True)
O = O[O['賭式'] == '単勝'].copy(); O['n'] = pd.to_numeric(O['番号1'], errors='coerce'); O['o'] = pd.to_numeric(O['オッズ'], errors='coerce')
O['R'] = pd.to_numeric(O['レース番号'], errors='coerce'); O = O.dropna(subset=['n', 'o', 'R']); O = O[O['o'] > 0].drop_duplicates(['競馬場', '競走年月日', 'R', 'n'], keep='last')
OD = {(a, str(b), int(c)): dict(zip(g['n'].astype(int), g['o'])) for (a, b, c), g in O.groupby(['競馬場', '競走年月日', 'R'])}
P = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(f'{ST}/data/race/2026*/01_*payback*.csv.gz'))], ignore_index=True)
P['R'] = pd.to_numeric(P['レース番号'], errors='coerce'); P = P.dropna(subset=['R']).drop_duplicates(['競馬場', '競走年月日', 'R'], keep='last')
PY = {}
for a, b, c, w, y in zip(P['競馬場'], P['競走年月日'], P['R'], P['単勝組番'], P['単勝払戻金（円）']):
    try: PY[(a, str(b), int(c))] = (int(float(w)), float(str(y).replace(',', '')))
    except (TypeError, ValueError): pass
rows = []
for k, g in D.groupby(K):
    kk = (k[0], str(k[1]), int(float(k[2]))); od = OD.get(kk); py = PY.get(kk)
    if od is None or py is None or len(g) < 5: continue
    nums = g['馬番'].astype(int).to_numpy(); ok = np.array([n in od for n in nums])
    if ok.sum() < 5 or py[0] not in set(nums[ok]): continue
    nums = nums[ok]; ai = g['p'].to_numpy()[ok]; ai = np.clip(ai, 1e-6, None); ai = ai / ai.sum(); o = np.array([od[n] for n in nums]); mk = (1 / o) / (1 / o).sum()
    for n, a_, m_, o_ in zip(nums, ai, mk, o): rows.append((kk[1], f'{kk[0]}{kk[2]}', n, np.log(a_), np.log(m_), o_, float(n == py[0]), py[1] if n == py[0] else 0.0))
X = pd.DataFrame(rows, columns=['日', 'レース', '馬番', 'la', 'lm', 'o', 'win', '払戻']); X['期'] = np.where(X['日'] <= '20260731', '前半', '後半')
X = X.sort_values(['期', '日', 'レース', '馬番']).reset_index(drop=True)
def arrays(S):
    rid = pd.factorize(S['日'] + S['レース'])[0]; st = np.r_[0, np.flatnonzero(np.diff(rid)) + 1]
    return S['la'].to_numpy(), S['lm'].to_numpy(), S['win'].to_numpy(), rid, st
def race_ll(prm, A):
    la, lm, w, rid, st = A; s = prm[0] * la + prm[1] * lm; mx = np.maximum.reduceat(s, st); z = np.log(np.add.reduceat(np.exp(s - mx[rid]), st)) + mx
    return np.add.reduceat(s * w, st) - z            # レースごとの log q（勝ち馬）
def fit(A, free_a=True):
    f = (lambda t: -race_ll(t, A).mean()) if free_a else (lambda t: -race_ll([0.0, t[0]], A).mean())
    r = minimize(f, [0.3, 0.8] if free_a else [1.0], method='L-BFGS-B'); return list(r.x) if free_a else [0.0, r.x[0]]
def qof(prm, A):
    la, lm, w, rid, st = A; s = prm[0] * la + prm[1] * lm; mx = np.maximum.reduceat(s, st); e = np.exp(s - mx[rid]); return e / np.add.reduceat(e, st)[rid]
rng = np.random.default_rng(1221); out = {}
H = {h: X[X['期'] == h].reset_index(drop=True) for h in ('前半', '後半')}; AR = {h: arrays(H[h]) for h in H}
for tr, te in (('前半', '後半'), ('後半', '前半')):
    pc, pm = fit(AR[tr]), fit(AR[tr], False)
    lc, lmk = -race_ll(pc, AR[te]), -race_ll(pm, AR[te]); S = H[te]; days = S.groupby(pd.factorize(S['日'] + S['レース'])[0])['日'].first().to_numpy()
    du, ix = np.unique(days, return_inverse=True); Wb = rng.poisson(1.0, (2000, len(du))).astype(float); d = np.bincount(ix, lc - lmk, len(du)); n = np.bincount(ix, None, len(du))
    bs = (Wb @ d) / (Wb @ n)
    print(f'(1) {tr}で決めて{te}に当てる：{len(lc):,}レース・AI α={pc[0]:.3f}・市場 β={pc[1]:.3f}（市場だけ β={pm[1]:.3f}）。当て分け 合わせた {lc.mean():.5f}・市場だけ {lmk.mean():.5f}・差 {(lc - lmk).mean():+.5f}（95%幅 {np.percentile(bs, 2.5):+.5f}〜{np.percentile(bs, 97.5):+.5f}）')
    out[te] = pc
def pay(S, sel, nm):
    g = S[sel]; du, ix = np.unique(g['日'].to_numpy(), return_inverse=True); Wb = rng.poisson(1.0, (2000, len(du))).astype(float)
    bs = (Wb @ np.bincount(ix, g['払戻'].to_numpy(), len(du))) / (Wb @ np.bincount(ix, None, len(du)))
    print(f'    {nm}：{len(g):,}頭・1着 {int(g["win"].sum())}（{g["win"].mean() * 100:.1f}%）・市場の見込みの和 {np.exp(g["lm"]).sum():.1f}・払戻の割合 {g["払戻"].mean():.1f}%（95%幅 {np.percentile(bs, 2.5):.1f}〜{np.percentile(bs, 97.5):.1f}）')
for h in ('前半', '後半'):
    S = H[h]; A = AR[h]; mk = np.exp(S['lm'].to_numpy()); band = (S['o'] >= 3) & (S['o'] <= 20)
    print(f'(2) {h}（{S["日"].nunique()}日・{S.groupby(["日", "レース"]).ngroups}レース）')
    q = qof(out[h], A); pay(S, ((q / mk) >= 1.3) & band, f'BL3 の選び方（反対の半分の α={out[h][0]:.3f}・β={out[h][1]:.3f}）')
    q = qof([0.447, 0.757], A); pay(S, ((q / mk) >= 1.3) & band, '参考：BL3 の固定の重み（0.447・0.757）')
    pay(S, band, '参考：3〜20倍を全部')
