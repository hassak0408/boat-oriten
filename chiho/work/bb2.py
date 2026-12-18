# BB2：重・不良などで1着の見込みのとがり方を直す（検証計画 BB2。決めごとは数える前に書いた：bab3382）。材料の作りは bb1.py と同じ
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

RL = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬場']) for f in sorted(glob.glob(f'{ST}/data/race/20*/00_*racelist*.csv.gz'))], ignore_index=True).drop_duplicates(K, keep='last')
D2 = D[K].copy()
for c in K: D2[c] = D2[c].astype(str); RL[c] = RL[c].astype(str)
baba = D2.merge(RL, on=K, how='left')['馬場'].fillna('').to_numpy()
win = (fin == 1).astype(float); top3 = (fin <= 3).astype(float); ok = ~np.isnan(fin)
rk = pd.Series(p).groupby(G).rank(ascending=False, method='first').to_numpy()

from scipy.optimize import minimize as _min
ST3 = ('稍重', '重', '不良')
lp = np.log(np.clip(p, 1e-12, 1))
gi = G.astype(np.int64)
# レースごとの勝った馬（1頭だけのレース）
wins = pd.DataFrame({'g': gi, 'w': win, 'ok': ok}).groupby('g').agg(nw=('w', 'sum'), allok=('ok', 'all'))
good_r = wins.index[(wins['nw'] == 1) & wins['allok']].to_numpy()
inr = np.isin(gi, good_r)
rb = pd.Series(baba).groupby(gi).first()      # レースの馬場
rper = pd.Series(per).groupby(gi).first(); rday = pd.Series(day).groupby(gi).first()
def tau_vec(t):
    tv = np.ones(len(p))
    for k, st in enumerate(ST3): tv[baba == st] = t[k]
    return tv
def race_ll(t, m):
    """m（馬の印）の中のレースごとの log p′(勝った馬)"""
    z = tau_vec(t) * lp; z = np.where(m, z, -np.inf)
    zmax = pd.Series(z).groupby(gi).transform('max').to_numpy()
    e = np.where(m, np.exp(z - zmax), 0.0)
    lse = np.log(np.bincount(gi, e, gi.max() + 1))[gi] + zmax
    llw = np.where(m & (win == 1), z - lse, 0.0)
    return pd.Series(llw).groupby(gi).sum()
for tr, te in (('A', 'B'), ('B', 'A')):
    mtr = inr & (per == tr); mte = inr & (per == te)
    f = lambda t: -race_ll(t, mtr).sum()
    t = _min(f, np.array([1.0, 1.0, 1.0]), method='Nelder-Mead', options={'xatol': 1e-3, 'fatol': 1e-3, 'maxiter': 200}).x
    l1 = race_ll(t, mte); l0 = race_ll(np.ones(3), mte)
    rs = [r for r in l1.index if r in set(good_r) and rper.get(r) == te]
    d = -(l1.loc[rs] - l0.loc[rs]).to_numpy()
    dd = rday.loc[rs].to_numpy(); du, ix = np.unique(dd, return_inverse=True)
    W = rng.poisson(1.0, (2000, len(du))).astype(float); bs = (W @ np.bincount(ix, d, len(du))) / (W @ np.bincount(ix, None, len(du)))
    print(f'{tr}→{te}：τ（稍重・重・不良）{np.round(t, 3).tolist()}  1レースの対数損失の差 {d.mean():+.5f}（{np.percentile(bs, 2.5):+.5f}〜{np.percentile(bs, 97.5):+.5f}）・{len(rs)}レース')
    # 数だけ：直したあとの 1番手の1着の実際÷見込み（状態ごと）
    z = tau_vec(t) * lp; pz = np.exp(z - pd.Series(z).groupby(gi).transform('max').to_numpy()); pz = pz / np.bincount(gi, pz, gi.max() + 1)[gi]
    rk2 = pd.Series(pz).groupby(gi).rank(ascending=False, method='first').to_numpy()
    out = []
    for st in ('良',) + ST3:
        m = (baba == st) & (per == te) & ok & (rk2 == 1)
        out.append(f'{st} {win[m].sum() / pz[m].sum():.3f}')
    print('   直したあとの1番手の1着 実際÷見込み：' + '・'.join(out))
