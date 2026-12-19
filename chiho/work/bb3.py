# BB3：馬場の状態ごとの「1位から2点のワイド」の当たり方（数だけ。検証計画 BB3。決めごとは数える前に書いた：ea343f8）。材料の作りは bb1.py と同じ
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

rows = []
for g_, idx in pd.Series(np.arange(len(D))).groupby(G):
    ii = idx.to_numpy()
    if len(ii) < 5 or np.isnan(fin[ii]).any(): continue
    o = ii[np.argsort(-p3[ii], kind='stable')]; ax = o[0]
    h = sum(1 for j in o[1:3] if fin[ax] <= 3 and fin[j] <= 3)
    rows.append((baba[ii[0]], per[ii[0]], day[ii[0]], h, int(h > 0)))
O = pd.DataFrame(rows, columns=['馬場', '期', '日', '数', '1点'])
def ci(S, col):
    du, ix = np.unique(S['日'].to_numpy(), return_inverse=True)
    W = rng.poisson(1.0, (2000, len(du))).astype(float)
    return (W @ np.bincount(ix, S[col].to_numpy(), len(du))) / (W @ np.bincount(ix, None, len(du)))
for pr in ('A', 'B'):
    base_ = O[(O['期'] == pr) & (O['馬場'] == '良')]; bg = ci(base_, '1点')
    for st in ('良', '稍重', '重', '不良'):
        S = O[(O['期'] == pr) & (O['馬場'] == st)]
        b = ci(S, '1点'); d = b - bg      # 日が別なので、別々に引いた差（おおまかな幅）
        print(f'{pr} {st}：{len(S)}レース・少なくとも1点 {S["1点"].mean() * 100:.1f}%（{np.percentile(b, 2.5) * 100:.1f}〜{np.percentile(b, 97.5) * 100:.1f}）・当たりの数 {S["数"].mean():.3f}' + ('' if st == '良' else f'・良との差 {(S["1点"].mean() - base_["1点"].mean()) * 100:+.1f}（{np.percentile(d, 2.5) * 100:+.1f}〜{np.percentile(d, 97.5) * 100:+.1f}）'))
