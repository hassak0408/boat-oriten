# SP1（地方）：前走で逃げた馬・前走で上がり最速の馬の、AIの見込みに対する実際（検証計画 SP1。決めごとは数える前に書いた：2ddc6ab）。AIの数字の作りは wp1.py と同じ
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

sys.path.insert(0, '/home/claude/boat-oriten/chiho/an'); from feat import corner_pos
AL = f'{ST}/data_all/race'
HA = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬番', '馬名', '生年月日', '上がり3F']) for f in sorted(glob.glob(f'{AL}/202*/02_*horselist*.csv.gz'))], ignore_index=True)
RA = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['コーナー通過順1']) for f in sorted(glob.glob(f'{AL}/202*/00_*racelist*.csv.gz'))], ignore_index=True)
HA = HA[HA['競馬場'] != '帯広ば'].drop_duplicates(K + ['馬番'], keep='last'); RA = RA.drop_duplicates(K, keep='last')
HA['馬番'] = pd.to_numeric(HA['馬番'], errors='coerce'); HA['上り'] = pd.to_numeric(HA['上がり3F'], errors='coerce')
cp = {tuple(k): corner_pos(s) for k, s in zip(RA[K].values, RA['コーナー通過順1']) if s}
HA['初角'] = [cp.get(tuple(k), {}).get(int(b)) if b == b else None for k, b in zip(HA[K].values, HA['馬番'])]
HA['逃げ'] = pd.to_numeric(HA['初角'], errors='coerce') == 1
HA['上り最速'] = HA['上り'].notna() & (HA['上り'] == HA.groupby(K)['上り'].transform('min'))
HA['馬'] = HA['馬名'] + '|' + HA['生年月日']
HA = HA.sort_values(['馬', '競走年月日', 'レース番号']).reset_index(drop=True)
HA['前逃げ'] = HA.groupby('馬')['逃げ'].shift(1); HA['前上り最速'] = HA.groupby('馬')['上り最速'].shift(1)
D2 = D[K + ['馬番']].copy(); D2['_i'] = np.arange(len(D))
for c in K: D2[c] = D2[c].astype(str)
HA2 = HA[K + ['馬番', '前逃げ', '前上り最速']].copy()
for c in K: HA2[c] = HA2[c].astype(str)
D2 = D2.merge(HA2, on=K + ['馬番'], how='left').sort_values('_i')
print('前走の印がついた馬', int(D2['前逃げ'].notna().sum()), '/', len(D2))
win = (fin == 1).astype(float); top3 = (fin <= 3).astype(float); ok = ~np.isnan(fin)
def ratio(m, a, b):
    du, ix = np.unique(day[m], return_inverse=True)
    W = rng.poisson(1.0, (2000, len(du))).astype(float)
    bs = (W @ np.bincount(ix, a[m], len(du))) / (W @ np.bincount(ix, b[m], len(du)))
    return a[m].sum() / b[m].sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
pe = D2['前逃げ'].to_numpy(); pu = D2['前上り最速'].to_numpy()
for gname, gm in (('前走で逃げた', pe == True), ('前走で上がり最速', pu == True), ('両方', (pe == True) & (pu == True)), ('どちらでもない', (pe == False) & (pu == False))):
    for pr in ('A', 'B'):
        m = gm & (per == pr) & ok
        r1 = ratio(m, win, p); r3 = ratio(m, top3, p3)
        print(f'{gname} {pr}：{m.sum()}頭・1着 実/AI {r1[0]:.3f}（{r1[1]:.3f}〜{r1[2]:.3f}）・3着内 実/AI {r3[0]:.3f}（{r3[1]:.3f}〜{r3[2]:.3f}）')
