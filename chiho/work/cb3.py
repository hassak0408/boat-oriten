# CB3：直したあと（KS5 入り）の連対とワイドの見込みの合い方（検証計画 CB3。決めごとは数える前に書いた：f9fc4a0）
import glob, json, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/boat-oriten/chiho/jra'); import jk_wide
from nqbase import build, ST, K
AN = '/home/claude/boat-oriten/chiho/an'; NF = json.load(open(f'{AN}/nar_fix.json', encoding='utf-8')); V = NF['体の大きさの直し']['値']
RC = json.load(open(f'{AN}/rentai_calib.json', encoding='utf-8')); WC = json.load(open(f'{AN}/wide_calib.json', encoding='utf-8'))
rng = np.random.default_rng(1212)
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
per = np.where(D['年'] <= 2023, 'A', 'B'); day = D['競走年月日'].astype(str).str[:8].to_numpy()
y2 = (D['着'] <= 2).to_numpy().astype(float); print('着順が無い馬', int(D['着'].isna().sum()))
# 連対
rr_ = p / (1 - p).clip(1e-9); p2 = np.clip(p + p * (gs(rr_) - rr_), 1e-4, 0.999); p2 = np.interp(p2, RC['見込み'], RC['直した見込み'])
def ci_ratio(y, q, m):
    du, ix = np.unique(day[m], return_inverse=True); a = np.bincount(ix, y[m], len(du)); b = np.bincount(ix, q[m], len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); rr = (W @ a) / (W @ b); return a.sum() / b.sum(), np.percentile(rr, 2.5), np.percentile(rr, 97.5)
def table(y, q, bands, labs, nm, minn=1000):
    b = np.clip(np.searchsorted(bands, q, side='right') - 1, 0, len(labs) - 1); out = []
    print(nm)
    for i, lb in enumerate(labs):
        row = [lb]
        for pp in ('A', 'B'):
            m = (b == i) & (per == pp); n = int(m.sum())
            if n == 0: row.append('—'); continue
            r_ = ci_ratio(y, q, m); row.append(f'{pp} {n:,} 見込み{q[m].mean() * 100:.1f}% 実際{y[m].mean() * 100:.1f}% 実÷見 {r_[0]:.3f}（{r_[1]:.3f}〜{r_[2]:.3f}）'); out.append((lb, pp, n, r_))
        print('  ' + ' ／ '.join(row))
    bad = []
    for lb in labs:
        rs = [x for x in out if x[0] == lb]
        if len(rs) == 2 and all(x[2] >= minn for x in rs):
            if all(x[3][1] > 1 for x in rs) or all(x[3][2] < 1 for x in rs): bad.append(lb)
    print('  両方の期間で同じ側に外れた帯：', bad if bad else 'なし'); return bad
okm = ~np.isnan(D['着'].to_numpy())
bad2 = table(y2[okm] if False else y2, p2, np.array([0, .1, .2, .35, .5, .7, 1.01]), ['0〜10', '10〜20', '20〜35', '35〜50', '50〜70', '70〜'], '連対（rentai_calib のあと）')
# ワイド：各レースの上位3組
rows = []
fin = D['着'].to_numpy()
for g_, idx in pd.Series(np.arange(len(D))).groupby(G):
    ii = idx.to_numpy()
    if len(ii) < 5: continue
    M = jk_wide.pairprob(p[ii] / p[ii].sum(), WC['λ2'], WC['λ3']); iu = np.triu_indices(len(ii), 1)
    v = np.interp(M[iu], WC['見込み'], WC['直した見込み']); o = np.argsort(-M[iu], kind='stable')[:3]
    for k in o:
        a, b = ii[iu[0][k]], ii[iu[1][k]]; rows.append((per[a], day[a], float(v[k]), float((fin[a] <= 3) and (fin[b] <= 3))))
Wd = pd.DataFrame(rows, columns=['per', 'day', 'v', 'y'])
per_s, day_s = per, day
per, day = Wd['per'].to_numpy(), Wd['day'].to_numpy()
badw = table(Wd['y'].to_numpy(), Wd['v'].to_numpy(), np.array([0, .2, .3, .4, .5, 1.01]), ['〜20', '20〜30', '30〜40', '40〜50', '50〜'], 'ワイドの上位3組（wide_calib のあと）')
print('判断：', ('作り直す形を試す（連対 ' + str(bad2) + '・ワイド ' + str(badw) + '）') if (bad2 or badw) else 'どの帯も外れない → そのまま')
