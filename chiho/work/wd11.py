# WD11（wd10.py から）：3連複から見たワイドの見込み×ワイドのオッズ（AI無し）。検証計画 WD11。元の WD10：割安ワイドの選び方（WD8・WD9）を、2026年3〜11月の地方の確定オッズで確かめる（検証計画 WD10。決めごとは数える前に書いた：0dc8c80）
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
# オッズと払戻
O = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(f'{ST}/data/odds/2026*/*_odds.csv.gz'))], ignore_index=True)
O = O[O['賭式'].isin(['ワイド', '３連複'])].copy()
for c in ('番号1', '番号2', '番号3', 'オッズ'): O[c] = pd.to_numeric(O[c], errors='coerce')
O = O.drop_duplicates(K + ['賭式', '番号1', '番号2', '番号3'], keep='last')
P = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(f'{ST}/data/race/2026*/01_*payback*.csv.gz'))], ignore_index=True).drop_duplicates(K, keep='last')
WP = {}
for _, x in P.iterrows():
    d = {}
    for i in (1, 2, 3):
        a, b, y = x.get(f'ワイド組番{i}馬番1'), x.get(f'ワイド組番{i}馬番2'), x.get(f'ワイド払戻金{i}（円）')
        try: d[frozenset((int(float(a)), int(float(b))))] = d.get(frozenset((int(float(a)), int(float(b)))), 0) + float(str(y).replace(',', ''))
        except (TypeError, ValueError): pass
    WP[(x['競馬場'], str(x['競走年月日']), str(int(float(x['レース番号']))))] = d
OG = {k: g for k, g in O.groupby(K)}
T8, T9, T11 = [], [], []
for k, g in D.groupby(K):
    kk = (k[0], k[1], str(int(float(k[2]))))
    od = OG.get((k[0], k[1], k[2])) if (k[0], k[1], k[2]) in OG else OG.get(kk)
    pay = WP.get(kk)
    if od is None or pay is None or len(pay) != 3 or len(g) < 5: continue
    w = od[(od['賭式'] == 'ワイド') & (od['オッズ'] > 0)]; t3 = od[(od['賭式'] == '３連複') & (od['オッズ'] > 0)]
    if not len(w): continue
    nums = g['馬番'].astype(int).to_numpy(); p1 = g['p'].to_numpy(); p1 = p1 / p1.sum()
    M = jk_wide.pairprob(p1, WC['λ2'], WC['λ3']); pos = {int(x): i for i, x in enumerate(nums)}
    iw = 1 / w['オッズ'].to_numpy(); iw = 3 * iw / iw.sum()
    w3 = {}
    if len(t3):
        q3 = (1 / t3['オッズ']).to_numpy(); q3 = q3 / q3.sum()
        for (a1, a2, a3), v in zip(t3[['番号1', '番号2', '番号3']].astype(int).to_numpy(), q3):
            for pr in ((a1, a2), (a1, a3), (a2, a3)): w3[frozenset(pr)] = w3.get(frozenset(pr), 0) + v
    for (a1, a2), ww, o in zip(w[['番号1', '番号2']].astype(int).to_numpy(), iw, w['オッズ'].to_numpy()):
        if a1 not in pos or a2 not in pos: continue
        pr = frozenset((a1, a2)); ai = float(np.interp(M[pos[a1], pos[a2]], WC['見込み'], WC['直した見込み']))
        y = pay.get(pr, 0.0)
        b8 = 1 / (1 + np.exp(-(WD8['c'] + WD8['a'] * L(ai) + WD8['b'] * L(min(0.75 / o, 0.99)))))
        T8.append((k[1], b8, o, y, k[0] + k[2]))
        if pr in w3:
            b9 = 1 / (1 + np.exp(-(WD9['c'] + WD9['ai'] * L(ai) + WD9['ww'] * L(ww) + WD9['w3'] * L(w3[pr]))))
            T9.append((k[1], b9, o, y, k[0] + k[2])); T11.append((k[1], w3[pr], o, y, k[0] + k[2]))
def show(T, name, bins, labels, key_lo):
    T = pd.DataFrame(T, columns=['日', 'b', 'o', '払戻', 'R']); T['v'] = T['b'] * T['o']
    T['帯'] = pd.cut(T['v'], bins, labels=labels, right=False); T['期'] = np.where(T['日'] <= '20260731', '前半', '後半')
    print(f'== {name}：{T["日"].nunique()}日・{len(T):,}組')
    for pr in ('前半', '後半'):
        S = T[T['期'] == pr]
        print(f'  {pr}（{S["日"].nunique()}日・{S.groupby(["日", "R"]).ngroups}レース・場 {S["R"].str.replace(r"[0-9]", "", regex=True).value_counts().to_dict()}）')
        for b, gg in list(S.groupby('帯', observed=True)) + [(f'{key_lo}以上（まとめ）', S[S['v'] >= key_lo])]:
            du, ix = np.unique(gg['日'].to_numpy(), return_inverse=True)
            Wb = rng.poisson(1.0, (2000, len(du))).astype(float)
            bs = (Wb @ np.bincount(ix, gg['払戻'].to_numpy(), len(du))) / (Wb @ np.bincount(ix, None, len(du)))
            print(f'    値打ち {b}：{len(gg):,}点・見込み {gg["b"].mean() * 100:.1f}%・的中 {(gg["払戻"] > 0).mean() * 100:.1f}%・払戻の割合 {gg["払戻"].mean():.1f}%（{np.percentile(bs, 2.5):.1f}〜{np.percentile(bs, 97.5):.1f}）')
show(T11, 'WD11（AI無し）', [0, .7, .8, .9, 1.0, 99], ['0.7未満', '0.7〜0.8', '0.8〜0.9', '0.9〜1.0', '1.0以上'], 0.9)
show([t for t in T11 if t[1] >= 0.10], 'WD11 参考：3連複から見た見込み10%以上', [0, .7, .8, .9, 1.0, 99], ['0.7未満', '0.7〜0.8', '0.8〜0.9', '0.9〜1.0', '1.0以上'], 0.9)
