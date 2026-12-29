"""KG2 の確かめ（検証計画「KG2 の確かめ」）：中央の平地で、順1を使わない組（順2〜5どうし・どちらも3着内20〜60%）の、ヒモ向きどうしと1着も狙える馬どうしをくらべる。使い方：python3 kg2_jra.py STORE"""
import sys, glob, json, numpy as np, pandas as pd
ST = sys.argv[1]; KEY = ['年月日', '場', 'R']
D = pd.concat([pd.read_csv(f, dtype={k: str for k in KEY}, usecols=KEY + ['馬番', '年', 'n', '3着内', 'p1_new', 'p3_new']) for f in sorted(glob.glob(f'{ST}/jra/exp/cr1_pred_*.csv.gz'))], ignore_index=True); D = D[D['n'] >= 5].copy()
R = pd.concat([pd.read_csv(f, dtype=str, usecols=KEY + ['払戻']) for y in range(2021, 2027) for f in sorted(glob.glob(f'{ST}/jra/data/{y}/*_races.csv.gz'))], ignore_index=True).drop_duplicates(KEY); R['年月日'] = R['年月日'].str.replace('-', '')
# 払戻は金額だけ（馬連＝1・2着、ワイド＝1-2着・1-3着・2-3着の順）なので、着順と組み合わせる。同着のあるレースは外す
HZ = pd.concat([pd.read_csv(f, dtype=str, usecols=KEY + ['馬番', '着順']) for y in range(2021, 2027) for f in sorted(glob.glob(f'{ST}/jra/data/{y}/*_horses.csv.gz'))], ignore_index=True); HZ['年月日'] = HZ['年月日'].str.replace('-', ''); HZ = HZ[HZ['着順'].isin(['1', '2', '3'])]
F = {k: dict(zip(x['着順'], x['馬番'].astype(int))) for k, x in HZ.groupby(KEY) if len(x) == 3 and x['着順'].nunique() == 3}
W, B = {}, {}
for k0, k1, k2, t in R[KEY + ['払戻']].itertuples(index=False):
    try: d = json.loads(t)
    except Exception: continue
    f = F.get((k0, k1, k2)); w, u = d.get('ワイド') or [], d.get('馬連') or []
    if f is None or len(w) != 3 or len(u) != 1: continue
    k = (k0, k1, str(int(k2))); B[(k, frozenset((f['1'], f['2'])))] = float(u[0])
    for (i, j), y in zip((('1', '2'), ('1', '3'), ('2', '3')), w): W[(k, frozenset((f[i], f[j])))] = float(y)
print('払戻の読めたレース', len(B)); OKR = {k for k, _ in B}
D['R'] = D['R'].astype(int).astype(str); D['馬番'] = D['馬番'].astype(int); D['g'] = D.groupby(KEY, sort=False).ngroup()
D['p1'] = D['p1_new'] / D.groupby('g')['p1_new'].transform('sum'); D['p3'] = (D['p3_new'] * np.minimum(3, D['n']) / D.groupby('g')['p3_new'].transform('sum')).clip(1e-4, .97); D['順'] = D.groupby('g')['p3'].rank(ascending=False, method='first'); D['型'] = (D['p1'] / D['p3'] > 0.2).astype(int); D['期'] = np.where(D['年'] <= 2023, 'A', 'B')
print('レース', D['g'].nunique(), 'ヒモ向き', round((1 - D['型'].mean()) * 100, 1), '%')
E = D[D['順'].between(2, 5) & D['p3'].between(.2, .6)][KEY + ['g', '馬番', '型', '期']]; Q = E.merge(E[['g', '馬番', '型']], on='g', suffixes=('', '2')); Q = Q[Q['馬番'] < Q['馬番2']].copy(); ks = [((a, b, c), frozenset((d, e))) for a, b, c, d, e in zip(Q['年月日'], Q['場'], Q['R'], Q['馬番'], Q['馬番2'])]; Q['ワ'] = [W.get(k, 0.0) for k in ks]; Q['連'] = [B.get(k, 0.0) for k in ks]; Q = Q[[(a, b, c) in OKR for a, b, c in zip(Q['年月日'], Q['場'], Q['R'])]].copy(); Q['数'] = Q['型'] + Q['型2']
rng = np.random.default_rng(1229)
for g in 'AB':
    X = Q[Q['期'] == g]; du, ix = np.unique(X['年月日'].values, return_inverse=True); w = rng.poisson(1.0, (2000, len(du))).astype(float); hi, lo = (X['数'] == 2).values, (X['数'] == 0).values
    for y, nm in (('ワ', 'ワイド'), ('連', '馬連')):
        v = X[y].values; m = lambda t: (w @ np.bincount(ix, v * t, len(du))) / np.maximum(w @ np.bincount(ix, t.astype(float), len(du)), 1); d = m(hi) - m(lo)
        print(f"  {g} {nm}：1着も狙えるどうし {hi.sum():,}点 的中{(v[hi] > 0).mean() * 100:.1f}%・戻り{v[hi].mean():.1f}%　3着までどうし {lo.sum():,}点 的中{(v[lo] > 0).mean() * 100:.1f}%・戻り{v[lo].mean():.1f}%　差 {v[hi].mean() - v[lo].mean():+.1f}（{np.percentile(d, 2.5):+.1f}〜{np.percentile(d, 97.5):+.1f}）")
