# SH2：はっさくさんの手の選び方その2「指数の3位から50割れのレースで、1・2番人気のワイド1点」（検証計画 SH2。決めごとは数える前に書いた）
import glob, numpy as np, pandas as pd
rng = np.random.default_rng(1207)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']; LO = -0.8271

H = []
for y in range(2021, 2027):
    M = pd.read_csv(f'{ST}/data/exp/nk_m6_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '年', 'pl_1_EV', 'pl_3_EV'])
    Z = pd.read_csv(f'{ST}/data/exp/nk_z2r_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '人気', 'f'])
    for D in (M, Z): D['馬番'] = pd.to_numeric(D['馬番'], errors='coerce')
    H.append(M.merge(Z.drop_duplicates(K + ['馬番']), on=K + ['馬番'], how='left'))
H = pd.concat(H, ignore_index=True).dropna(subset=['馬番', 'pl_1_EV', 'pl_3_EV'])
H['馬番'] = H['馬番'].astype(int); H['人気'] = pd.to_numeric(H['人気'], errors='coerce'); H['f'] = pd.to_numeric(H['f'], errors='coerce')

P = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(glob.glob(f'{ST}/data/race/202[1-6]*/*payback*.csv.gz'))], ignore_index=True)
W = {}
for i in (1, 2, 3):
    col = lambda c: P[c] if c in P.columns else pd.Series('', index=P.index)
    a = pd.to_numeric(col(f'ワイド組番{i}馬番1'), errors='coerce'); b = pd.to_numeric(col(f'ワイド組番{i}馬番2'), errors='coerce')
    v = pd.to_numeric(col(f'ワイド払戻金{i}（円）').astype(str).str.replace(',', ''), errors='coerce'); ok = a.notna() & b.notna() & v.notna()
    for k1, k2, k3, aa, bb, vv in zip(P.loc[ok, '競馬場'], P.loc[ok, '競走年月日'], P.loc[ok, 'レース番号'], a[ok], b[ok], v[ok]):
        W.setdefault((k1, k2, k3), {})[frozenset((int(aa), int(bb)))] = float(vv)

UP = 0.2964
rows = []; same = []
for k, g in H.groupby(K, sort=False):
    w = W.get(k)
    if w is None or len(g) < 5: continue
    num = g['馬番'].to_numpy(); p1 = g['pl_1_EV'].to_numpy(); pop = g['人気'].to_numpy(); f = np.nan_to_num(g['f'].to_numpy(), nan=0.0); n = len(g)
    if np.isnan(pop).any(): continue
    idx = np.clip(np.round(50 + 10 / np.log(2) * np.log(np.maximum(p1, 1e-4) * n) - 1), 0, 100)
    order = list(np.lexsort((-p1, -idx)))
    if idx[order[2]] >= 50: continue
    po = list(np.lexsort((-p1, pop))); a, b = po[0], po[1]; i1, i2 = order[0], order[1]
    yr = int(g['年'].iloc[0]); d = k[1]; bad = f <= LO; good = f >= UP
    same.append(int({a, b} == {i1, i2}))
    pay_pop = w.get(frozenset((int(num[a]), int(num[b]))), 0.0); pay_idx = w.get(frozenset((int(num[i1]), int(num[i2]))), 0.0)
    for vn, pay, ok in (('はっさくさんの形（1・2番人気）', pay_pop, True), ('指数の1・2位（数だけ）', pay_idx, True),
                        ('G1 どちらかが来にくい型なら買わない', pay_pop, not (bad[a] or bad[b])), ('G2 どちらかが来やすい型の時だけ', pay_pop, bool(good[a] or good[b]))):
        if ok: rows.append((d, yr, vn, 100.0, pay, int(pay > 0)))
R = pd.DataFrame(rows, columns=['日', '年', '形', '賭け', '払戻', '当たり']); R['期'] = np.where(R['年'] <= 2023, 'A', 'B')
ndays = {g: H.loc[H['年'].le(2023) if g == 'A' else H['年'].ge(2024), '競走年月日'].nunique() for g in 'AB'}
print(f'指数の3位が50未満のレース {len(same):,}（1・2番人気と指数の1・2位が同じ2頭 {np.mean(same) * 100:.0f}%）')

def boot(Ds):
    du = np.unique(np.concatenate([D['日'].to_numpy() for D in Ds]))
    Wt = rng.poisson(1.0, (2000, len(du))).astype(float); out = []
    for D in Ds:
        ix = np.searchsorted(du, D['日'].to_numpy())
        a_ = np.bincount(ix, D['払戻'].to_numpy(float), len(du)); b_ = np.bincount(ix, D['賭け'].to_numpy(float), len(du))
        out.append(((Wt @ a_) / (Wt @ b_) * 100, a_.sum() / b_.sum() * 100))
    return out

B0 = R[R['形'] == 'はっさくさんの形（1・2番人気）']
for vn in ('はっさくさんの形（1・2番人気）', '指数の1・2位（数だけ）', 'G1 どちらかが来にくい型なら買わない', 'G2 どちらかが来やすい型の時だけ'):
    T = R[R['形'] == vn]; s = f' {vn}：'
    for g in 'AB':
        Q = T[T['期'] == g]; s += f' {g} {len(Q):,}レース（1日 {len(Q) / ndays[g]:.1f}）・当たり {Q["当たり"].mean() * 100:.1f}%・戻り {Q["払戻"].sum() / Q["賭け"].sum() * 100:.1f}%・当たった時の払戻の中ほど {Q.loc[Q["当たり"] == 1, "払戻"].median():.0f}円／'
    (rb, pb), = boot([T]); s += f'\n    戻り 合わせ {pb:.1f}%（{np.percentile(rb, 2.5):.1f}〜{np.percentile(rb, 97.5):.1f}）'
    if not vn.startswith('はっさく'):
        parts = []
        for g in ('A', 'B', 'AB'):
            (r1, q1), (r0, q0) = boot([T[T['期'].isin(list(g))], B0[B0['期'].isin(list(g))]])
            dd = r1 - r0; parts.append(f'{g if g != "AB" else "合わせ"} {q1 - q0:+.1f}（{np.nanpercentile(dd, 2.5):+.1f}〜{np.nanpercentile(dd, 97.5):+.1f}）')
        s += '\n    はっさくさんの形との戻りの差（ポイント）：' + '・'.join(parts)
    print(s)
