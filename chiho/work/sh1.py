# SH1：はっさくさんの手の選び方「抜けて強い馬がいて、指数55以上の馬」のワイド2点（検証計画 SH1。決めごとは数える前に書いた）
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
rows = []
for k, g in H.groupby(K, sort=False):
    w = W.get(k)
    if w is None or len(g) < 5: continue
    num = g['馬番'].to_numpy(); p1 = g['pl_1_EV'].to_numpy(); f = np.nan_to_num(g['f'].to_numpy(), nan=0.0); n = len(g)
    idx = np.clip(np.round(50 + 10 / np.log(2) * np.log(np.maximum(p1, 1e-4) * n) - 1), 0, 100)
    order = list(np.lexsort((-p1, -idx)))
    top = order[0]; gap = idx[top] - idx[order[1]]; yr = int(g['年'].iloc[0]); d = k[1]
    bad = f <= LO
    base = [j for j in order[1:] if idx[j] >= 55][:2]
    f2 = [j for j in order[1:] if idx[j] >= 55 and not bad[j]][:2]
    for G in (5, 10, 15):
        if gap < G: continue
        for vn, pk, ok in (('はっさくさんの形', base, True), ('F1 軸が来にくい型なら買わない', base, not bad[top]),
                           ('F2 相手から来にくい型を外す', f2, True), ('F3 軸が来やすい型だけ', base, f[top] >= UP)):
            if not ok or not pk: continue
            pays = [w.get(frozenset((int(num[top]), int(num[j]))), 0.0) for j in pk]
            rows.append((d, yr, G, vn, 100.0 * len(pk), sum(pays), int(any(x > 0 for x in pays)), len(pk), idx[top]))
R = pd.DataFrame(rows, columns=['日', '年', '差の線', '形', '賭け', '払戻', '当たり', '点', '軸の指数'])
R['期'] = np.where(R['年'] <= 2023, 'A', 'B')
ndays = {g: H.loc[H['年'].le(2023) if g == 'A' else H['年'].ge(2024), '競走年月日'].nunique() for g in 'AB'}

def boot(Ds):   # Ds：[(日, 払戻, 賭け) の表 …] を同じ重みで取り直して、戻りを返す
    du = np.unique(np.concatenate([D['日'].to_numpy() for D in Ds]))
    Wt = rng.poisson(1.0, (2000, len(du))).astype(float); out = []
    for D in Ds:
        ix = np.searchsorted(du, D['日'].to_numpy())
        a = np.bincount(ix, D['払戻'].to_numpy(float), len(du)); b = np.bincount(ix, D['賭け'].to_numpy(float), len(du))
        out.append(((Wt @ a) / (Wt @ b) * 100, a.sum() / b.sum() * 100))
    return out

for G in (10, 5, 15):
    print(f'\n■ 抜けて強い＝指数の1位と2位の差が{G}以上' + ('（決める線）' if G == 10 else '（数だけ）'))
    S = R[R['差の線'] == G]
    for vn in ('はっさくさんの形', 'F1 軸が来にくい型なら買わない', 'F2 相手から来にくい型を外す', 'F3 軸が来やすい型だけ'):
        T = S[S['形'] == vn]; s = f' {vn}：'
        for g in 'AB':
            Q = T[T['期'] == g]
            if len(Q) == 0: s += f' {g} 0／'; continue
            s += f' {g} {len(Q):,}レース（1日 {len(Q) / ndays[g]:.1f}）・{Q["点"].mean():.1f}点・当たり {Q["当たり"].mean() * 100:.1f}%・戻り {Q["払戻"].sum() / Q["賭け"].sum() * 100:.1f}%／'
        (rb, pb), = boot([T])
        s += f'\n    戻り 合わせ {pb:.1f}%（{np.percentile(rb, 2.5):.1f}〜{np.percentile(rb, 97.5):.1f}）'
        if vn != 'はっさくさんの形':
            B0 = S[S['形'] == 'はっさくさんの形']; parts = []
            for g in ('A', 'B', 'AB'):
                (r1, p1_), (r0, p0) = boot([T[T['期'].isin(list(g))], B0[B0['期'].isin(list(g))]])
                dd = r1 - r0; parts.append(f'{g if g != "AB" else "合わせ"} {p1_ - p0:+.1f}（{np.nanpercentile(dd, 2.5):+.1f}〜{np.nanpercentile(dd, 97.5):+.1f}）')
            s += '\n    はっさくさんの形との戻りの差（ポイント）：' + '・'.join(parts)
        print(s)
    B0 = S[S['形'] == 'はっさくさんの形']
    print(f'  （数だけ）軸の指数の中ほど {B0["軸の指数"].median():.0f}・1点だけのレース {(B0["点"] == 1).mean() * 100:.0f}%')
