# WN1：地方でワイドの相手を2頭（2点）に絞る選び方（検証計画 WN1。決めごとは数える前に書いた）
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

RULES = ['(1) AI', '(2) 人気', '(3) 合わせ', '(4) AI・来にくい外し', '(5) 合わせ・来にくい外し']
rows = []; skip = 0
for k, g in H.groupby(K, sort=False):
    w = W.get(k)
    if w is None or len(g) < 5: continue
    num = g['馬番'].to_numpy(); p1 = g['pl_1_EV'].to_numpy(); p3 = g['pl_3_EV'].to_numpy(); pop = g['人気'].to_numpy(); f = g['f'].to_numpy()
    if np.isnan(pop).any(): skip += 1; continue
    air = np.argsort(np.argsort(-p3, kind='stable'), kind='stable') + 1
    por = np.argsort(np.argsort(pop, kind='stable'), kind='stable') + 1
    bad = np.nan_to_num(f, nan=0.0) <= LO
    o_ai = list(np.lexsort((-p3,)))
    o_pop = list(np.lexsort((-p3, pop)))
    o_cmb = list(np.lexsort((-p3, air + por)))
    yr = int(g['年'].iloc[0]); d = k[1]
    for axn, ax in (('AIの1番手', int(np.argmax(p1))), ('1番人気', int(np.argmin(pop)))):
        def take(order, skip_bad=False):
            c = [j for j in order if j != ax]
            if skip_bad: c = [j for j in c if not bad[j]] + [j for j in c if bad[j]]
            return c[:2]
        picks = [take(o_ai), take(o_pop), take(o_cmb), take(o_ai, True), take(o_cmb, True)]
        base = set(picks[0])
        for rn, pk in zip(RULES, picks):
            pays = [w.get(frozenset((int(num[ax]), int(num[j]))), 0.0) for j in pk]
            rows.append((d, yr, axn, rn, sum(pays), int(any(x > 0 for x in pays)), int(set(pk) != base)))
R = pd.DataFrame(rows, columns=['日', '年', '軸', '選び方', '払戻', '当たり', '変わった'])
R['期'] = np.where(R['年'] <= 2023, 'A', 'B')
print(f'レース {R.groupby(["日"]).ngroups}日・{len(R) // 10:,}レース（人気が分からない馬がいて外したレース {skip}）')

def dci(D, col):   # 日を単位の取り直しで、col の和÷（2点×レース数×100円）の95%幅
    du, ix = np.unique(D['日'].to_numpy(), return_inverse=True)
    a = np.bincount(ix, D[col].to_numpy(float), len(du)); b = np.bincount(ix, None, len(du)) * 200.0
    Wt = rng.poisson(1.0, (2000, len(du))).astype(float); r = (Wt @ a) / (Wt @ b) * 100
    return a.sum() / b.sum() * 100, np.percentile(r, 2.5), np.percentile(r, 97.5)

for axn in ('AIの1番手', '1番人気'):
    print(f'\n■ 軸＝{axn}')
    S = R[R['軸'] == axn]
    B = S[S['選び方'] == '(1) AI'].reset_index(drop=True)
    for rn in RULES:
        T = S[S['選び方'] == rn].reset_index(drop=True)
        s = f' {rn}：'
        for g in 'AB':
            Q = T[T['期'] == g]; s += f' {g} {len(Q):,}レース・当たり {Q["当たり"].mean() * 100:.1f}%・戻り {Q["払戻"].sum() / (200 * len(Q)) * 100:.1f}%／'
        s += f' 相手が(1)と変わったレース {T["変わった"].mean() * 100:.0f}%'
        if rn != '(1) AI':
            Dd = T[['日', '期']].copy(); Dd['差'] = T['払戻'].to_numpy() - B['払戻'].to_numpy()
            parts = []
            for g in ('A', 'B', 'AB'):
                r, l, u = dci(Dd[Dd['期'].isin(list(g))], '差'); parts.append(f'{g if g != "AB" else "合わせ"} {r:+.1f}（{l:+.1f}〜{u:+.1f}）')
            s += '\n    (1) との戻りの差（ポイント）：' + '・'.join(parts)
        r, l, u = dci(T, '払戻'); s += f'\n    戻り 合わせ {r:.1f}%（{l:.1f}〜{u:.1f}）'
        print(s)
