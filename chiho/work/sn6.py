# SN6：地方の★（かなり来やすい型×4〜6番人気）を、単勝でなくワイド・複勝で買うと（検証計画 SN6。決めごとは数える前に書いた）
import glob, numpy as np, pandas as pd
rng = np.random.default_rng(1210)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']; KA = 0.4217
Z = pd.concat([pd.read_csv(f'{ST}/data/exp/nk_z2r_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '年', '勝', '人気', '単', 'f']) for y in range(2018, 2027)], ignore_index=True)
Z['馬番'] = pd.to_numeric(Z['馬番'], errors='coerce'); Z = Z.dropna(subset=['馬番', '人気', 'f']); Z['馬番'] = Z['馬番'].astype(int)
M = pd.concat([pd.read_csv(f'{ST}/data/exp/nk_m6_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', 'pl_3_EV']) for y in range(2021, 2027)], ignore_index=True)
M['馬番'] = pd.to_numeric(M['馬番'], errors='coerce'); Z = Z.merge(M.dropna().astype({'馬番': int}).drop_duplicates(K + ['馬番']), on=K + ['馬番'], how='left')
P = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(glob.glob(f'{ST}/data/race/20[12][0-9]*/*payback*.csv.gz')) if int(f.split('/')[-2][:4]) >= 2018], ignore_index=True).drop_duplicates(K)
num = lambda s: pd.to_numeric(s.astype(str).str.replace(',', ''), errors='coerce')
W, F = {}, {}
for i in (1, 2, 3):
    if f'ワイド組番{i}馬番1' in P:
        a, b, v = num(P[f'ワイド組番{i}馬番1']), num(P[f'ワイド組番{i}馬番2']), num(P[f'ワイド払戻金{i}（円）']); ok = a.notna() & b.notna() & v.notna()
        for k1, k2, k3, aa, bb, vv in zip(P.loc[ok, '競馬場'], P.loc[ok, '競走年月日'], P.loc[ok, 'レース番号'], a[ok], b[ok], v[ok]): W.setdefault((k1, k2, k3), {})[frozenset((int(aa), int(bb)))] = float(vv)
    if f'複勝組番{i}' in P:
        n, v = num(P[f'複勝組番{i}']), num(P[f'複勝払戻金{i}（円）']); ok = n.notna() & v.notna()
        for k1, k2, k3, nn, vv in zip(P.loc[ok, '競馬場'], P.loc[ok, '競走年月日'], P.loc[ok, 'レース番号'], n[ok], v[ok]): F[(k1, k2, k3, int(nn))] = float(vv)
rows = []
for k, g in Z.groupby(K, sort=False):
    w = W.get(k)
    if not w or len(w) != 3: continue
    pop = dict(zip(g['馬番'], g['人気'])); p1 = [n for n, p in pop.items() if p == 1]; p2 = [n for n, p in pop.items() if p == 2]
    if len(p1) != 1 or len(p2) != 1: continue
    has_ai = g['pl_3_EV'].notna().all()
    for _, s in g[(g['f'] >= KA) & g['人気'].between(4, 6)].iterrows():
        n = int(s['馬番']); ai2 = list(g[g['馬番'] != n].sort_values('pl_3_EV', ascending=False)['馬番'][:2]) if has_ai else []
        rows.append((k[1], int(s['年']), float(s['単']) if s['勝'] == 1 and s['単'] == s['単'] else 0.0,
                     w.get(frozenset((n, p1[0])), 0.0) + w.get(frozenset((n, p2[0])), 0.0), w.get(frozenset((n, p1[0])), 0.0),
                     F.get((k[0], k[1], k[2], n), 0.0), (sum(w.get(frozenset((n, m)), 0.0) for m in ai2) if has_ai else np.nan)))
T = pd.DataFrame(rows, columns=['日', '年', '単', 'ワ2', 'ワ1', '複', 'AIワ2']); T['期'] = np.select([T['年'] <= 2020, T['年'] <= 2023], ['O', 'A'], 'B')

def dci(D, col, per):
    du, ix = np.unique(D['日'].to_numpy(), return_inverse=True)
    a = np.bincount(ix, D[col].to_numpy(float), len(du)); b = np.bincount(ix, None, len(du)) * per
    Wt = rng.poisson(1.0, (2000, len(du))).astype(float); r = (Wt @ a) / (Wt @ b) * 100
    return a.sum() / b.sum() * 100, np.percentile(r, 2.5), np.percentile(r, 97.5)

print(f'★ {len(T):,}頭（2018〜20 {(T["期"] == "O").sum()}・2021〜23 {(T["期"] == "A").sum()}・2024〜26 {(T["期"] == "B").sum()}）')
for lab, col, per in (('単勝（くらべ）', '単', 100.0), ('ワイド ★−1番人気・★−2番人気の2点', 'ワ2', 200.0), ('ワイド ★−1番人気の1点', 'ワ1', 100.0), ('複勝', '複', 100.0)):
    parts = []
    for g, nm in (('O', '2018〜20'), ('A', '2021〜23'), ('B', '2024〜26')):
        Q = T[T['期'] == g]; parts.append(f"{nm} 的中 {(Q[col] > 0).mean()*100:.1f}%・戻り {Q[col].sum() / (per * len(Q)) * 100:.1f}%")
    r, l, u = dci(T, col, per); okO = T[T['期'] == 'O'][col].sum() / (per * (T['期'] == 'O').sum()) >= 1
    print(f' {lab}：' + '／'.join(parts) + f'／9年を合わせ {r:.1f}%（{l:.1f}〜{u:.1f}）→ ' + ('使える' if okO and l > 100 else '向きは同じ。まだ決めきれない' if okO else '使えない（2018〜20 が100%未満）'))
Q = T.dropna(subset=['AIワ2'])
print(f" 数だけ（2021〜26）ワイド ★−AIの3着内の上2頭の2点：{len(Q):,}頭・的中 {(Q['AIワ2'] > 0).mean()*100:.1f}%・戻り {Q['AIワ2'].sum() / (200 * len(Q)) * 100:.1f}%（同じ馬の ★−1・2番人気の2点 {Q['ワ2'].sum() / (200 * len(Q)) * 100:.1f}%）")
