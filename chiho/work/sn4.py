# SN4：地方の★（来やすい型の4〜9番人気）を、レースの種類（重賞・特別・普通）で分ける（検証計画 SN4。決めごとは数える前に書いた）
import glob, numpy as np, pandas as pd
rng = np.random.default_rng(1210)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']; UP = 0.2964
Z = pd.concat([pd.read_csv(f'{ST}/data/exp/nk_z2r_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '年', '勝', '人気', '単', 'f']) for y in range(2021, 2027)], ignore_index=True)
Z['馬番'] = pd.to_numeric(Z['馬番'], errors='coerce'); Z = Z.dropna(subset=['馬番', '人気', 'f']); Z['馬番'] = Z['馬番'].astype(int)
RL = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['競走種類名称']) for f in sorted(glob.glob(f'{ST}/data/race/202[1-6]*/00_*racelist*.csv.gz'))], ignore_index=True).drop_duplicates(K)
KIND = {(a, b, c): v for a, b, c, v in zip(RL['競馬場'], RL['競走年月日'], RL['レース番号'], RL['競走種類名称'])}
P = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(glob.glob(f'{ST}/data/race/202[1-6]*/*payback*.csv.gz'))], ignore_index=True).drop_duplicates(K)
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
    w = W.get(k); kind = KIND.get(k)
    if not w or len(w) != 3 or kind is None: continue
    pop = dict(zip(g['馬番'], g['人気'])); p1 = [n for n, p in pop.items() if p == 1]; p2 = [n for n, p in pop.items() if p == 2]
    if len(p1) != 1 or len(p2) != 1: continue
    S = g[(g['f'] >= UP) & g['人気'].between(4, 9)]
    if not len(S): continue
    s = S.sort_values('f', ascending=False).iloc[0]; n = int(s['馬番'])
    rows.append((k[1], int(s['年']), kind, float(s['単']) if s['勝'] == 1 and s['単'] == s['単'] else 0.0,
                 w.get(frozenset((n, p1[0])), 0.0) + w.get(frozenset((n, p2[0])), 0.0), F.get((k[0], k[1], k[2], n), 0.0)))
T = pd.DataFrame(rows, columns=['日', '年', '種類', '単', 'ワ', '複']); T['期'] = np.where(T['年'] <= 2023, 'A', 'B')

def dci(D, col, per):
    du, ix = np.unique(D['日'].to_numpy(), return_inverse=True)
    a = np.bincount(ix, D[col].to_numpy(float), len(du)); b = np.bincount(ix, None, len(du)) * per
    Wt = rng.poisson(1.0, (2000, len(du))).astype(float); r = (Wt @ a) / (Wt @ b) * 100
    return a.sum() / b.sum() * 100, np.percentile(r, 2.5), np.percentile(r, 97.5)

print(f"★のいるレース {len(T):,}（重賞 {(T['種類'] == '重賞').sum()}・特別 {(T['種類'] == '特別').sum()}・普通 {(T['種類'] == '普通').sum()}）")
res = {}
for lab, m in (('重賞＋特別', T['種類'].isin(['重賞', '特別'])), ('普通', T['種類'] == '普通'), ('数だけ 重賞', T['種類'] == '重賞'), ('数だけ 特別', T['種類'] == '特別')):
    Q = T[m]; print(f'■ {lab}')
    for bet, col, per in (('単勝', '単', 100.0), ('ワイド ★−1・2番人気の2点', 'ワ', 200.0), ('複勝（数だけ）', '複', 100.0)):
        parts = [f"{g} {len(Q[Q['期'] == g]):,}・的中 {(Q[Q['期'] == g][col] > 0).mean()*100:.1f}%・戻り {Q[Q['期'] == g][col].sum() / (per * max(len(Q[Q['期'] == g]), 1)) * 100:.1f}%" for g in 'AB']
        r, l, u = dci(Q, col, per); print(f'  {bet}：' + '／'.join(parts) + f'／合わせ {r:.1f}%（{l:.1f}〜{u:.1f}）')
        res[(lab, col)] = ([Q[Q['期'] == g][col].sum() / (per * max(len(Q[Q['期'] == g]), 1)) for g in 'AB'], l)
for col, bet in (('単', '単勝'), ('ワ', 'ワイド2点')):
    ab, l = res[('重賞＋特別', col)]
    print(f'判断（重賞＋特別の{bet}）：', '使える' if min(ab) >= 1 and l > 100 else '向きは同じ。まだ決めきれない' if min(ab) >= 1 else '地方では同じことは言えない')
