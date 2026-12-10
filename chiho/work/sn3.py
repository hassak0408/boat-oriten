# SN3：中央の重賞・オープンの★の単勝を、使っていない 2018〜2020年で確かめる（検証計画 SN3。決めごとは数える前に書いた）。sn1.py の年を変えた物
import glob, json, numpy as np, pandas as pd
rng = np.random.default_rng(1210)
ST = '/home/claude/chiho-keiba'; K = ['年月日', '場', 'R']; UP = 0.165
Z = pd.concat([pd.read_csv(f, dtype={'年月日': str, '場': str}, usecols=K + ['馬番', '年', '人気', 'f']) for f in sorted(glob.glob(f'{ST}/jra/exp/z2r_pred_20[12][0-9].csv.gz'))], ignore_index=True)
for c in ('R', '馬番', '人気', 'f'): Z[c] = pd.to_numeric(Z[c], errors='coerce')
HS, RS = [], []
for y in range(2018, 2027):
    for f in glob.glob(f'{ST}/jra/data/{y}/*_horses.csv.gz'): HS.append(pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬番', '着順', '人気']))
    for f in glob.glob(f'{ST}/jra/data/{y}/*_races.csv.gz'): RS.append(pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['芝ダ', '格', '条件', '払戻']))
HH = pd.concat(HS, ignore_index=True); RR = pd.concat(RS, ignore_index=True)
for c in ('R', '馬番', '着順', '人気'): HH[c] = pd.to_numeric(HH[c], errors='coerce')
RR['R'] = pd.to_numeric(RR['R'], errors='coerce'); RR = RR[RR['芝ダ'] != '障害'].drop_duplicates(K)
def grp(g, c):
    if g in ('GI', 'GII', 'GIII'): return '重賞'
    if c == 'オープン': return 'オープン'
    if c in ('1勝', '2勝', '3勝'): return '条件戦'
    return '新馬・未勝利'
RR['組'] = [grp(g, c) for g, c in zip(RR['格'], RR['条件'])]
INFO = {}
for k, g, p in zip(zip(RR['年月日'], RR['場'], RR['R']), RR['組'], RR['払戻']):
    try: INFO[(k[0], k[1], int(k[2]))] = (g, json.loads(p) if p else {})
    except Exception: pass
rows1, bets = [], []
for k, g in HH.groupby(K):
    key = (k[0], k[1], int(k[2])); info = INFO.get(key)
    if info is None: continue
    grp_, pay = info; fin = dict(zip(g['馬番'], g['着順'])); pop = dict(zip(g['馬番'], g['人気']))
    top3 = sorted((v, n) for n, v in fin.items() if v == v and v <= 3)
    if [v for v, _ in top3] != [1, 2, 3] or g['人気'].isna().any(): continue
    a, b, c = (int(n) for _, n in top3); t3 = {a, b, c}
    fav = {int(n) for n, p in pop.items() if p <= 3}
    rows1.append((k[0], int(k[0][:4]), grp_, int(len(t3 & fav) > 0), len(t3 & fav), int(any(pop[n] == 1 for n in t3))))
    w = pay.get('ワイド'); u = pay.get('馬連'); tan = pay.get('単勝'); fuku = pay.get('複勝')
    if not w or len(w) != 3 or not u or not fuku or len(fuku) < 3: continue
    W = {frozenset((a, b)): w[0], frozenset((a, c)): w[1], frozenset((b, c)): w[2]}; U = {frozenset((a, b)): u[0]}
    F = {a: fuku[0], b: fuku[1], c: fuku[2]}
    p1 = [int(n) for n, p in pop.items() if p == 1]; p2 = [int(n) for n, p in pop.items() if p == 2]
    if len(p1) != 1 or len(p2) != 1: continue
    for n, p in pop.items():
        if 4 <= p <= 9:
            n = int(n)
            bets.append((k[0], int(k[0][:4]), grp_, key, n, W.get(frozenset((n, p1[0])), 0) + W.get(frozenset((n, p2[0])), 0),
                         U.get(frozenset((n, p1[0])), 0) + U.get(frozenset((n, p2[0])), 0), (tan[0] if fin.get(n) == 1 else 0), F.get(n, 0)))
T1 = pd.DataFrame(rows1, columns=['日', '年', '組', 'どれか', '頭数', '1番人気'])
print('(1) 1〜3番人気のどれかが3着内に来たレース（2021〜26年、障害を除く）')
for gname in ('重賞', 'オープン', '条件戦', '新馬・未勝利', '全部'):
    Q = T1 if gname == '全部' else T1[T1['組'] == gname]
    print(f'  {gname}：{len(Q):,}レース・どれかが来た {Q["どれか"].mean()*100:.1f}%・3着内の1〜3番人気の平均 {Q["頭数"].mean():.2f}頭・1番人気の3着内 {Q["1番人気"].mean()*100:.1f}%')
B = pd.DataFrame(bets, columns=['日', '年', '組', 'key', '馬番', 'ワ', '連', '単', '複'])
ZK = {(d, s, int(r), int(n)): f for d, s, r, n, f in zip(Z['年月日'], Z['場'], Z['R'].fillna(0), Z['馬番'].fillna(0), Z['f'])}
B['f'] = [ZK.get((key[0], key[1], key[2], n), np.nan) for key, n in zip(B['key'], B['馬番'])]
B = B[B['f'].notna()].copy(); B['期'] = np.select([B['年'] <= 2020, B['年'] <= 2023], ['O', 'A'], 'B')
S = B[B['f'] >= UP].sort_values('f', ascending=False).drop_duplicates('key')      # ★：1レース1頭（f がいちばん高い馬）

def dci(D, col, per):
    du, ix = np.unique(D['日'].to_numpy(), return_inverse=True)
    a = np.bincount(ix, D[col].to_numpy(float), len(du)); b = np.bincount(ix, None, len(du)) * per
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ b) * 100
    return a.sum() / b.sum() * 100, np.percentile(r, 2.5), np.percentile(r, 97.5)


O = B[B['年'] <= 2020]
print(f"2018〜2020年：f が出ている4〜9番人気 {len(O):,}頭・★の割合 {(O['f'] >= UP).mean()*100:.1f}%（2021〜26年 {(B[B['年'] >= 2021]['f'] >= UP).mean()*100:.1f}%）・f の散らばり {O['f'].std():.3f}（{B[B['年'] >= 2021]['f'].std():.3f}）")
G = S[S['組'].isin(['重賞', 'オープン'])]
for bet, col, per in (('単勝', '単', 100.0), ('ワイド2点（数だけ）', 'ワ', 200.0), ('複勝（数だけ）', '複', 100.0), ('馬連2点（数だけ）', '連', 200.0)):
    parts = []
    for g, lab in (('O', '2018〜20'), ('A', '2021〜23'), ('B', '2024〜26')):
        Q = G[G['期'] == g]; parts.append(f"{lab} {len(Q)}・的中 {(Q[col] > 0).mean()*100:.1f}%・戻り {Q[col].sum() / (per * max(len(Q), 1)) * 100:.1f}%")
    r, l, u = dci(G, col, per); ro, lo_, uo = dci(G[G['期'] == 'O'], col, per)
    print(f" 重賞＋オープンの★ {bet}：" + '／'.join(parts) + f"／2018〜20だけの幅 {lo_:.1f}〜{uo:.1f}／2018〜2026を合わせ {r:.1f}%（{l:.1f}〜{u:.1f}）")
    if col == '単':
        okO = G[G['期'] == 'O'][col].sum() / (per * len(G[G['期'] == 'O'])) >= 1
        print('判断：', ('使える（2018〜20 も100%以上で、合わせた幅の下の端も100%超え）' if okO and l > 100 else '向きは同じ。まだ決めきれない（2018〜20 は100%以上だが、合わせた幅の下の端が100以下）' if okO else '2018〜20 は100%未満。2021〜26年の約110%は偶然の分が大きい'))
for y in (2018, 2019, 2020):
    Q = G[G['年'] == y]; print(f"  {y}年：{len(Q)}レース・単勝の的中 {(Q['単'] > 0).mean()*100:.1f}%・戻り {Q['単'].sum() / (100 * max(len(Q), 1)) * 100:.1f}%")
