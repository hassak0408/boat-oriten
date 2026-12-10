# SN1：中央の「人気馬は来る。自分の★（穴）と人気馬を組む」の確かめ（検証計画 SN1。決めごとは数える前に書いた）
import glob, json, numpy as np, pandas as pd
rng = np.random.default_rng(1210)
ST = '/home/claude/chiho-keiba'; K = ['年月日', '場', 'R']; UP = 0.165
Z = pd.concat([pd.read_csv(f, dtype={'年月日': str, '場': str}, usecols=K + ['馬番', '年', '人気', 'f']) for f in sorted(glob.glob(f'{ST}/jra/exp/z2r_pred_202[1-6].csv.gz'))], ignore_index=True)
for c in ('R', '馬番', '人気', 'f'): Z[c] = pd.to_numeric(Z[c], errors='coerce')
HS, RS = [], []
for y in range(2021, 2027):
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
B = B[B['f'].notna()].copy(); B['期'] = np.where(B['年'] <= 2023, 'A', 'B')
S = B[B['f'] >= UP].sort_values('f', ascending=False).drop_duplicates('key')      # ★：1レース1頭（f がいちばん高い馬）

def dci(D, col, per):
    du, ix = np.unique(D['日'].to_numpy(), return_inverse=True)
    a = np.bincount(ix, D[col].to_numpy(float), len(du)); b = np.bincount(ix, None, len(du)) * per
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ b) * 100
    return a.sum() / b.sum() * 100, np.percentile(r, 2.5), np.percentile(r, 97.5)

hit = []
for lab, D in (('★（来やすい型の4〜9番人気、1レース1頭）', S), ('くらべる元：4〜9番人気の全部の馬', B)):
    print(f'\n(2) {lab}')
    for bet, col, per in (('ワイド ★−1番人気・★−2番人気の2点', 'ワ', 200.0), ('馬連 同じ2点', '連', 200.0), ('単勝（数だけ）', '単', 100.0), ('複勝（数だけ）', '複', 100.0)):
        parts = []
        for g in 'AB':
            Q = D[D['期'] == g]; parts.append(f'{g} {len(Q):,}・的中 {(Q[col] > 0).mean()*100:.1f}%・戻り {Q[col].sum() / (per * len(Q)) * 100:.1f}%')
        r, l, u = dci(D, col, per); print(f'  {bet}：' + '／'.join(parts) + f'／合わせ {r:.1f}%（{l:.1f}〜{u:.1f}）')
        if lab.startswith('★') and col in ('ワ', '連'):
            if all(D[D['期'] == g][col].sum() / (per * len(D[D['期'] == g])) >= 1 for g in 'AB') and l > 100: hit.append(bet)
    if lab.startswith('★'):
        for gname in ('重賞', 'オープン', '条件戦', '新馬・未勝利'):
            Q = D[D['組'] == gname]
            print(f'   数だけ {gname}：{len(Q):,}レース・ワイド2点 的中 {(Q["ワ"] > 0).mean()*100:.1f}%・戻り {Q["ワ"].sum() / (200 * len(Q)) * 100:.1f}%・馬連2点 戻り {Q["連"].sum() / (200 * len(Q)) * 100:.1f}%・単勝 {Q["単"].sum() / (100 * len(Q)) * 100:.1f}%・複勝 {Q["複"].sum() / (100 * len(Q)) * 100:.1f}%')
print('\n判断：', '勝負になる → ' + '、'.join(hit) if hit else '勝負になる形は無い（数字を伝えるだけ）')

# 数だけ（決めごとの外。SN1 の結果を見たあとに足した）：重賞・オープンを合わせて、期間ごと
G = S[S['組'].isin(['重賞', 'オープン'])]
for bet, col, per in (('ワイド2点', 'ワ', 200.0), ('馬連2点', '連', 200.0), ('単勝', '単', 100.0), ('複勝', '複', 100.0)):
    parts = [f"{g} {len(G[G['期'] == g])}・戻り {G[G['期'] == g][col].sum() / (per * len(G[G['期'] == g])) * 100:.1f}%" for g in 'AB']
    r, l, u = dci(G, col, per); print(f' 重賞＋オープン {bet}：' + '／'.join(parts) + f'／合わせ {r:.1f}%（{l:.1f}〜{u:.1f}）')
