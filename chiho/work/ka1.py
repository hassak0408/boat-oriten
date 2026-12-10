# KA1：地方の AIの1番手×市場より来やすい型（2〜6番人気）の単勝・複勝（検証計画 KA1。決めごとは数える前に書いた）
import glob, numpy as np, pandas as pd
rng = np.random.default_rng(1210)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']
UP, KA = 0.2964, 0.4217
H = []
for y in range(2021, 2027):
    M = pd.read_csv(f'{ST}/data/exp/nk_m6_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '年', 'pl_1_EV'])
    Z = pd.read_csv(f'{ST}/data/exp/nk_z2r_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '勝', '人気', '単', 'f'])
    for D in (M, Z): D['馬番'] = pd.to_numeric(D['馬番'], errors='coerce')
    H.append(M.merge(Z.drop_duplicates(K + ['馬番']), on=K + ['馬番'], how='inner'))
H = pd.concat(H, ignore_index=True).dropna(subset=['馬番', 'pl_1_EV', '人気', 'f'])
H['馬番'] = H['馬番'].astype(int)
H['AI順'] = H.groupby(K)['pl_1_EV'].rank(ascending=False, method='first')
A1 = H[H['AI順'] == 1].copy()
# 複勝の払戻
P = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(glob.glob(f'{ST}/data/race/202[1-6]*/*payback*.csv.gz'))], ignore_index=True)
FK = {}
for i in (1, 2, 3, 4, 5):
    cn, cp = f'複勝組番{i}', f'複勝払戻金{i}（円）'
    if cn not in P.columns or cp not in P.columns: continue
    n = pd.to_numeric(P[cn], errors='coerce'); v = pd.to_numeric(P[cp].astype(str).str.replace(',', ''), errors='coerce'); ok = n.notna() & v.notna()
    for a, b, c, nn, vv in zip(P.loc[ok, '競馬場'], P.loc[ok, '競走年月日'], P.loc[ok, 'レース番号'], n[ok], v[ok]): FK[(a, b, c, int(nn))] = float(vv)
races_with_fuku = {(a, b, c) for (a, b, c, _) in FK}
A1 = A1[[(a, b, c) in races_with_fuku for a, b, c in zip(A1['競馬場'], A1['競走年月日'], A1['レース番号'])]].copy()
A1['単払'] = np.where(A1['勝'] == 1, A1['単'].fillna(0), 0.0)
A1['複払'] = [FK.get((a, b, c, n), 0.0) for a, b, c, n in zip(A1['競馬場'], A1['競走年月日'], A1['レース番号'], A1['馬番'])]
A1['期'] = np.where(A1['年'] <= 2023, 'A', 'B')
A1['型'] = np.select([A1['f'] >= KA, A1['f'] >= UP, A1['f'] <= -0.8271], ['かなり来やすい', '来やすい', '来にくい'], '型なし')

def dci(D, col):
    du, ix = np.unique(D['競走年月日'].to_numpy(), return_inverse=True)
    a = np.bincount(ix, D[col].to_numpy(float), len(du)); b = np.bincount(ix, None, len(du)) * 100.0
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ b) * 100
    return a.sum() / b.sum() * 100, np.percentile(r, 2.5), np.percentile(r, 97.5)

print(f'AIの1番手 {len(A1):,}頭（複勝の払戻があるレース）')
hit = []
for lab, m in (('G1 かなり来やすい型・2〜6番人気', (A1['型'] == 'かなり来やすい') & A1['人気'].between(2, 6)),
               ('G2 来やすい型・2〜6番人気', (A1['型'] == '来やすい') & A1['人気'].between(2, 6)),
               ('G0 型なし・2〜6番人気', (A1['型'] == '型なし') & A1['人気'].between(2, 6)),
               ('数だけ かなり来やすい型・1番人気', (A1['型'] == 'かなり来やすい') & (A1['人気'] == 1)),
               ('数だけ 来やすい型・1番人気', (A1['型'] == '来やすい') & (A1['人気'] == 1)),
               ('数だけ 型なし・1番人気', (A1['型'] == '型なし') & (A1['人気'] == 1))):
    Q = A1[m]; s = f' {lab}：'
    for bet, col in (('単勝', '単払'), ('複勝', '複払')):
        parts = []
        for g in 'AB':
            R = Q[Q['期'] == g]; parts.append(f'{g} {len(R):,}頭・的中 {(R[col] > 0).mean() * 100:.1f}%・戻り {R[col].sum() / (100 * len(R)) * 100:.1f}%')
        r, l, u = dci(Q, col); s += f'\n   {bet}：' + '／'.join(parts) + f'／合わせ {r:.1f}%（{l:.1f}〜{u:.1f}）'
        if lab.startswith('G1') or lab.startswith('G2'):
            ok = all(Q[Q['期'] == g][col].sum() / (100 * max(len(Q[Q['期'] == g]), 1)) >= 1 for g in 'AB') and l > 100
            if ok: hit.append(f'{lab} の{bet}')
    print(s)
print('判断：', '勝負になる → ' + '、'.join(hit) if hit else '勝負になる形は無い（数字を伝えるだけ）')
