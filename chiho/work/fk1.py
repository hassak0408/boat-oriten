# FK1：強い馬のいるレースで、残りの席を複勝で拾う形（検証計画 FK1。決めごとは数える前に書いた：cd79e2b）
import glob, numpy as np, pandas as pd
rng = np.random.default_rng(1211)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']; UP = 0.2964
rows = []
for y in range(2021, 2027):
    M = pd.read_csv(f'{ST}/data/exp/nk_m6_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '年', '人気', '3着内', 'pl_1_EV'])
    Z = pd.read_csv(f'{ST}/data/exp/nk_z2r_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', 'f'])
    for D in (M, Z): D['馬番'] = pd.to_numeric(D['馬番'], errors='coerce'); D['レース番号'] = D['レース番号'].astype(str).str.lstrip('0')
    rows.append(M.merge(Z.drop_duplicates(K + ['馬番']), on=K + ['馬番'], how='left'))
H = pd.concat(rows, ignore_index=True).dropna(subset=['馬番', 'pl_1_EV'])
P = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(glob.glob(f'{ST}/data/race/202[1-6]*/*payback*.csv.gz'))], ignore_index=True)
P['レース番号'] = P['レース番号'].astype(str).str.lstrip('0')
pay = {}
for i in (1, 2, 3):
    cn, cp = f'複勝組番{i}', f'複勝払戻金{i}（円）'
    if cn not in P: continue
    a = pd.to_numeric(P[cn], errors='coerce'); v = pd.to_numeric(P[cp].astype(str).str.replace(',', ''), errors='coerce'); ok = a.notna() & v.notna()
    for k1, k2, k3, aa, vv in zip(P.loc[ok, '競馬場'], P.loc[ok, '競走年月日'], P.loc[ok, 'レース番号'], a[ok], v[ok]):
        pay.setdefault((k1, k2, k3), {})[int(aa)] = float(vv)
out = []
for k, g in H.groupby(K, sort=False):
    pk = pay.get(k)
    if pk is None or len(g) < 5: continue
    p1 = g['pl_1_EV'].to_numpy(); n = len(g); idx = np.clip(np.round(50 + 10 / np.log(2) * np.log(np.maximum(p1, 1e-4) * n) - 1), 0, 100)
    o = list(np.lexsort((-p1, -idx))); rk = np.empty(n, int); rk[o] = np.arange(1, n + 1)
    lab = '1頭抜け' if idx[o[0]] - idx[o[1]] >= 10 else ('2頭抜け' if idx[o[2]] < 50 else '拮抗')
    a1 = int(g['3着内'].iloc[o[0]] == 1); a2 = int(g['3着内'].iloc[o[1]] == 1)
    for j in range(n):
        b = int(g['馬番'].iloc[j]); f = g['f'].iloc[j]
        out.append((k[1], int(g['年'].iloc[0]), lab, rk[j], int(b in pk), pk.get(b, 0.0), g['人気'].iloc[j], int(f == f and f >= UP), a1, a2))
D = pd.DataFrame(out, columns=['日', '年', '札', '順', '当', '払', '人気', '来やすい', '1位3着内', '2位3着内'])
D['期'] = np.where(D['年'] <= 2023, 'A', 'B')


def ci(Q):
    du, ix = np.unique(Q['日'].to_numpy(), return_inverse=True)
    a = np.bincount(ix, Q['払'].to_numpy(float), len(du)); b = np.bincount(ix, np.full(len(Q), 100.0), len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ b)
    return a.sum() / b.sum() * 100, np.nanpercentile(r, 2.5) * 100, np.nanpercentile(r, 97.5) * 100


FORMS = [('1頭抜け', '指数2位', lambda Q: Q['順'] == 2), ('1頭抜け', '指数3位', lambda Q: Q['順'] == 3), ('1頭抜け', '指数4〜5位', lambda Q: Q['順'].between(4, 5)),
         ('1頭抜け', '指数2〜5位の来やすい型', lambda Q: Q['順'].between(2, 5) & (Q['来やすい'] == 1)),
         ('2頭抜け', '指数3位', lambda Q: Q['順'] == 3), ('2頭抜け', '指数4〜5位', lambda Q: Q['順'].between(4, 5)), ('2頭抜け', '指数3〜5位の来やすい型', lambda Q: Q['順'].between(3, 5) & (Q['来やすい'] == 1)),
         ('拮抗', '指数2位（くらべ）', lambda Q: Q['順'] == 2), ('拮抗', '指数3位（くらべ）', lambda Q: Q['順'] == 3)]
for lab, nm, fn in FORMS:
    Q = D[(D['札'] == lab)]; Q = Q[fn(Q)]
    s = []; okk = []
    for g in ('A', 'B'):
        R = Q[Q['期'] == g]; r = R['払'].sum() / (100 * len(R)) * 100; okk.append(r >= 100)
        s.append(f"{g} {len(R):,}頭 当たり {R['当'].mean() * 100:.1f}%・戻り {r:.1f}%")
    r, lo, hi = ci(Q)
    v = ('使える' if lo > 100 else '向きは良いが決めきれない') if all(okk) else '使えない'
    if lab == '拮抗': v = '（くらべ）'
    pops = '・'.join(f"{pn} {Q[m]['払'].sum() / (100 * max(len(Q[m]), 1)) * 100:.0f}%（{len(Q[m]):,}）" for pn, m in (('1〜3番人気', Q['人気'].le(3)), ('4〜6番人気', Q['人気'].between(4, 6)), ('7番人気以下', Q['人気'].ge(7))))
    print(f'■ {lab}・{nm}：' + '／'.join(s) + f'／合わせ {r:.1f}%（{lo:.1f}〜{hi:.1f}）→ {v}\n   人気で分けた戻り：{pops}')
# 強い馬が3着内の時の、ほかの馬の複勝の払戻（当たった時の平均）：同じ人気で、1頭抜けと拮抗をくらべる
print('数だけ：当たった時の複勝の払戻の平均（指数1位以外の馬）')
for pn, lo_, hi_ in (('2〜3番人気', 2, 3), ('4〜6番人気', 4, 6), ('7番人気以下', 7, 99)):
    s = []
    for lab in ('1頭抜け', '拮抗'):
        Q = D[(D['札'] == lab) & (D['順'] >= 2) & D['人気'].between(lo_, hi_) & (D['当'] == 1)]
        s.append(f"{lab} {Q['払'].mean():.0f}円（{len(Q):,}）")
    print(f'  {pn}：' + '・'.join(s))
