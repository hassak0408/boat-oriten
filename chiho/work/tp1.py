# TP1：AIの1番手が型とぶつかる時（検証計画 TP1。決めごとは数える前に書いた：79177ad）
# 使い方：python3 tp1.py nar ／ python3 tp1.py jra
# AI＝今の一覧と同じ作り方の 2021〜2026年の見込み（地方 N6＝nk_m6_pred の pl_1_EV・pl_3_EV、中央 M8＝m8_pred の p1_EV・p3_EV）。
# 型＝ZR1・ZR2 の f（nk_z2r_pred・z2r_pred）と今のしきい。期 A＝2021〜23年、B＝2024〜26年。幅は日を単位にした95%（2,000回）。
import glob, sys, numpy as np, pandas as pd
rng = np.random.default_rng(1205)
ST = '/home/claude/chiho-keiba'; WHO = sys.argv[1] if len(sys.argv) > 1 else 'nar'
if WHO == 'nar':
    K = ['競馬場', '競走年月日', 'レース番号']; UP, DOWN = 0.2964, -0.8271
    fa, fz = f'{ST}/data/exp/nk_m6_pred_*.csv.gz', f'{ST}/data/exp/nk_z2r_pred_*.csv.gz'; c1, c3 = 'pl_1_EV', 'pl_3_EV'
else:
    K = ['年月日', '場', 'R']; UP, DOWN = 0.165, -0.2528
    fa, fz = f'{ST}/jra/exp/m8_pred_*.csv.gz', f'{ST}/jra/exp/z2r_pred_*.csv.gz'; c1, c3 = 'p1_EV', 'p3_EV'
rd = lambda pat, cols: pd.concat([pd.read_csv(f, dtype={k: str for k in K}, usecols=lambda c: c in cols) for f in sorted(glob.glob(pat))], ignore_index=True)
A = rd(fa, K + ['馬番', '勝', '3着内', c1, c3])
Z = rd(fz, K + ['馬番', 'f', 'pm', '単', '単勝オッズ'])
n_a, n_z = len(A), len(Z)
M = A.merge(Z, on=K + ['馬番'], how='inner')
M = M[M[c1].notna() & M['f'].notna() & (M['pm'] > 0)].copy()
M['rid'] = M.groupby(K, sort=False).ngroup()
# レースの頭数がそろっているか（片方にしか無い馬がいるレースは外す）
na = A.groupby(K).size().rename('na'); nz = Z.groupby(K).size().rename('nz')
M = M.join(na, on=K).join(nz, on=K); M['nm'] = M.groupby('rid')['rid'].transform('size'); M = M[(M['nm'] == M['na']) & (M['nm'] == M['nz'])].copy()
M['p1'] = M[c1] / M.groupby('rid')[c1].transform('sum'); M['p3'] = M[c3]
M['pmn'] = M['pm'] / M.groupby('rid')['pm'].transform('sum')
M['勝'] = pd.to_numeric(M['勝'], errors='coerce').fillna(0).astype(int); M['3着内'] = pd.to_numeric(M['3着内'], errors='coerce').fillna(0).astype(int)
M['単払'] = (pd.to_numeric(M['単'], errors='coerce').fillna(0.0) if WHO == 'nar' else M['勝'] * pd.to_numeric(M['単勝オッズ'], errors='coerce').fillna(0.0) * 100)
M['日'] = M[K[1] if WHO == 'nar' else '年月日'].astype(str).str.replace('-', '', regex=False).str[:8]
M['期'] = np.where(M['日'] <= '20231231', 'A', 'B')
M['型'] = np.where(M['f'] >= UP, '来やすい型', np.where(M['f'] <= DOWN, '来にくい型', '印なし'))
M['_no'] = pd.to_numeric(M['馬番'], errors='coerce')
T = M.sort_values(['rid', 'p1', '_no'], ascending=[True, False, True]).drop_duplicates('rid')      # AIの1番手
print(f"{'地方' if WHO == 'nar' else '中央'}：AIの見込み {n_a} 頭・型の f {n_z} 頭 → つないで頭数のそろったレース {M['rid'].nunique()}（{M['日'].min()}〜{M['日'].max()}）")
print('1番手の型の割合', (T['型'].value_counts(normalize=True) * 100).round(1).to_dict())

def boot(G, cols, B=2000):
    """日ごとの和を取り直す。cols の各組（分子, 分母）の比を、同じ取り直しで返す"""
    du, ix = np.unique(G['日'].to_numpy(), return_inverse=True); W = rng.poisson(1.0, (B, len(du)))
    out = {}
    for name, (a, b) in cols.items():
        sa = np.bincount(ix, G[a].to_numpy(float), len(du)); sb = np.bincount(ix, G[b].to_numpy(float), len(du))
        with np.errstate(invalid='ignore', divide='ignore'): out[name] = (sa.sum() / sb.sum(), (W @ sa) / (W @ sb))
    return out

rows = {}; dif = {}
for per in 'AB':
    P = T[T['期'] == per]
    # 型ごとの比を、同じ日の取り直しで出すために、型ごとの列を作る
    G = P[['日']].copy()
    for t in ('来やすい型', '印なし', '来にくい型'):
        m = (P['型'] == t).to_numpy()
        G[f'w_{t}'] = P['勝'].to_numpy() * m; G[f'p_{t}'] = P['p1'].to_numpy() * m; G[f'm_{t}'] = P['pmn'].to_numpy() * m
        G[f'w3_{t}'] = P['3着内'].to_numpy() * m; G[f'p3_{t}'] = P['p3'].to_numpy() * m
    R = boot(G, {**{f'ai_{t}': (f'w_{t}', f'p_{t}') for t in ('来やすい型', '印なし', '来にくい型')},
                 **{f'mk_{t}': (f'w_{t}', f'm_{t}') for t in ('来やすい型', '印なし', '来にくい型')},
                 **{f'ai3_{t}': (f'w3_{t}', f'p3_{t}') for t in ('来やすい型', '印なし', '来にくい型')}})
    for t in ('来やすい型', '印なし', '来にくい型'):
        S = P[P['型'] == t]
        r_ai, b_ai = R[f'ai_{t}']; r_mk, b_mk = R[f'mk_{t}']; r3, b3 = R[f'ai3_{t}']
        rows[(t, per)] = dict(n=len(S), w=int(S['勝'].sum()), p=S['p1'].sum(), m=S['pmn'].sum(), ai=r_ai, ai_lo=np.nanpercentile(b_ai, 2.5), ai_hi=np.nanpercentile(b_ai, 97.5),
                              mk=r_mk, mk_lo=np.nanpercentile(b_mk, 2.5), mk_hi=np.nanpercentile(b_mk, 97.5), w3=int(S['3着内'].sum()), ai3=r3,
                              ai3_lo=np.nanpercentile(b3, 2.5), ai3_hi=np.nanpercentile(b3, 97.5), roi=S['単払'].mean() if len(S) else np.nan)
        if t != '印なし':
            d = b_ai - R['ai_印なし'][1]; dif[(t, per)] = (r_ai - R['ai_印なし'][0], np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5))

print('\n■ AIの1番手を型で分けた1着（A＝2021〜23年、B＝2024〜26年）')
for t in ('来やすい型', '印なし', '来にくい型'):
    s = f'{t}：'
    for per in 'AB':
        r = rows[(t, per)]
        s += f" {per} {r['n']}レース・1着 {r['w']}（{r['w'] / max(r['n'], 1) * 100:.1f}%）・AIの見込み {r['p'] / max(r['n'], 1) * 100:.1f}%・実際÷AI {r['ai']:.3f}（{r['ai_lo']:.3f}〜{r['ai_hi']:.3f}）・実際÷市場 {r['mk']:.3f}（{r['mk_lo']:.3f}〜{r['mk_hi']:.3f}）"
        if t != '印なし': a, lo, hi = dif[(t, per)]; s += f"・印なしとの差 {a:+.3f}（{lo:+.3f}〜{hi:+.3f}）"
        s += '／'
    print(s.rstrip('／'))
print('\n■ 決めごとの判断')
k = [(per, rows[('来にくい型', per)], dif[('来にくい型', per)]) for per in 'AB']
down = all(r['ai_hi'] < 1 and d[2] < 0 for _, r, d in k)
k2 = [(per, rows[('来やすい型', per)], dif[('来やすい型', per)]) for per in 'AB']
up = all(r['ai_lo'] > 1 and d[1] > 0 for _, r, d in k2)
print('割り引く（来にくい型の1番手は AI の見込みより来ない）' if down else '割り引くの条件：満たさない')
print('上乗せ（来やすい型の1番手は AI の見込みより来る）' if up else '上乗せの条件：満たさない')
if not down and not up: print('→ 型で AI の1番手の当たり方は変わらない')
print('\n■ 数字だけ：3着内（実際÷AIの3着内の見込み）と単勝の回収')
for t in ('来やすい型', '印なし', '来にくい型'):
    print(f'{t}：' + '／'.join(f" {per} 3着内 {rows[(t, per)]['w3']}（{rows[(t, per)]['w3'] / max(rows[(t, per)]['n'], 1) * 100:.1f}%）・実際÷AI {rows[(t, per)]['ai3']:.3f}（{rows[(t, per)]['ai3_lo']:.3f}〜{rows[(t, per)]['ai3_hi']:.3f}）・回収 {rows[(t, per)]['roi']:.0f}%" for per in 'AB'))
