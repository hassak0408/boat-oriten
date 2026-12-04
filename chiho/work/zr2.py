# ZR2：中央の型の理由ごとの当たり方（検証計画 ZR2。決めごとは数える前に書いた：bdfc4e5）。ZR1（zr1.py）の中央版
# 材料は chiho/jra/jk_z2r.py の 2021〜2026年の見込み（Y年は 2017〜Y−1年で学ぶ）。型は今のしきい（jra_fix.json）、理由はページと同じ決まりのいちばん大きい1つ（主な理由）。
# 期 A＝2021〜23年、B＝2024〜26年。型×主な理由ごとに、実際÷市場（Σpm）と実際÷見込み（Σq）の、日を単位にした95%の幅。
import glob, sys, numpy as np, pandas as pd
rng = np.random.default_rng(1204)
ST = '/home/claude/chiho-keiba'; K = ['年月日', '場', 'R']
UP, VERY, DOWN, MIN_PART, MIN_N = 0.165, 0.2269, -0.2528, 0.03, 300
fs = sorted(glob.glob(f'{ST}/jra/exp/z2r_pred_*.csv.gz'))
Z = pd.concat([pd.read_csv(f, dtype={k: str for k in K}) for f in fs], ignore_index=True)
Z = Z[Z['f'].notna() & (Z['pm'] > 0)].copy()
Z['勝'] = pd.to_numeric(Z['勝'], errors='coerce').fillna(0).astype(int); Z['単払'] = Z['勝'] * pd.to_numeric(Z['単勝オッズ'], errors='coerce').fillna(0.0) * 100
Z['競走年月日'] = Z['年月日'].astype(str).str.replace('-', '', regex=False).str[:8]      # 日の単位（zr1 と同じ名前で使う）
Z['rid'] = Z.groupby(K, sort=False).ngroup()
e = Z['pm'] * np.exp(Z['f']); Z['q'] = e / e.groupby(Z['rid']).transform('sum')
Z['期'] = np.where(Z['競走年月日'] <= '20231231', 'A', 'B')
Z['型'] = np.where(Z['f'] >= UP, '来やすい型', np.where(Z['f'] <= DOWN, '来にくい型', ''))
G = [c for c in Z.columns if c.startswith('g_') and c not in ('g_条件', 'g_基')]
labels = [c[2:] for c in G]
V = Z[G].to_numpy(float) * np.where(Z['型'] == '来にくい型', -1.0, 1.0)[:, None]
order = np.argsort(-V, axis=1); top1 = order[:, 0]; top2 = order[:, 1]
v1 = V[np.arange(len(V)), top1]; v2 = V[np.arange(len(V)), top2]
Z['主な理由'] = np.where(v1 >= MIN_PART, np.array(labels, dtype=object)[top1], '理由なし')
Z['2つ目'] = np.where(v2 >= MIN_PART, np.array(labels, dtype=object)[top2], '')
T = Z[Z['型'] != ''].copy()
print(f"材料：{len(fs)} 年・{len(Z)} 頭（{Z['競走年月日'].min()}〜{Z['競走年月日'].max()}）。型の馬 {len(T)}（来やすい型 {int((T['型'] == '来やすい型').sum())}・来にくい型 {int((T['型'] == '来にくい型').sum())}）")
print('寄与の和と f のずれ（最大）', round(float((Z[[c for c in Z.columns if c.startswith('g_')]].sum(axis=1) - Z['f']).abs().max()), 4))
print('型の割合', {k: round(float((Z['型'] == k).mean()) * 100, 1) for k in ('来やすい型', '来にくい型')}, '（かなり', round(float((Z['f'] >= VERY).mean()) * 100, 1), '%）')

def ratio_ci(M, num, den, B=2000):
    d = M['競走年月日'].to_numpy(); du, ix = np.unique(d, return_inverse=True)
    a = np.bincount(ix, M[num].to_numpy(float), len(du)); b = np.bincount(ix, M[den].to_numpy(float), len(du))
    W = rng.poisson(1.0, (B, len(du)))
    with np.errstate(invalid='ignore', divide='ignore'): r = (W @ a) / (W @ b)
    return a.sum() / b.sum(), np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)

def table(T, col):
    rows = []
    for t in ('来やすい型', '来にくい型'):
        for lab, g in T[T['型'] == t].groupby(col):
            if lab == '': continue
            row = {'型': t, '理由': lab}
            for per in 'AB':
                M = g[g['期'] == per]; row[f'{per}頭'] = len(M)
                if len(M) == 0: continue
                rm, lm, um = ratio_ci(M, '勝', 'pm'); rq, lq, uq = ratio_ci(M, '勝', 'q')
                row.update({f'{per}1着': int(M['勝'].sum()), f'{per}市場': rm, f'{per}市場幅': (lm, um), f'{per}見込み': rq, f'{per}見込み幅': (lq, uq),
                            f'{per}回収': M['単払'].mean()})
            rows.append(row)
    return pd.DataFrame(rows)

def show(D):
    out = []
    for _, r in D.iterrows():
        s = f"{r['型']}｜{r['理由']}："
        for per in 'AB':
            if r.get(f'{per}頭', 0) == 0 or pd.isna(r.get(f'{per}市場')): s += f" {per} 0頭"; continue
            lm, um = r[f'{per}市場幅']; lq, uq = r[f'{per}見込み幅']
            s += f" {per} {int(r[f'{per}頭'])}頭・1着{int(r[f'{per}1着'])}・実際÷市場 {r[f'{per}市場']:.2f}（{lm:.2f}〜{um:.2f}）・実際÷見込み {r[f'{per}見込み']:.2f}（{lq:.2f}〜{uq:.2f}）・回収 {r[f'{per}回収']:.0f}%／"
        out.append(s.rstrip('／'))
    return '\n'.join(out)

D = table(T, '主な理由')
print('\n■ 型×主な理由（A＝2021〜23年、B＝2024〜26年。幅は日を単位にした95%）'); print(show(D))
# 決めごと
hits = []
for _, r in D.iterrows():
    if not all(r.get(f'{p}頭', 0) >= MIN_N for p in 'AB'): continue
    lmA, umA = r['A市場幅']; lmB, umB = r['B市場幅']; lqA, uqA = r['A見込み幅']; lqB, uqB = r['B見込み幅']
    if r['型'] == '来やすい型' and umA < 1 and umB < 1: hits.append(f"(a) {r['型']}｜{r['理由']}：来やすい型なのに、A・B とも市場より来ない")
    if r['型'] == '来にくい型' and lmA > 1 and lmB > 1: hits.append(f"(a) {r['型']}｜{r['理由']}：来にくい型なのに、A・B とも市場より来る")
    if lqA > 1 and lqB > 1: hits.append(f"(b) {r['型']}｜{r['理由']}：A・B とも見込みより来る（実際÷見込み A {r['A見込み']:.2f}・B {r['B見込み']:.2f}）")
    if uqA < 1 and uqB < 1: hits.append(f"(b) {r['型']}｜{r['理由']}：A・B とも見込みより来ない（実際÷見込み A {r['A見込み']:.2f}・B {r['B見込み']:.2f}）")
n_ok = int(sum(all(r.get(f'{p}頭', 0) >= MIN_N for p in 'AB') for _, r in D.iterrows()))
print(f'\n■ 決めごとの判断（A・B とも {MIN_N}頭以上の組 {n_ok}）')
print('\n'.join(hits) if hits else '当たる理由なし')
# 数字だけ：2つ目まで
if '--two' in sys.argv:
    T2 = pd.concat([T.assign(理由2=T['主な理由']), T[T['2つ目'] != ''].assign(理由2=T['2つ目'])], ignore_index=True)
    print('\n■ 数字だけ：理由の2つ目まで（どちらかに入る）'); print(show(table(T2, '理由2')))
