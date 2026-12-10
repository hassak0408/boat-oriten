# RT1：ローテーションと馬場の得手不得手の材料を足した N6（新 n）と元の N6（b）のくらべ（検証計画 RT1。決めごとは数える前に書いた：4735f29）
import glob, numpy as np, pandas as pd
rng = np.random.default_rng(1210)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']
fs = sorted(glob.glob(f'{ST}/data/exp/nk_rt1_pred_*.csv.gz')); print('ファイル', [f[-11:-7] for f in fs])
M = pd.concat([pd.read_csv(f, dtype={k: str for k in K}) for f in fs], ignore_index=True)
M['rid'] = M.groupby(K, sort=False).ngroup()
M = M[M.groupby('rid')['勝'].transform('sum') == 1].copy()
M['日'] = M['競走年月日'].astype(str).str[:8]; M['期'] = np.where(M['日'] <= '20231231', 'A', 'B')
cap = np.minimum(3, M.groupby('rid')['rid'].transform('size'))
for t in ('b', 'n'):
    for v in ('act', 'def'):
        M[f'p1_{t}_{v}'] = M[f'pl_1_{t}_{v}'] / M.groupby('rid')[f'pl_1_{t}_{v}'].transform('sum')
        q = M[f'pl_3_{t}_{v}'].clip(1e-4, None); M[f'p3_{t}_{v}'] = (q * cap / q.groupby(M['rid']).transform('sum')).clip(1e-4, 0.97)
w = M['勝'].to_numpy(); y3 = M['3着内'].to_numpy()
L1 = lambda p: -np.log(np.clip(p, 1e-9, None)) * w
L3 = lambda q: -(y3 * np.log(q) + (1 - y3) * np.log(1 - q))


def ci(d, u, m):
    du, ix = np.unique(M['日'].to_numpy()[m], return_inverse=True)
    a = np.bincount(ix, d[m], len(du)); b = np.bincount(ix, u[m], len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ b)
    return a.sum() / b.sum() * 1000, np.nanpercentile(r, 2.5) * 1000, np.nanpercentile(r, 97.5) * 1000


per = M['期'].to_numpy(); res = {}
print(f'{M["rid"].nunique():,}レース・{len(M):,}頭（A {M.loc[per == "A", "rid"].nunique():,}・B {M.loc[per == "B", "rid"].nunique():,}）')
for v, vn in (('def', '(ii) 馬場を良（朝のページの形）'), ('act', '(i) 本当の馬場')):
    d1 = L1(M[f'p1_n_{v}'].to_numpy()) - L1(M[f'p1_b_{v}'].to_numpy()); d3 = L3(M[f'p3_n_{v}'].to_numpy()) - L3(M[f'p3_b_{v}'].to_numpy())
    print(f'■ {vn}（新−元。1000倍。負なら新が良い）')
    for nm, d, u in (('1着', d1, w.astype(float)), ('3着内', d3, np.ones(len(M)))):
        s = []
        for g in ('A', 'B'):
            r = ci(d, u, per == g); s.append(f'{g} {r[0]:+.2f}（{r[1]:+.2f}〜{r[2]:+.2f}）')
        r = ci(d, u, np.ones(len(M), bool)); s.append(f'合わせ {r[0]:+.2f}（{r[1]:+.2f}〜{r[2]:+.2f}）')
        print(f'  {nm}の当て分け：' + '・'.join(s))
        if nm == '1着': res[v] = (ci(d, u, per == 'A')[0] < 0 and ci(d, u, per == 'B')[0] < 0 and r[2] < 0)
    for g in ('A', 'B'):
        Q = M[per == g]
        top = lambda c: Q.loc[Q.groupby('rid')[c].idxmax(), '勝'].mean() * 100
        print(f'  AIの1番手の1着 {g}：元 {top(f"p1_b_{v}"):.1f}% → 新 {top(f"p1_n_{v}"):.1f}%')
print('判断：', '朝のページの AI に足す' if res['def'] else '昼の見直しで足す形を考える' if res['act'] else '足さない（今のまま）')

# 数だけ
wetm = M['馬場'].isin(['重', '不良']).to_numpy()
d1 = L1(M['p1_n_act'].to_numpy()) - L1(M['p1_b_act'].to_numpy()); r = ci(d1, w.astype(float), wetm)
print(f'数だけ：重・不良のレースだけ（本当の馬場）1着の当て分けの差 {r[0]:+.2f}（{r[1]:+.2f}〜{r[2]:+.2f}）・{M.loc[wetm, "rid"].nunique():,}レース')
for k, nm in ((1, '休み明け初戦（60日以上あいた後の1戦目。初出走を除く）'), (2, '休み明け2戦目')):
    Q = M[(M['叩き戦目'] == k) & ((k != 1) | M['間隔'].notna())]
    print(f'数だけ：{nm} {len(Q):,}頭：1着 {Q["勝"].sum()}・見込み 元 {Q["p1_b_def"].sum():.0f}（実際÷見込み {Q["勝"].sum() / Q["p1_b_def"].sum():.3f}）・新 {Q["p1_n_def"].sum():.0f}（{Q["勝"].sum() / Q["p1_n_def"].sum():.3f}）')
