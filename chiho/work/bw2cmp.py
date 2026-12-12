# BW2：前走の馬体重・斤量比・前体重差を AI の材料に足した w と、今の本番の材料 n のくらべ（検証計画 BW2。決めごとは数える前に書いた：7aec615）
import glob, numpy as np, pandas as pd
rng = np.random.default_rng(1212)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']
fs = sorted(glob.glob(f'{ST}/data/exp/nk_bw2_pred_*.csv.gz')); print('ファイル', [f[-11:-7] for f in fs])
M = pd.concat([pd.read_csv(f, dtype={k: str for k in K}) for f in fs], ignore_index=True)
M['rid'] = M.groupby(K, sort=False).ngroup()
M = M[M.groupby('rid')['勝'].transform('sum') == 1].copy()
M['日'] = M['競走年月日'].astype(str).str[:8]; M['期'] = np.where(M['日'] <= '20231231', 'A', 'B')
cap = np.minimum(3, M.groupby('rid')['rid'].transform('size'))
for t in ('n', 'w'):
    M[f'p1_{t}'] = M[f'pl_1_{t}_def'] / M.groupby('rid')[f'pl_1_{t}_def'].transform('sum')
    q = M[f'pl_3_{t}_def'].clip(1e-4, None); M[f'p3_{t}'] = (q * cap / q.groupby(M['rid']).transform('sum')).clip(1e-4, 0.97)
w = M['勝'].to_numpy().astype(float); y3 = M['3着内'].to_numpy()
L1 = lambda p: -np.log(np.clip(p, 1e-9, None)) * w
L3 = lambda q: -(y3 * np.log(q) + (1 - y3) * np.log(1 - q))


def ci(d, u, m, dd=None):
    dd = M['日'].to_numpy() if dd is None else dd
    du, ix = np.unique(dd[m], return_inverse=True)
    a = np.bincount(ix, d[m], len(du)); b = np.bincount(ix, u[m], len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ b)
    return a.sum() / b.sum() * 1000, np.nanpercentile(r, 2.5) * 1000, np.nanpercentile(r, 97.5) * 1000


per = M['期'].to_numpy(); allm = np.ones(len(M), bool)
print(f'{M["rid"].nunique():,}レース・{len(M):,}頭（A {M.loc[per == "A", "rid"].nunique():,}・B {M.loc[per == "B", "rid"].nunique():,}）。朝の形（馬場を良）')
res = []
for t, nm in (('w', '前体重・斤量比・前体重差を足した w'),):
    print(f'■ {nm} − 今の n（1000倍。負なら足した方が良い）')
    d1 = L1(M[f'p1_{t}'].to_numpy()) - L1(M['p1_n'].to_numpy()); d3 = L3(M[f'p3_{t}'].to_numpy()) - L3(M['p3_n'].to_numpy())
    rA, rB, rAll = ci(d1, w, per == 'A'), ci(d1, w, per == 'B'), ci(d1, w, allm)
    print('  1着の当て分け：A {:+.2f}（{:+.2f}〜{:+.2f}）・B {:+.2f}（{:+.2f}〜{:+.2f}）・合わせ {:+.2f}（{:+.2f}〜{:+.2f}）'.format(*rA, *rB, *rAll))
    print('  3着内の当て分け：合わせ {:+.2f}（{:+.2f}〜{:+.2f}）'.format(*ci(d3, np.ones(len(M)), allm)))
    for g in ('A', 'B'):
        Q = M[per == g]; top = lambda c: Q.loc[Q.groupby('rid')[c].idxmax(), '勝'].mean() * 100
        print(f'  AIの1番手の1着 {g}：今 {top("p1_n"):.1f}% → {top(f"p1_{t}"):.1f}%')
    ok = rA[0] < 0 and rB[0] < 0 and rAll[2] < 0
    print('判断：', 'AIに足す候補（KS5 を外して本番の試しへ）' if ok else '足さない（KS5 の直しのまま）')
