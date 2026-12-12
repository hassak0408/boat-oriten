# RT2：RT1 で足した材料を、ローテーションだけ（r）・馬場だけ（g）に分けて、元（b）とくらべる（検証計画 RT2。数える前に書いた：4db4001。数だけ・判断はしない）
# 参考に、同じレースで RT1 の新（両方 n）−元 も出す（nk_rt1 の出力がそろう分だけ）
import glob, numpy as np, pandas as pd
rng = np.random.default_rng(1212)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']
fs = sorted(glob.glob(f'{ST}/data/exp/nk_rt2_pred_*.csv.gz')); print('ファイル', [f[-11:-7] for f in fs])
M = pd.concat([pd.read_csv(f, dtype={k: str for k in K}) for f in fs], ignore_index=True)
M['rid'] = M.groupby(K, sort=False).ngroup()
M = M[M.groupby('rid')['勝'].transform('sum') == 1].copy()
M['日'] = M['競走年月日'].astype(str).str[:8]; M['期'] = np.where(M['日'] <= '20231231', 'A', 'B')
cap = np.minimum(3, M.groupby('rid')['rid'].transform('size'))
for t in ('b', 'r', 'g'):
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
for t, nm in (('r', 'ローテーションだけ（間隔2・叩き戦目）'), ('g', '馬場だけ（重走・良走・重着率・良着率・道悪差・同馬場走・同馬場着率）')):
    print(f'■ {nm} − 元（1000倍。負なら足した方が良い）')
    for lab, d, u in (('1着', L1(M[f'p1_{t}'].to_numpy()) - L1(M['p1_b'].to_numpy()), w),
                      ('3着内', L3(M[f'p3_{t}'].to_numpy()) - L3(M['p3_b'].to_numpy()), np.ones(len(M)))):
        s = [f'{g} ' + '{:+.2f}（{:+.2f}〜{:+.2f}）'.format(*ci(d, u, per == g)) for g in ('A', 'B')]
        s.append('合わせ {:+.2f}（{:+.2f}〜{:+.2f}）'.format(*ci(d, u, allm)))
        print(f'  {lab}の当て分け：' + '・'.join(s))
    for g in ('A', 'B'):
        Q = M[per == g]; top = lambda c: Q.loc[Q.groupby('rid')[c].idxmax(), '勝'].mean() * 100
        print(f'  AIの1番手の1着 {g}：元 {top("p1_b"):.1f}% → {top(f"p1_{t}"):.1f}%')

# 参考：RT1 の新（両方）−元（同じレースだけ）
f1 = sorted(glob.glob(f'{ST}/data/exp/nk_rt1_pred_*.csv.gz'))
if f1:
    R = pd.concat([pd.read_csv(f, dtype={k: str for k in K}, usecols=K + ['馬番', 'pl_1_b_def', 'pl_1_n_def']) for f in f1], ignore_index=True)
    X = M[K + ['馬番', 'rid', '日', '期', '勝', 'p1_b']].merge(R, on=K + ['馬番'], how='inner')
    sz = M.groupby('rid').size()
    X = X[X.groupby('rid')['rid'].transform('size').to_numpy() == sz.reindex(X['rid']).to_numpy()].copy()
    for t in ('b', 'n'):
        X[f'q_{t}'] = X[f'pl_1_{t}_def'] / X.groupby('rid')[f'pl_1_{t}_def'].transform('sum')
    wx = X['勝'].to_numpy().astype(float); dx = (-np.log(np.clip(X['q_n'], 1e-9, None)) + np.log(np.clip(X['q_b'], 1e-9, None))).to_numpy() * wx
    print('参考：RT1 の両方 − 元（同じレース {:,}）1着 {:+.2f}（{:+.2f}〜{:+.2f}）'.format(X['rid'].nunique(), *ci(dx, wx, np.ones(len(X), bool), X['日'].to_numpy())))
    print('  元どうしの差（RT1 の元 − RT2 の元、0 に近ければ同じ作り）：{:+.3f}'.format(float(((-np.log(np.clip(X['q_b'], 1e-9, None)) + np.log(np.clip(X['p1_b'], 1e-9, None))) * wx).sum() / wx.sum() * 1000)))
