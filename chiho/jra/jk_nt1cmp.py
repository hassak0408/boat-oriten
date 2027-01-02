"""JN1 のくらべ（検証計画「中央にも、ニューラルネットと3着内用の重み」。結果を見る前に置いた）。今の形（cr1_pred の new）＝1着 ∝ 順の木の1着^a × HGBの3着内^b、3着内 ∝（順の木の3着内。中央で初めて走る馬だけ HGB）^c × exp(−f×着差)。
重みは、片方の期間（A＝2021〜23、B＝2024〜26）で決めてもう片方に当てる。枠・偏り・帯の直しは掛けない（どの形にも同じように掛かる物）。判断の形は地方と同じ（chiho/work/ld2_eval.py の Set.cmp）。
使い方：python3 -I jk_nt1cmp.py [0]（0＝2020年だけで NN の回数を選ぶ）"""
import glob, sys, numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, '/home/claude/boat-oriten/chiho/work'); import ld2_eval as E
ST = '/home/claude/chiho-keiba/jra/exp'; K0 = ['年月日', '場', 'R']; rd = lambda p: pd.concat([pd.read_csv(f, dtype={k: str for k in K0}) for f in sorted(glob.glob(f'{ST}/{p}'))], ignore_index=True)


def setup(D):
    D = D.rename(columns={'年月日': '競走年月日', '場': '競馬場', 'R': 'レース番号'}); g = D.groupby(E.K); D = D[(g['勝'].transform('sum') >= 1) & (g['3着内'].transform('sum') >= 3) & (D['n'] >= 5) & (g['馬番'].transform('size') >= 5)].copy()
    D['n'] = D.groupby(E.K)['馬番'].transform('size'); D['人気'] = D.groupby(E.K)['単勝オッズ'].rank(method='first') if '単勝オッズ' in D else 99; return E.Set(D)


def X1(s, p1, h, *nn): return np.column_stack([np.log(np.clip(s.n1(v), 1e-6, 1)) for v in (p1,)] + ([np.log(s.n3(h))] if h is not None else []) + [np.log(np.clip(s.n1(v), 1e-6, 1)) for v in nn])


def X3(s, p3, h, mg, *nn):
    q = s.n3(p3); q = s.n3(np.where(((s.D['走数'] == 0) & (s.D['新馬'] == 0)).to_numpy(), s.n3(h), q)) if h is not None else q
    return np.column_stack([np.log(q)] + ([-(mg - s.gs(mg) / s.n[s.G])] if mg is not None else []) + [np.log(s.n3(s.n3(v))) for v in nn])


def fit1(s, X, m):
    k = np.flatnonzero(m); g = np.unique(s.G[k], return_inverse=True)[1]; Z = X[k]; y = s.y1[k]; st = np.r_[0, np.flatnonzero(np.diff(g)) + 1]; nw = np.bincount(g, y)
    def f(w): a = Z @ w; a = a - np.maximum.reduceat(a, st)[g]; e = np.exp(a); b = e / np.bincount(g, e)[g]; return -(y * np.log(np.clip(b, 1e-12, 1))).sum() / y.sum(), Z.T @ (b * nw[g] - y) / y.sum()
    return minimize(f, np.full(X.shape[1], .4), jac=True, method='L-BFGS-B').x


def fit3(s, X, m):
    y = s.y3[m]; f = lambda c: (lambda q: float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()))(s.n3(np.exp(X @ c))[m]); return minimize(f, np.full(X.shape[1], .4), method='L-BFGS-B', options=dict(ftol=1e-11)).x


def cross(s, a, b, tr, show=''):
    """a・b＝1着・3着内の材料。tr＝（決める行の印, 当てる行の印）の組"""
    p = np.empty(len(s.D)); q = np.empty(len(s.D))
    for t, u in tr:
        w, c = fit1(s, a, t), fit3(s, b, t); z = a @ w; st = np.r_[0, np.flatnonzero(np.diff(s.G)) + 1]; x = s.n1(np.exp(z - np.maximum.reduceat(z, st)[s.G])); v = s.n3(np.exp(b @ c)); p[u] = x[u]; q[u] = v[u]
        if show: print('  ', show, '重み 1着', np.round(w, 3).tolist(), '3着内', np.round(c, 3).tolist())
    return p, q


if __name__ == '__main__':
    if sys.argv[1:] == ['0']:
        D = rd('nt0_pred.csv.gz'); s = setup(D); odd = pd.factorize(s.D['競走年月日'], sort=True)[0] % 2 == 1; tr = ((odd, ~odd), (~odd, odd)); g = lambda c: s.D[c].to_numpy(float); print('2020年 レース', s.N)
        b = cross(s, X1(s, g('p1_木'), None), X3(s, g('p3_木'), None, None), tr); y1 = s.y1 > 0; L = lambda o: (float(-np.log(np.clip(o[0][y1], 1e-9, 1)).mean()), float(-(s.y3 * np.log(o[1]) + (1 - s.y3) * np.log(1 - o[1])).mean())); l0 = L(b); print('木だけ', [round(v, 5) for v in l0])
        l = L(cross(s, X1(s, g('p1_木'), None), X3(s, g('p3_W'), None, None), tr)); print('3着内の木だけ W', round(l[1] - l0[1], 5)); R = {}
        for n in [c[3:] for c in s.D if c.startswith('p1_N')]: l = L(cross(s, X1(s, g('p1_木'), None, g(f'p1_{n}')), X3(s, g('p3_W'), None, None, g(f'p3_{n}')), tr, n)); R[n] = sum(l); print(n, '合計', round(sum(l), 5), '木との差 1着', round(l[0] - l0[0], 5), '3着内', round(l[1] - l0[1], 5))
        print('いちばん小さい', min(R, key=R.get)); raise SystemExit
    C = rd('cr1_pred_20*.csv.gz'); N = rd('nt1_pred_20*.csv.gz'); D = C.merge(N[K0 + ['馬番', '着', 'p1_W', 'p3_W', 'p1_NN', 'p3_NN', 'p1_NA', 'p3_NA']], on=K0 + ['馬番'], how='inner'); print('頭', len(C), len(N), len(D)); s = setup(D); tr = ((s.per == 'A', s.per == 'B'), (s.per == 'B', s.per == 'A')); g = lambda c: s.D[c].to_numpy(float); print('年ごとの頭', s.D.groupby('年').size().to_dict())
    h, mg = g('h_new'), g('mg_new'); a0, b0 = X1(s, g('p1_new'), h), X3(s, g('p3_new'), h, mg); now = cross(s, a0, b0, tr, '今'); O = {}
    for k, t, a, b in (('NN', 'NN と3着内用の重み', X1(s, g('p1_new'), h, g('p1_NN')), X3(s, g('p3_W'), h, mg, g('p3_NN'))), ('NA', '名前も覚える NN と3着内用の重み', X1(s, g('p1_new'), h, g('p1_NA')), X3(s, g('p3_W'), h, mg, g('p3_NA'))), ('両', 'NN・名前の NN の両方と3着内用の重み', X1(s, g('p1_new'), h, g('p1_NN'), g('p1_NA')), X3(s, g('p3_W'), h, mg, g('p3_NN'), g('p3_NA')))): O[k] = cross(s, a, b, tr, k); s.cmp(f'【決めごと】中央：{t} を足した形 と 今', O[k], now)
    s.cmp('中央：3着内の木だけ W に替える と 今（数字だけ）', cross(s, a0, X3(s, g('p3_W'), h, mg), tr), now); y = s.D['年'].to_numpy()[np.r_[0, np.flatnonzero(np.diff(s.G)) + 1]]
    for k, o in O.items(): d = s.L3(o[1]) - s.L3(now[1]); print('  ', k, '年ごとの3着内の差', {int(v): round(float(d[y == v].mean()), 5) for v in np.unique(y)})
