# KJ2：中央の3着内の見込みの帯の直し（検証計画 KJ2。決めごとは数える前に書いた：36319e5）。kj1.py と同じ見込みを作ってから
import numpy as np, pandas as pd
src = open('/home/claude/boat-oriten/chiho/work/kj1.py', encoding='utf-8').read().split('def ci(')[0]
g = {}; exec(src, g); D = g['D']; G = g['G']
rng = np.random.default_rng(1212)
BND = [0, .05, .10, .20, .30, .40, .50, .60, .70, .80, 1.01]
D['帯'] = np.digitize(D['P3'], BND[1:-1])
y = D['3着内'].to_numpy(); per = D['期'].to_numpy(); n = D['n'].to_numpy()
L = lambda q: -(y * np.log(q) + (1 - y) * np.log(1 - q))


def fixed(tr):
    T = D[D['期'] == tr]; mult = (T.groupby('帯')['3着内'].sum() / T.groupby('帯')['P3'].sum()).reindex(range(len(BND) - 1)).fillna(1.0)
    q = D['P3'].to_numpy() * mult.reindex(D['帯']).to_numpy()
    q = np.clip(q * np.minimum(3, n) / pd.Series(q).groupby(G).transform('sum').to_numpy(), 1e-4, 0.97)
    return q, mult


for tr, te in (('A', 'B'), ('B', 'A')):
    q, mult = fixed(tr); m = per == te
    d = L(q) - L(D['P3'].to_numpy()); du, ix = np.unique(D['日'].to_numpy()[m], return_inverse=True)
    a = np.bincount(ix, d[m], len(du)); b = np.bincount(ix, np.ones(m.sum()), len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ b)
    print(f'{tr}で決めて{te}に当てる：掛ける値 ' + '・'.join(f'{x:.3f}' for x in mult) + f'\n  当て分けの差 {a.sum() / b.sum() * 1000:+.3f}（1000倍。95%幅 {np.percentile(r, 2.5) * 1000:+.3f}〜{np.percentile(r, 97.5) * 1000:+.3f}）')
    T = D[m].assign(Q=q[m])
    for lo, hi in ((0, .10), (.70, 1.01)):
        U0 = T[(T['P3'] >= lo) & (T['P3'] < hi)]; U1 = T[(T['Q'] >= lo) & (T['Q'] < hi)]
        print(f'  {lo * 100:.0f}{"〜" + str(int(hi * 100)) + "%" if hi < 1 else "%以上"}：今 {U0["3着内"].sum() / U0["P3"].sum():.3f}（{len(U0):,}頭）→ 直し後 {U1["3着内"].sum() / U1["Q"].sum():.3f}（{len(U1):,}頭）')
