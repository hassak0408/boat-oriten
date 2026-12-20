# TJ1 の続き（数だけ）：当日の増減で直すと、AIの1番手の1着がどれだけ変わるか（前の期間で決めた値を、もう一方の期間に当てる）
exec(open('tj1.py', encoding='utf-8').read().split("F.test(X")[0])
y = F.y
for tr, te in (('A', 'B'), ('B', 'A')):
    t = F.fit(X, F.per == tr, 1e-4)
    q = F.p * np.exp(X @ t); q = q / F.gs(q)
    m = F.per == te
    out = []
    for nm, pp in (('朝の見込み', F.p), ('増減で直した', q)):
        rk = pd.Series(pp).groupby(F.G).rank(ascending=False, method='first').to_numpy()
        top = m & (rk == 1)
        out.append(f'{nm} 1番手の1着 {y[top].mean() * 100:.2f}%（見込み {pp[top].mean() * 100:.1f}%）')
    ch = (pd.Series(F.p).groupby(F.G).rank(ascending=False, method='first').to_numpy() == 1) != (pd.Series(q).groupby(F.G).rank(ascending=False, method='first').to_numpy() == 1)
    print(f'{tr}→{te}：' + '／'.join(out) + f'／1番手が入れ替わるレース {len(np.unique(F.G[m & ch])) / len(np.unique(F.G[m])) * 100:.1f}%')
