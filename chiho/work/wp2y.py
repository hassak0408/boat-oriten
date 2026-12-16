# WP2 の続き（数だけ・判断しない）：一番のワイドの組の見込みと実際を年ごとに。WP1 の係数は全部の期間で決めた本番の値
exec(open('wp2.py', encoding='utf-8').read().split("\ndef fit(m, X_, y_, t0):")[0])
NF2 = json.load(open(f'{AN}/nar_fix.json', encoding='utf-8'))['ワイドの3着内の直し']['係数']
q = 1 / (1 + np.exp(-(X @ np.array(NF2)))); gi = g.astype(np.int64)
o = np.lexsort((-q, gi)); gs_ = gi[o]; first_ = np.r_[True, gs_[1:] != gs_[:-1]]
top = o[first_]
yr = pd.Series(gday[top]).str[:4].to_numpy()
for Y_ in sorted(set(yr)):
    m = yr == Y_
    print(f'{Y_}：{m.sum()}レース・一番の組の見込み {q[top][m].mean() * 100:.1f}%・実際 {y[top][m].mean() * 100:.1f}%・差 {(q[top][m].mean() - y[top][m].mean()) * 100:+.1f}')
# 全部の組でも（年ごと）
yr_all = pd.Series(gday).str[:4].to_numpy()
for Y_ in sorted(set(yr_all)):
    m = yr_all == Y_
    print(f'  全部の組 {Y_}：見込みの平均 {q[m].mean() * 100:.2f}%・実際 {y[m].mean() * 100:.2f}%')
