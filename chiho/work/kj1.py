# KJ1：中央の強い見込み（1着35%以上・3着内50%以上）は高めか（検証計画 KJ1。決めごとは数える前に書いた：d141073）
import glob, json, numpy as np, pandas as pd
rng = np.random.default_rng(1211)
ST = '/home/claude/chiho-keiba'; KEY = ['年月日', '場', 'R']
FX = json.load(open('/home/claude/boat-oriten/chiho/jra/jra_fix.json', encoding='utf-8'))
a, b, fm = FX['1着の付け直し']['a'], FX['1着の付け直し']['b'], FX['1着の付け直し']['中央で初めて走る馬（新馬以外）に掛ける値']
c, f = FX['3着内の付け直し']['c'], FX['着差のモデル']['f']
print('本番の値', a, b, fm, c, f)
rd = lambda pat: pd.concat([pd.read_csv(x, dtype={k: str for k in KEY}) for x in sorted(glob.glob(pat))], ignore_index=True)
D = rd(f'{ST}/jra/exp/m8_pred_*.csv.gz'); M7 = rd(f'{ST}/jra/exp/m7_pred_202[1-6].csv.gz')[KEY + ['馬番', 'h', 'mg']]
D = D.merge(M7, on=KEY + ['馬番'], how='inner'); D = D[D['n'] >= 5].sort_values(KEY + ['馬番']).reset_index(drop=True)
D['g'] = D.groupby(KEY, sort=False).ngroup(); G = D['g'].values
gs = lambda v: pd.Series(v).groupby(G).transform('sum').values
n3 = lambda v: np.clip(v * np.minimum(3, D['n'].values) / gs(v), 1e-4, 0.97)
first = ((D['走数'] == 0) & (D['新馬'] == 0)).values
hh = n3(D['h'].values); p1 = D['p1_EV'].values / gs(D['p1_EV'].values)
s = a * np.log(np.clip(p1, 1e-6, None)) + b * np.log(np.clip(hh, 1e-6, None)); s = s - pd.Series(s).groupby(G).transform('max').values
x = np.exp(s) * np.where(first, fm, 1.0); P1 = x / gs(x)
base = n3(np.where(first, hh, n3(D['p3_EV'].values)))
m = D['mg'].values - pd.Series(D['mg'].values).groupby(G).transform('mean').values
P3 = n3(base ** c * np.exp(-f * m))
D['P1'], D['P3'] = P1, P3; D['日'] = D['年月日'].astype(str).str.replace('-', '').str[:8]
D['期'] = np.where(D['年'] <= 2023, 'A', 'B')
print('レース', D['g'].nunique(), '頭', len(D))


def ci(Q, y, p):
    du, ix = np.unique(Q['日'].to_numpy(), return_inverse=True)
    aa = np.bincount(ix, Q[y].to_numpy(float), len(du)); bb = np.bincount(ix, Q[p].to_numpy(float), len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ aa) / (W @ bb)
    return aa.sum() / bb.sum(), np.percentile(r, 2.5), np.percentile(r, 97.5)


res = []
for y, p, bands in (('勝', 'P1', [0, .05, .10, .20, .35, .50, 1.01]), ('3着内', 'P3', [0, .10, .30, .50, .70, 1.01])):
    print(f'\n■ {"1着" if y == "勝" else "3着内"}（実際÷見込み、95%幅）')
    for lo, hi in zip(bands[:-1], bands[1:]):
        s = f'  {lo * 100:.0f}〜{hi * 100:.0f}%：' if hi < 1 else f'  {lo * 100:.0f}%以上：'
        lows = []
        for g in 'AB':
            Q = D[(D['期'] == g) & (D[p] >= lo) & (D[p] < hi)]
            r = ci(Q, y, p); lows.append(r[2] < 1)
            s += f'{g} {len(Q):,}頭 見込み {Q[p].mean() * 100:.1f}% 実際 {Q[y].mean() * 100:.1f}% → {r[0]:.3f}（{r[1]:.3f}〜{r[2]:.3f}）／'
        print(s)
        strong = (y == '勝' and lo >= .35) or (y == '3着内' and lo >= .50)
        if strong: res.append(all(lows))
print('\n判断：', '強い見込みは高め（直し方を別の決めごとで）' if any(res) else '高めとは言えない（今のまま）')
