# HC1：中央のハンデ戦で AI の見込みが強すぎないか（検証計画 HC1。決めごとは数える前に書いた：5d11e5d）
import glob, json, numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
rng = np.random.default_rng(1212)
ST = '/home/claude/chiho-keiba'; KEY = ['年月日', '場', 'R']
FX = json.load(open('/home/claude/boat-oriten/chiho/jra/jra_fix.json', encoding='utf-8'))
a, b, fm = FX['1着の付け直し']['a'], FX['1着の付け直し']['b'], FX['1着の付け直し']['中央で初めて走る馬（新馬以外）に掛ける値']
c, f = FX['3着内の付け直し']['c'], FX['着差のモデル']['f']; BF = FX['3着内の帯の直し']
rd = lambda pat: pd.concat([pd.read_csv(x, dtype={k: str for k in KEY}) for x in sorted(glob.glob(pat))], ignore_index=True)
D = rd(f'{ST}/jra/exp/m8_pred_*.csv.gz'); M7 = rd(f'{ST}/jra/exp/m7_pred_202[1-6].csv.gz')[KEY + ['馬番', 'h', 'mg']]
D = D.merge(M7, on=KEY + ['馬番'], how='inner'); D = D[D['n'] >= 5].sort_values(KEY + ['馬番']).reset_index(drop=True)
D['日'] = D['年月日'].astype(str).str.replace('-', '').str[:8]
R = pd.concat([pd.read_csv(x, dtype=str, keep_default_na=False, usecols=['年月日', '場', 'R', '重量', '格', '条件']) for yy in range(2021, 2027) for x in glob.glob(f'{ST}/jra/data/{yy}/*_races.csv.gz')], ignore_index=True)
R['日'] = R['年月日'].str.replace('-', '').str[:8]; R = R.drop(columns=['年月日']).drop_duplicates(['日', '場', 'R'])
D['R'] = D['R'].astype(str); R['R'] = R['R'].astype(str)
D = D.merge(R, on=['日', '場', 'R'], how='left')
print('重量が無いレースの行', int(D['重量'].isna().sum()), '／', len(D)); D = D[D['重量'].notna()].reset_index(drop=True)
D['g'] = D.groupby(KEY, sort=False).ngroup(); G = D['g'].values; NG = G.max() + 1
gs = lambda v: np.bincount(G, v, NG)[G]
n3 = lambda v: np.clip(v * np.minimum(3, D['n'].values) / gs(v), 1e-4, 0.97)
first = ((D['走数'] == 0) & (D['新馬'] == 0)).values
hh = n3(D['h'].values); p1 = D['p1_EV'].values / gs(D['p1_EV'].values)
s = a * np.log(np.clip(p1, 1e-6, None)) + b * np.log(np.clip(hh, 1e-6, None)); s = s - pd.Series(s).groupby(G).transform('max').values
x = np.exp(s) * np.where(first, fm, 1.0); P1 = x / gs(x)
base = n3(np.where(first, hh, n3(D['p3_EV'].values)))
m = D['mg'].values - pd.Series(D['mg'].values).groupby(G).transform('mean').values
P3 = n3(base ** c * np.exp(-f * m))
P3 = n3(P3 * np.asarray(BF['値'])[np.clip(np.searchsorted(BF['帯'], P3, side='right') - 1, 0, len(BF['値']) - 1)])  # KJ2
y1 = D['勝'].values.astype(float) if '勝' in D else (pd.to_numeric(D['着'], errors='coerce') == 1).values.astype(float)
y3 = D['3着内'].values.astype(float) if '3着内' in D else (pd.to_numeric(D['着'], errors='coerce') <= 3).values.astype(float)
per = np.where(D['年'] <= 2023, 'A', 'B'); day = D['日'].values; hc = (D['重量'] == 'ハンデ').values
print(f'{NG:,}レース（ハンデ {len(np.unique(G[hc])):,}）・{len(D):,}頭')
print('重量', D.groupby('重量')['g'].nunique().to_dict())
def tab(p, y, bands, labs, nm):
    T = pd.DataFrame({'h': np.where(hc, 'ハンデ', 'ほか'), 'b': pd.cut(p, bands, labels=labs, right=False), 'per': per, 'y': y, 'p': p}).groupby(['h', 'b', 'per'], observed=True).agg(頭=('y', 'size'), 実=('y', 'sum'), 見=('p', 'sum'))
    T['実÷見'] = (T['実'] / T['見']).round(3); print(nm); print(T.reset_index().pivot_table(index=['h', 'b'], columns='per', values=['頭', '実÷見'], observed=True).to_string())
tab(P3, y3, [0, .1, .3, .5, 1.01], ['〜10', '10〜30', '30〜50', '50〜'], '3着内の帯')
tab(P1, y1, [0, .05, .15, .30, 1.01], ['〜5', '5〜15', '15〜30', '30〜'], '1着の帯')
# AIの上位3頭（3着内の順）が3着内に何頭来たか
rk = pd.Series(P3).groupby(G).rank(ascending=False, method='first').values
T3 = pd.DataFrame({'g': G, 'h': hc, 'per': per, 'top': (rk <= 3) & (y3 == 1)}).groupby(['g', 'h', 'per'])['top'].sum().reset_index()
print('AIの上位3頭のうち3着内に来た頭数の平均', T3.groupby(['h', 'per'])['top'].mean().round(3).to_dict())
def ci(d, den, msk):
    du, ix = np.unique(day[msk], return_inverse=True); A_ = np.bincount(ix, d[msk], len(du)); B_ = np.bincount(ix, den[msk], len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ A_) / (W @ B_)
    return A_.sum() / B_.sum(), np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)
def q1(t):
    z = np.where(hc, t * np.log(P1), np.log(P1)); z = z - pd.Series(z).groupby(G).transform('max').values; e = np.exp(z); return e / gs(e)
def q3(k):
    lo = np.log(P3 / (1 - P3)); v = 1 / (1 + np.exp(-np.where(hc, k * lo, lo))); return n3(v)
L1 = lambda q: -np.log(np.clip(q, 1e-12, 1)) * y1
L3 = lambda q: -(y3 * np.log(q) + (1 - y3) * np.log(1 - q))
for nm, qf, L, den in (('(1) 1着 p^τ', q1, L1, y1), ('(2) 3着内 κ', q3, L3, np.ones(len(D)))):
    res = []
    for tr, te in (('A', 'B'), ('B', 'A')):
        mt = (per == tr) & hc; me = (per == te) & hc
        opt = minimize_scalar(lambda t: L(qf(t))[mt].sum() / den[mt].sum(), bounds=(0.5, 1.5), method='bounded').x
        r = ci(L(qf(opt)) - L(qf(1.0)), den, me); res.append(r)
        print(f'{nm} {tr}で学んで{te}（ハンデ戦）：値 {opt:.3f}・当て分けの差 {r[0]:+.5f}（{r[1]:+.5f}〜{r[2]:+.5f}）')
    print('  判断：', '入れる形を試す' if all(r[0] < 0 and r[2] < 0 for r in res) else '入れない')
    opt_all = minimize_scalar(lambda t: L(qf(t))[hc].sum() / den[hc].sum(), bounds=(0.5, 1.5), method='bounded').x; print('  全部の期間で決めた値', round(opt_all, 3))
# 数だけ：AIの上位3頭の3着内の見込みの和（AIが見込んだ頭数）と実際
E3 = pd.DataFrame({'g': G, 'h': hc, 'per': per, 'e': np.where(rk <= 3, P3, 0.0), 'a': (rk <= 3) & (y3 == 1)}).groupby(['g', 'h', 'per'])[['e', 'a']].sum().reset_index()
print('AIの上位3頭：見込みの和の平均と実際の平均', E3.groupby(['h', 'per'])[['e', 'a']].mean().round(3).to_dict('index'))
g2 = D.groupby('g')['格'].first(); gh = pd.Series(hc).groupby(G).first()
gr = g2.isin(['GI', 'GII', 'GIII']).values & gh.values
E3['重賞ハンデ'] = gr[E3['g'].values]; print('重賞のハンデ戦', int(gr.sum()), 'レース：', E3[E3['重賞ハンデ']][['e', 'a']].mean().round(3).to_dict())
