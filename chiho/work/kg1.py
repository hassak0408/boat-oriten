"""KG1（検証計画「馬券内（3着内）の候補の精度」）：AIの3着内の順位と人気を合わせた候補の精度。使い方：python3 kg1.py STORE"""
import sys, glob, json, numpy as np, pandas as pd
from scipy.optimize import minimize
ST = sys.argv[1]; K = ['競馬場', '競走年月日', 'レース番号']
D = pd.concat([pd.read_csv(f'{ST}/data/exp/nk_m6_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '年', '勝', '3着内', '人気', 'pl_1_EV', 'pl_3_EV']) for y in range(2021, 2027)], ignore_index=True)
# 2着まで：着順は一覧の材料に無いので、レース結果から足す
rs = []
for y in range(2021, 2027):
    for f in sorted(glob.glob(f'{ST}/data_all/race/{y}*/*horselist*.csv.gz')):
        d = pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬番', '着順']); rs.append(d[d['競馬場'].isin(['盛岡', '水沢', '園田', '姫路', '笠松'])])
R = pd.concat(rs, ignore_index=True)
for d in (D, R):
    d['馬番'] = pd.to_numeric(d['馬番'], errors='coerce'); d['レース番号'] = d['レース番号'].astype(str).str.lstrip('0'); d['日'] = d['競走年月日'].str.replace(r'\D', '', regex=True)
R['着'] = pd.to_numeric(R['着順'], errors='coerce'); k = ['競馬場', '日', 'レース番号', '馬番']
D = D.merge(R.dropna(subset=['馬番']).drop_duplicates(k)[k + ['着']], on=k, how='left').dropna(subset=['人気', 'pl_3_EV', '着'])
g = ['競馬場', '日', 'レース番号']; D['n'] = D.groupby(g)['馬番'].transform('size'); D = D[D['n'] >= 5].copy(); D['g'] = D.groupby(g, sort=False).ngroup()
D['y3'] = (D['着'] <= 3).astype(int); D['y2'] = (D['着'] <= 2).astype(int); D['r'] = D.groupby('g')['pl_3_EV'].rank(ascending=False, method='first'); D['期'] = np.where(D['年'] <= 2023, 'A', 'B')
D['帯'] = pd.cut(D['n'], [0, 7, 9, 11, 20], labels=False); D['人'] = D['人気'].clip(upper=12)
print('レース', D['g'].nunique(), D.groupby('期')['g'].nunique().to_dict())
D['AI順'] = pd.cut(D['r'], [0, 1, 3, 5, 20], labels=['1位', '2〜3位', '4〜5位', '6位〜']); D['人気帯'] = pd.cut(D['人気'], [0, 3, 6, 20], labels=['1〜3番人気', '4〜6番人気', '7番人気〜'])
t = D.groupby(['AI順', '人気帯', '期'], observed=True).agg(頭=('y3', 'size'), 三=('y3', 'mean'), 二=('y2', 'mean')).unstack('期')
u = D.groupby(['AI順', '人気帯'], observed=True).agg(頭=('y3', 'size'), 三=('y3', 'mean'), 二=('y2', 'mean')); print('\n（合わせ）', {f'{a}×{b}': (int(r['頭']), round(r['三'] * 100, 1), round(r['二'] * 100, 1)) for (a, b), r in u.iterrows()})
print('\n(1) 升ごと（AIの3着内の順位 × 人気）')
for (a, b), r in t.iterrows(): print(f"  {a} × {b}：{int(r[('頭','A')]):,}／{int(r[('頭','B')]):,}頭　3着内 {r[('三','A')]*100:.1f}／{r[('三','B')]*100:.1f}%　2着まで {r[('二','A')]*100:.1f}／{r[('二','B')]*100:.1f}%　{'○' if abs(r[('三','A')]-r[('三','B')])<=0.05 else '× そろわない'}")
lo = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
rng = np.random.default_rng(1229); out = {}


def top(X, s, kk):
    r = X.groupby('g')[s].rank(ascending=False, method='first'); Y = X[r <= kk]; q = Y.groupby('g').agg(三=('y3', 'sum'), 二=('y2', 'sum')); return q


for tr, te in (('A', 'B'), ('B', 'A')):
    L, X = D[D['期'] == tr], D[D['期'] == te].copy(); m = L.groupby(['人', '帯'])['y3'].mean(); mk = lambda Q: np.array([m.get((a, b), 0.05) for a, b in zip(Q['人'], Q['帯'])])
    a1, b1, y = lo(L['pl_3_EV'].values), lo(mk(L)), L['y3'].values
    f = lambda w: -np.mean(y * np.log(1 / (1 + np.exp(-(w[0] + w[1] * a1 + w[2] * b1)))) + (1 - y) * np.log(1 - 1 / (1 + np.exp(-(w[0] + w[1] * a1 + w[2] * b1)))))
    w = minimize(f, [0, .5, .5], method='BFGS').x; X['mk'] = mk(X) - X['人気'] * 1e-6; X['mix'] = 1 / (1 + np.exp(-(w[0] + w[1] * lo(X['pl_3_EV'].values) + w[2] * lo(mk(X))))); print(f'\n(2) {tr} で決めて {te} へ：重み AI {w[1]:.2f}・人気 {w[2]:.2f}')
    ll = lambda p: -np.mean(X['y3'] * np.log(np.clip(p, 1e-4, 1)) + (1 - X['y3']) * np.log(np.clip(1 - p, 1e-4, 1))); print('   3着内の当て分け AIだけ', round(ll(X['pl_3_EV']), 4), '人気だけ', round(ll(X['mk']), 4), '合わせて', round(ll(X['mix']), 4))
    day = X.groupby('g')['日'].first()
    for kk in (3, 4, 5):
        q = {s: top(X, s, kk) for s in ('pl_3_EV', 'mk', 'mix')}; line = []
        for s, nm in (('pl_3_EV', 'AIだけ'), ('mk', '人気だけ'), ('mix', '合わせて')): line.append(f"{nm} 3着内{q[s]['三'].mean():.3f}頭・馬連{(q[s]['二'] >= 2).mean() * 100:.1f}%・ワイド{(q[s]['三'] >= 2).mean() * 100:.1f}%")
        print(f'   {kk}頭選ぶ：' + ' ／ '.join(line))
        if kk == 4:
            dd = np.unique(day.values, return_inverse=True)[1]; W = rng.poisson(1.0, (2000, dd.max() + 1)); N = np.bincount(dd)
            for s, nm in (('pl_3_EV', 'AIだけ'), ('mk', '人気だけ')):
                e = (q['mix']['三'] - q[s]['三']).values; v = (W @ np.bincount(dd, e)) / (W @ N); print(f'      合わせて − {nm}：{e.mean():+.4f}頭（95%幅 {np.percentile(v, 2.5):+.4f}〜{np.percentile(v, 97.5):+.4f}）')
