"""検証計画 AB1：能力検査のタイムで、地方での成績がまだ無い馬の AI の見込みが良くなるか。
使い方: python chiho/work/ab1.py <store>
- abl/abl.csv.gz（parse_abl.py が作る）と、全部の場のレース（data_all/race）、AI の見込み（nk_m6_pred の pl_1_EV）、市場の見込み（nk_z2r_pred の pm）を使う。
- 材料は「能検のあとの最初のレース」の馬だけ。log p' = log p + θ・x（レースの中で足して1）。θ は条件付きロジットで、2021〜23年で決めて2024〜26年に当てる向きと、その逆。
- 判断：能検のあとの最初のレースの馬がいる盛岡・水沢のレースで、AI 1番手の1着の数が両方の向きで増えるか（日を単位の取り直し2,000回）。
"""
import os, sys, glob, re, unicodedata, json
import numpy as np, pandas as pd
from scipy.optimize import minimize

store = sys.argv[1]
rng = np.random.default_rng(0)


def nz(s):
    return unicodedata.normalize('NFKC', str(s or '')).replace(' ', '').replace('　', '').strip()


# ---- 能検 ----
ab = pd.read_csv(os.path.join(store, 'abl', 'abl.csv.gz'), dtype={'日付': str})
ab['馬名'] = ab['馬名'].map(nz)
ab = ab[ab['日付'].notna() & ab['馬名'].ne('')].copy()
ab['d'] = pd.to_datetime(ab['日付'], format='%Y%m%d', errors='coerce')
ab = ab[ab['d'].notna()]
ab['ok'] = ab['合否'].fillna('').str.contains('合格') & ~ab['合否'].fillna('').str.contains('不合格')
ab['s1000'] = ab['タイム秒'] / ab['距離'] * 1000
# 基準：岩手は 2016〜2020年、笠松は 2024年の、合格した能検の同じ場・同じ距離の中央値（1000mあたりの秒）
base = {}
for (k, ba), g in ab[ab['ok'] & ab['s1000'].notna()].groupby(['組合', '場']):
    yrs = (2016, 2020) if k == '岩手' else (2024, 2024)
    gg = g[(g['d'].dt.year >= yrs[0]) & (g['d'].dt.year <= yrs[1])]
    for dist, h in gg.groupby('距離'):
        if len(h) >= 10: base[(ba, dist)] = h['s1000'].median()
ab['base'] = [base.get((b, d)) for b, d in zip(ab['場'], ab['距離'])]
ab['spd'] = ab['s1000'] - ab['base']                  # 正＝基準より遅い

# ---- 全部の場のレース（馬名＋生年月日で、前のレースを探す）----
cols = ['競馬場', '競走年月日', 'レース番号', '馬番', '馬名', '生年月日', '齢', '調教師', '着順']
H = []
for f in sorted(glob.glob(os.path.join(store, 'data_all', 'race', '20*', '02_*_horselist.csv.gz'))):
    try: H.append(pd.read_csv(f, usecols=cols, dtype={'競走年月日': str, '生年月日': str}))
    except Exception as e: print('読めない', f, e)
H = pd.concat(H, ignore_index=True)
H['馬名'] = H['馬名'].map(nz)
H['d'] = pd.to_datetime(H['競走年月日'], format='%Y%m%d', errors='coerce')
H = H[H['d'].notna()]
H = H[~H['競馬場'].astype(str).str.contains('ば')]      # ばんえいは除く
print('全部の場のレースの馬', len(H))

# 組合ごとの、レースの場
SITE = {'岩手': ('盛岡', '水沢'), '笠松': ('笠松',)}

# 能検（合格）ごとに、その組合の場で、その日のあと365日以内の最初のレースを探す
links = []
Hk = H.sort_values('d')
byname = {k: g for k, g in Hk.groupby('馬名')}
for r in ab[ab['ok']].itertuples():
    g = byname.get(r.馬名)
    if g is None: continue
    after = g[(g['d'] > r.d) & (g['d'] <= r.d + pd.Timedelta(days=365))]
    if after.empty: continue
    first = after.iloc[0]                                # どこの場でも、能検のあとの最初のレース
    if first['競馬場'] not in SITE[r.組合]: continue
    # 年齢が合うか（1月1日に1つ上がる）
    if pd.notna(r.年齢) and pd.notna(first['齢']):
        if int(first['齢']) - int(r.年齢) != first['d'].year - r.d.year: continue
    # その馬（馬名＋生年月日）が、能検とそのレースのあいだに走っていないか（first が最初なので、ここでは前の能検との重なりだけ見る）
    tr_ok = None
    if isinstance(r.厩舎, str) and isinstance(first['調教師'], str) and r.厩舎 and first['調教師']:
        a, b = nz(r.厩舎), nz(first['調教師']); tr_ok = a[:2] == b[:2]
    links.append({'競馬場': first['競馬場'], '競走年月日': first['競走年月日'], 'レース番号': first['レース番号'], '馬番': first['馬番'],
                  '馬名': r.馬名, '組合': r.組合, '能検日': r.d, 'spd': r.spd, 'days': (first['d'] - r.d).days, '厩舎合う': tr_ok,
                  '前の馬の走数': int(((g['d'] < r.d)).sum()), '距離': r.距離, '区分': r.区分, '受検理由': r.受検理由})
L = pd.DataFrame(links)
# 同じレースの馬に2つの能検がついたら、近い方
L = L.sort_values('能検日').drop_duplicates(['競馬場', '競走年月日', 'レース番号', '馬番'], keep='last')
# 不合格があったか：その合格の前180日以内に、同じ馬名の不合格
fail = ab[~ab['ok']][['馬名', 'd']]
def had_fail(nm, d0):
    f = fail[(fail['馬名'] == nm) & (fail['d'] < d0) & (fail['d'] >= d0 - pd.Timedelta(days=180))]
    return int(len(f) > 0)
L['fail'] = [had_fail(a, b) for a, b in zip(L['馬名'], L['能検日'])]
print('能検のあとの最初のレースにつながった馬', len(L), L.groupby('組合').size().to_dict(), '厩舎が合う', L['厩舎合う'].mean().round(3))

# ---- AI と市場 ----
P = []
for y in range(2021, 2027):
    a = pd.read_csv(os.path.join(store, 'data', 'exp', f'nk_m6_pred_{y}.csv.gz'), dtype={'競走年月日': str})
    z = pd.read_csv(os.path.join(store, 'data', 'exp', f'nk_z2r_pred_{y}.csv.gz'), dtype={'競走年月日': str}, usecols=['競馬場', '競走年月日', 'レース番号', '馬番', 'pm', '五場走数'])
    P.append(a.merge(z[['競馬場', '競走年月日', 'レース番号', '馬番', 'pm']], on=['競馬場', '競走年月日', 'レース番号', '馬番'], how='left'))
P = pd.concat(P, ignore_index=True)
P = P[P['馬番'].notna()].copy(); P['馬番'] = P['馬番'].astype(int); P['レース番号'] = P['レース番号'].astype(int)
P['競走年月日'] = P['競走年月日'].astype(str)
L['競走年月日'] = L['競走年月日'].astype(str); L['馬番'] = L['馬番'].astype(int); L['レース番号'] = L['レース番号'].astype(int)
P = P.merge(L[['競馬場', '競走年月日', 'レース番号', '馬番', 'spd', 'days', 'fail', '組合', '厩舎合う', '前の馬の走数']], on=['競馬場', '競走年月日', 'レース番号', '馬番'], how='left')
P['ab'] = P['days'].notna().astype(int)
P['x_spd'] = P['spd'].clip(-3, 3).fillna(0) * P['ab']     # 速さの差（1000mあたりの秒、±3で切る。基準の無い距離は0）
P['x_days'] = np.log1p(P['days'].fillna(0)) * P['ab']
P['x_fail'] = P['fail'].fillna(0) * P['ab']
P['x_ab'] = P['ab']
P['rid'] = P['競馬場'] + P['競走年月日'] + P['レース番号'].astype(str)
P['p'] = P['pl_1_EV'].clip(1e-6, 1)
P['p'] = P['p'] / P.groupby('rid')['p'].transform('sum')
P['yr'] = P['競走年月日'].str[:4].astype(int)
P['per'] = np.where(P['yr'] <= 2023, 'A', 'B')

# ---- 数だけ①：つながった割合 ----
iw = P[P['競馬場'].isin(['盛岡', '水沢'])]
newc = iw['五場走数'] == 0 if '五場走数' in iw else None
cov = {}
if newc is not None:
    for per, g in iw[newc].groupby('per'):
        cov[per] = {'地方での成績がまだ無い馬（5場で0走）': len(g), 'うち能検がつながった': int(g['ab'].sum()), '割合': round(g['ab'].mean(), 3)}
print('つながった割合', json.dumps(cov, ensure_ascii=False))
print('能検のあとの最初のレースの馬（2021〜26、盛岡・水沢）', int(iw['ab'].sum()), ' 5場で0走のうち', int(iw.loc[newc, 'ab'].sum()) if newc is not None else '')

# ---- 直しの学び（岩手の場だけで学び、岩手で確かめる）----
X = ['x_spd', 'x_days', 'x_fail', 'x_ab']
D = iw.copy()
races_ab = D.groupby('rid')['ab'].transform('max') == 1


def nll(th, df):
    s = np.log(df['p'].values) + df[X].values @ th
    df = df.assign(s=s)
    m = df.groupby('rid')['s'].transform('max')
    lse = np.log(np.exp(df['s'] - m).groupby(df['rid']).transform('sum')) + m
    w = df['勝'].values == 1
    return -(df['s'].values[w] - lse.values[w]).sum() / df.loc[w, 'rid'].nunique()


def fit(df):
    r = minimize(lambda t: nll(t, df), np.zeros(len(X)), method='L-BFGS-B', bounds=[(-5, 5)] * len(X))
    return r.x


def adj(df, th):
    s = np.log(df['p'].values) + df[X].values @ th
    e = np.exp(s - df.assign(s=s).groupby('rid')['s'].transform('max'))
    return e / e.groupby(df['rid']).transform('sum')


def top_hit(df, col):
    i = df.groupby('rid')[col].idxmax()
    t = df.loc[i, ['rid', '勝', '競走年月日']]
    return t


res = {}
for fit_per, test_per in (('A', 'B'), ('B', 'A')):
    tr = D[(D['per'] == fit_per) & races_ab]
    te = D[(D['per'] == test_per) & races_ab].copy()
    th = fit(tr)
    te['p2'] = adj(te, th)
    t0 = top_hit(te, 'p'); t1 = top_hit(te, 'p2')
    m = t0.merge(t1, on=['rid', '競走年月日'], suffixes=('0', '1'))
    diff = m.groupby('競走年月日').apply(lambda g: (g['勝1'] - g['勝0']).sum())
    arr = diff.values.astype(float)
    bs = [arr[rng.integers(0, len(arr), len(arr))].sum() for _ in range(2000)]
    w = te['勝'] == 1
    ll0 = -np.log(te.loc[w, 'p']).mean(); ll1 = -np.log(te.loc[w, 'p2']).mean()
    abh = te[te['ab'] == 1]
    res[f'{fit_per}→{test_per}'] = {
        'θ（速さ・日数・不合格・印）': [round(x, 3) for x in th], 'レース数': int(len(m)),
        '1番手の1着（前）': int(m['勝0'].sum()), '1番手の1着（後）': int(m['勝1'].sum()), '差': int(m['勝1'].sum() - m['勝0'].sum()),
        '差の95%幅': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
        '1着の当て分け（前→後）': [round(ll0, 5), round(ll1, 5)],
        '能検の馬の 実際÷見込み（前→後）': [round(abh['勝'].sum() / abh['p'].sum(), 3), round(abh['勝'].sum() / abh['p2'].sum(), 3)], '能検の馬': int(len(abh))}
print(json.dumps(res, ensure_ascii=False, indent=1))

# ---- 数だけ②：能検の速さの帯ごとの、実際÷市場（pm）と単勝の払戻の割合 ----
pay = []
for f in sorted(glob.glob(os.path.join(store, 'data', 'race', '20*', '01_*_payback.csv.gz'))):
    try: pay.append(pd.read_csv(f, usecols=['競馬場', '競走年月日', 'レース番号', '単勝組番', '単勝払戻金（円）'], dtype={'競走年月日': str}))
    except Exception: pass
pay = pd.concat(pay, ignore_index=True)
A = D[D['ab'] == 1].merge(pay, on=['競馬場', '競走年月日', 'レース番号'], how='left')
A['ret'] = np.where((A['勝'] == 1) & (pd.to_numeric(A['単勝組番'], errors='coerce') == A['馬番']), pd.to_numeric(A['単勝払戻金（円）'], errors='coerce'), 0)
A = A[A['spd'].notna()]
if len(A):
    q = A['spd'].quantile([1 / 3, 2 / 3]).values
    A['帯'] = np.where(A['spd'] <= q[0], '速い', np.where(A['spd'] <= q[1], '中', '遅い'))
    t = A.groupby(['帯', 'per']).agg(頭=('勝', 'size'), 勝=('勝', 'sum'), AI=('p', 'sum'), 市場=('pm', 'sum'), 払戻=('ret', 'sum')).reset_index()
    t['実際÷AI'] = (t['勝'] / t['AI']).round(2); t['実際÷市場'] = (t['勝'] / t['市場']).round(2); t['単勝の払戻の割合'] = (t['払戻'] / t['頭'] / 100 * 100).round(1)
    print('速さの帯の線（1000mあたりの秒の差）', q.round(2).tolist())
    print(t.to_string(index=False))

# 笠松（数だけ）
K = P[(P['競馬場'] == '笠松') & (P['ab'] == 1)]
print('笠松：能検のあとの最初のレースの馬', len(K), ' 1着', int(K['勝'].sum()), ' AIの見込みの和', round(K['p'].sum(), 1), ' 市場', round(K['pm'].sum(), 1))
