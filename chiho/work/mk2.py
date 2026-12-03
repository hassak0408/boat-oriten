# MK2：締切前のオッズの動き（検証計画 MK2。決めごとは数える前に書いた：1234fec）
# 早い回＝そのレースでいちばん早い回、あとの回＝発走の1分以上前のいちばんあとの回。両方に単勝オッズがある馬、2つの回の間が5分以上のレースだけ。
# x = log(早い回のオッズ ÷ あとの回のオッズ)（正＝売れた）。p = あとの回の 1/オッズ をレースの中で1に。
# 1着の条件付きロジット log q = log p + γ·x。日を日付の順に交互に2組（A・B）に分け、一方で γ を決めて、もう一方で γ=0 と1着の対数尤度をくらべる（両方の向き）。
# 今は数字だけ（判断は60日がたまってから）。使い方：python3 mk2.py（5場）／python3 mk2.py other（外の場、表だけ）
import os, sys, glob, numpy as np, pandas as pd
from datetime import datetime, timedelta, timezone
from scipy.optimize import minimize_scalar
rng = np.random.default_rng(1203)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']
OTHER = len(sys.argv) > 1 and sys.argv[1] == 'other'
TODAY = (datetime.now(timezone.utc) + timedelta(hours=9)).strftime('%Y%m%d')
DAYS = sorted(d for d in os.listdir(f'{ST}/data/daily') if d < TODAY)      # 今日の分は結果がそろっていないので入れない

def num(s): return pd.to_numeric(pd.Series(s).astype(str).str.replace(',', '', regex=False), errors='coerce').values
def keyfix(df):
    df = df.copy(); df['競走年月日'] = num(df['競走年月日']); df['レース番号'] = num(df['レース番号'])
    df = df.dropna(subset=['競走年月日', 'レース番号']); df['競走年月日'] = df['競走年月日'].astype(int).astype(str); df['レース番号'] = df['レース番号'].astype(int).astype(str)
    return df

# ---- 1. 締切前のオッズ（単勝）----
ss = []
for d in DAYS:
    f = f"{ST}/data/daily/{d}/{'odds_snap_other.csv.gz' if OTHER else 'odds_snap.csv.gz'}"
    if not os.path.exists(f): continue
    s = pd.read_csv(f, dtype=str); s = s[s['賭式'] == '単勝']
    s = keyfix(s); s['o'] = num(s['オッズ']); s['m'] = num(s['発走まで分']); s['t'] = pd.to_datetime(s['取得']); s['番'] = num(s['番号1'])
    ss.append(s[(s['o'] > 0) & pd.notna(s['番'])][K + ['番', 'o', 'm', 't']])
S = pd.concat(ss, ignore_index=True); S['番'] = S['番'].astype(int)
S['rk'] = S['競馬場'] + '|' + S['競走年月日'] + '|' + S['レース番号']
S = S.drop_duplicates(['rk', '番', 't'])
t0 = S.groupby('rk')['t'].min(); t1 = S[S['m'] >= 1].groupby('rk')['t'].max()
gap = ((t1 - t0.reindex(t1.index)).dt.total_seconds() / 60).rename('gap')
n_all = S['rk'].nunique()
E = S[S['t'].values == S['rk'].map(t0).values][['rk'] + K + ['番', 'o', 'm']].rename(columns={'o': 'o0', 'm': 'm0'})
L = S[S['t'].values == S['rk'].map(t1).values][['rk', '番', 'o', 'm']].rename(columns={'o': 'o1', 'm': 'm1'})
T = E.merge(L, on=['rk', '番']); T['gap'] = T['rk'].map(gap); T = T[T['gap'] >= 5]
n_gap = T['rk'].nunique()

# ---- 2. 着順（5場は data/daily の出馬表。外の場は月の表を先に、無いレースは data/daily の外の場の出馬表）----
UC = K + ['馬番', '着順', '着差']
rs = []
for d in DAYS:
    f = f"{ST}/data/daily/{d}/{'race_horselist_other.csv.gz' if OTHER else 'race_horselist.csv.gz'}"
    if os.path.exists(f): rs.append(keyfix(pd.read_csv(f, dtype=str, usecols=lambda c: c in UC)).assign(src=1))
if OTHER:
    for ym in sorted(set(d[:6] for d in DAYS)):
        for f in glob.glob(f'{ST}/data_all/race/{ym}/*horselist*.csv.gz'): rs.append(keyfix(pd.read_csv(f, dtype=str, usecols=lambda c: c in UC)).assign(src=0))
R = pd.concat(rs, ignore_index=True); R['着'] = num(R['着順']); R['番'] = num(R['馬番'])
R = R.dropna(subset=['番']); R['番'] = R['番'].astype(int); R['rk'] = R['競馬場'] + '|' + R['競走年月日'] + '|' + R['レース番号']
R = R[R['rk'].isin(set(T['rk']))]
has = R[pd.notna(R['着'])].groupby(['rk', 'src']).size().reset_index()
best = has.sort_values('src').drop_duplicates('rk').set_index('rk')['src']      # 着順のある元のうち、月の表（0）を先に
R = R[R['src'].values == R['rk'].map(best).values].drop_duplicates(['rk', '番'])
T = T.merge(R[['rk', '番', '着', '着差']], on=['rk', '番'], how='left')
T = T[pd.notna(T['着'])]      # 取消・除外（着順なし）は外す
T['勝'] = (T['着'] == 1).astype(int); w = T.groupby('rk')['勝'].transform('sum'); n_res = T['rk'].nunique()
T = T[w == 1].copy()      # 1着がちょうど1頭いるレースだけ（同着・1着の馬がオッズに無いレースは外す）
T['ip'] = 1 / T['o1']; T['p'] = T['ip'] / T.groupby('rk')['ip'].transform('sum'); T['x'] = np.log(T['o0'] / T['o1'])

# ---- 3. 単勝の確定の払戻（data/daily の race_payback、data/race と data_all/race の月の払戻の表）----
ps = []
for d in DAYS:
    f = f'{ST}/data/daily/{d}/race_payback.csv.gz'
    if os.path.exists(f): ps.append(pd.read_csv(f, dtype=str))
for ym in sorted(set(d[:6] for d in DAYS)):
    for base in ('data/race', 'data_all/race'):
        for f in glob.glob(f'{ST}/{base}/{ym}/*payback*.csv.gz'): ps.append(pd.read_csv(f, dtype=str))
P = keyfix(pd.concat(ps, ignore_index=True)[K + ['単勝組番', '単勝払戻金（円）']])
P['番'] = num(P['単勝組番']); P['y'] = num(P['単勝払戻金（円）']); P = P.dropna(subset=['番', 'y']); P['番'] = P['番'].astype(int)
P['rk'] = P['競馬場'] + '|' + P['競走年月日'] + '|' + P['レース番号']
conflict = P.groupby(['rk', '番'])['y'].nunique().gt(1).sum()
P = P.drop_duplicates(['rk', '番'])
T = T.merge(P[['rk', '番', 'y']], on=['rk', '番'], how='left'); T['払あり'] = T['rk'].isin(set(P['rk'])); T['単払'] = T['y'].fillna(0.0)

# ---- 4. 日を交互に2組 ----
ds = sorted(T['競走年月日'].unique()); grp = {d: 'AB'[i % 2] for i, d in enumerate(ds)}; T['組'] = T['競走年月日'].map(grp)
def ll(g, M):
    s = np.log(M['p'].values) + g * M['x'].values; r = M['rk'].values
    mx = pd.Series(s).groupby(r).transform('max').values; den = pd.Series(np.exp(s - mx)).groupby(r).transform('sum').values
    return (s - mx - np.log(den))[M['勝'].values == 1].sum()
def fit(M):
    g = minimize_scalar(lambda v: -ll(v, M), bounds=(-5, 5), method='bounded', options={'xatol': 1e-6}).x
    h = 1e-3; d2 = (ll(g + h, M) - 2 * ll(g, M) + ll(g - h, M)) / h ** 2
    return g, (1 / np.sqrt(-d2) if d2 < 0 else np.nan)
def ci(M, col):
    d = M['競走年月日'].values; du = np.unique(d); ix = np.searchsorted(du, d); W = rng.poisson(1.0, (2000, len(du)))
    with np.errstate(invalid='ignore', divide='ignore'): r = (W @ np.bincount(ix, M[col].values, len(du))) / (W @ np.bincount(ix, None, len(du)))
    return np.nanpercentile(r, [2.5, 97.5])

nm = '外の場' if OTHER else '5場'
print(f"MK2 {nm}：日 {len(ds)}（{ds[0]}〜{ds[-1]}）／締切前のオッズがあるレース {n_all} → 2つの回の間が5分以上 {n_gap} → 着順あり {n_res} → 1着が1頭 {T['rk'].nunique()} レース・{len(T)} 頭")
print(f"  早い回は発走の {T['m0'].median():.1f} 分前（中央）、あとの回は {T['m1'].median():.1f} 分前（中央）、間 {T['gap'].median():.1f} 分（中央）／払戻の食い違い {conflict}")
print('  場ごとのレース', T.groupby('競馬場')['rk'].nunique().to_dict())
if not OTHER:
    A = T[T['組'] == 'A']; B = T[T['組'] == 'B']
    gA, sA = fit(A); gB, sB = fit(B); gT, sT = fit(T)
    print(f"  γ（A で決めた）{gA:+.3f}（z {gA / sA:+.2f}）→ B の対数尤度 γ=0 より {ll(gA, B) - ll(0, B):+.2f}（B {B['rk'].nunique()} レース）")
    print(f"  γ（B で決めた）{gB:+.3f}（z {gB / sB:+.2f}）→ A の対数尤度 γ=0 より {ll(gB, A) - ll(0, A):+.2f}（A {A['rk'].nunique()} レース）")
    print(f"  γ（全部）{gT:+.3f}（z {gT / sT:+.2f}）")
lo, hi = np.log(1 / 1.2), np.log(1.25)
T['帯'] = np.where(T['x'] >= hi, '売れた（2割以上下がった）', np.where(T['x'] <= lo, '売れなかった（2割以上上がった）', 'ふつう'))
rows = []
for b in ['売れた（2割以上下がった）', 'ふつう', '売れなかった（2割以上上がった）']:
    M = T[T['帯'] == b]; Mp = M[M['払あり']]
    l1, u1 = ci(M, '勝'); lr, ur = ci(Mp, '単払') if len(Mp) else (np.nan, np.nan)
    sub = {g: (T[(T['帯'] == b) & (T['組'] == g)]['勝'].mean() - T[(T['帯'] == b) & (T['組'] == g)]['p'].mean()) * 100 for g in 'AB'}
    rows.append({'帯': b, '頭': len(M), '見込み%': M['p'].mean() * 100, '1着%': M['勝'].mean() * 100, '1着%の幅': f'{l1 * 100:.1f}〜{u1 * 100:.1f}',
                 '1着の数': int(M['勝'].sum()), '見込みの和': M['p'].sum(), '実際−見込み A': sub['A'], 'B': sub['B'],
                 '単勝回収%': Mp['単払'].mean() if len(Mp) else np.nan, '回収の幅': f'{lr:.0f}〜{ur:.0f}', '払ありの頭': len(Mp)})
pd.set_option('display.width', 250); print(pd.DataFrame(rows).round(2).to_string(index=False))
T['人'] = T.groupby('rk')['p'].rank(ascending=False, method='first').clip(upper=6).astype(int)      # あとの回の人気（6は6番人気以下）
print('  x の分かれ（1割・中央・9割）', T['x'].quantile([0.1, 0.5, 0.9]).round(3).to_dict())
print('  帯ごとの、あとの回の人気の分かれ（6＝6番人気以下）')
print(pd.crosstab(T['帯'], T['人']).to_string())
