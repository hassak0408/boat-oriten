# SP1：中央。前走で逃げた馬（前半最速の代わり）・前走で上がり最速の馬の、次走の成績（検証計画 SP1。決めごとは数える前に書いた：2ddc6ab）
import glob, json, numpy as np, pandas as pd
ST = '/home/claude/chiho-keiba'; rng = np.random.default_rng(1216)
S = pd.concat([pd.read_csv(f, dtype=str, usecols=['年月日', '場', 'R', '馬番', '馬ID', '通過', '推定上り']) for f in sorted(glob.glob(f'{ST}/jra/ses/20*/*.csv.gz'))], ignore_index=True)
H = pd.concat([pd.read_csv(f, dtype=str, usecols=['年月日', '場', 'R', '馬番', '単勝オッズ', '着順', '状態']) for f in sorted(glob.glob(f'{ST}/jra/data/20*/*_horses.csv.gz'))], ignore_index=True)
for X in (S, H):
    X['R'] = pd.to_numeric(X['R'], errors='coerce'); X['馬番'] = pd.to_numeric(X['馬番'], errors='coerce')
S = S.dropna(subset=['R', '馬番']).drop_duplicates(['年月日', '場', 'R', '馬番'], keep='last')
H = H.dropna(subset=['R', '馬番']).drop_duplicates(['年月日', '場', 'R', '馬番'], keep='last')
K = ['年月日', '場', 'R']
H['odds'] = pd.to_numeric(H['単勝オッズ'], errors='coerce'); H['fin'] = pd.to_numeric(H['着順'], errors='coerce')
H['inv'] = np.where(H['odds'] > 0, 1 / H['odds'], 0.0); H['mkt'] = H['inv'] / H.groupby(K)['inv'].transform('sum')
def first_pos(s):
    try:
        d = json.loads(s) if isinstance(s, str) and s.startswith('{') else {}
        return d[min(d, key=int)] if d else np.nan
    except Exception: return np.nan
S['初角'] = S['通過'].map(first_pos); S['上り'] = pd.to_numeric(S['推定上り'], errors='coerce')
S['逃げ'] = S['初角'] == 1
S['上り最速'] = S['上り'].notna() & (S['上り'] == S.groupby(K)['上り'].transform('min'))
M = S.merge(H[K + ['馬番', 'odds', 'fin', 'mkt', '状態']], on=K + ['馬番'], how='left')
M = M.dropna(subset=['馬ID']).sort_values(['馬ID', '年月日', 'R']).reset_index(drop=True)
nx = M.groupby('馬ID').shift(-1)
N = pd.DataFrame({'逃げ': M['逃げ'], '上り最速': M['上り最速'], '日': nx['年月日'], 'odds': nx['odds'], 'fin': nx['fin'], 'mkt': nx['mkt'], '状態': nx['状態']})
N = N[N['日'].notna() & (N['odds'] > 0) & N['fin'].notna()].copy()
N['win'] = (N['fin'] == 1).astype(float); N['top3'] = (N['fin'] <= 3).astype(float); N['pay'] = N['win'] * N['odds'] * 100
N['期'] = np.select([N['日'] < '20210101', N['日'] < '20240101'], ['2016〜20', 'A 2021〜23'], 'B 2024〜26')
N['帯'] = pd.cut(N['odds'], [0, 3, 6, 10, 20, 50, 1e9], labels=['〜3', '3〜6', '6〜10', '10〜20', '20〜50', '50〜'], right=False)
def boot(sub, f):
    du, ix = np.unique(sub['日'].to_numpy(), return_inverse=True)
    W = rng.poisson(1.0, (2000, len(du))).astype(float)
    return np.percentile(f(W, ix, len(du)), [2.5, 97.5])
def stats(sub):
    n = len(sub); w = sub['win'].sum()
    rec = sub['pay'].sum() / n
    ci = boot(sub, lambda W, ix, k: (W @ np.bincount(ix, sub['pay'], k)) / (W @ np.bincount(ix, None, k)))
    am = boot(sub, lambda W, ix, k: (W @ np.bincount(ix, sub['win'], k)) / (W @ np.bincount(ix, sub['mkt'], k)))
    return f"{n:6d}走・勝率 {w / n * 100:4.1f}%・3着内 {sub['top3'].mean() * 100:4.1f}%・単勝回収 {rec:5.1f}%（{ci[0]:5.1f}〜{ci[1]:5.1f}）・実/市場 {w / sub['mkt'].sum():.2f}（{am[0]:.2f}〜{am[1]:.2f}）"
print('次走の数', len(N))
for gname, m in (('前走で逃げた', N['逃げ'] == True), ('前走で上がり最速', N['上り最速'] == True), ('両方', (N['逃げ'] == True) & (N['上り最速'] == True)), ('全部の馬', N['逃げ'].notna())):
    print(f'== {gname}')
    for pr in ('2016〜20', 'A 2021〜23', 'B 2024〜26'):
        print(f'  {pr}：' + stats(N[m & (N['期'] == pr)]))
    print('  帯ごと（2016〜26。実/市場）：' + '・'.join(f"{b} {len(N[m & (N['帯'] == b)])}走 {N[m & (N['帯'] == b)]['win'].sum() / max(N[m & (N['帯'] == b)]['mkt'].sum(), 1e-9):.2f}" for b in ['〜3', '3〜6', '6〜10', '10〜20', '20〜50', '50〜']))
# 逃げ − 上がり最速 の回収の差（期ごと）
for pr in ('2016〜20', 'A 2021〜23', 'B 2024〜26'):
    a = N[(N['逃げ'] == True) & (N['期'] == pr)]; b = N[(N['上り最速'] == True) & (N['期'] == pr)]
    du = np.unique(np.r_[a['日'].to_numpy(), b['日'].to_numpy()]); ia = np.searchsorted(du, a['日'].to_numpy()); ib = np.searchsorted(du, b['日'].to_numpy())
    W = rng.poisson(1.0, (2000, len(du))).astype(float)
    ra = (W @ np.bincount(ia, a['pay'], len(du))) / (W @ np.bincount(ia, None, len(du))); rb = (W @ np.bincount(ib, b['pay'], len(du))) / (W @ np.bincount(ib, None, len(du)))
    d = ra - rb
    print(f'回収の差（逃げ−上がり最速）{pr}：{a["pay"].sum() / len(a) - b["pay"].sum() / len(b):+.1f}（{np.percentile(d, 2.5):+.1f}〜{np.percentile(d, 97.5):+.1f}）ポイント')
