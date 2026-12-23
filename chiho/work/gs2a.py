# GS2a：締切前の単勝オッズの動き（検証計画 GS2a。決めごとは数える前に書いた）
import glob, os, numpy as np, pandas as pd
ST = '/home/claude/chiho-keiba'; rng = np.random.default_rng(1223); rows = []
for d in sorted(os.listdir(f'{ST}/data/daily')):
    if d < '20261025': continue
    for kind, osnap, hl, pb in (('5場', 'odds_snap.csv.gz', 'race_horselist.csv.gz', 'race_payback.csv.gz'), ('外の場', 'odds_snap_other.csv.gz', 'race_horselist_other.csv.gz', None)):
        p = f'{ST}/data/daily/{d}/{osnap}'; h = f'{ST}/data/daily/{d}/{hl}'
        if not (os.path.exists(p) and os.path.exists(h)): continue
        O = pd.read_csv(p, dtype=str); O = O[O['賭式'] == '単勝'].copy()
        O['分'] = pd.to_numeric(O['発走まで分'], errors='coerce'); O['o'] = pd.to_numeric(O['オッズ'], errors='coerce'); O['n'] = pd.to_numeric(O['番号1'], errors='coerce')
        O = O.dropna(subset=['分', 'o', 'n']); O = O[O['o'] > 0]
        H = pd.read_csv(h, dtype=str); H['n'] = pd.to_numeric(H['馬番'], errors='coerce'); H['着'] = pd.to_numeric(H['着順'], errors='coerce')
        PB = {}
        if pb and os.path.exists(f'{ST}/data/daily/{d}/{pb}'):
            P = pd.read_csv(f'{ST}/data/daily/{d}/{pb}', dtype=str)
            for a, b, w, y in zip(P['競馬場'], P['レース番号'], P['単勝組番'], P['単勝払戻金（円）']):
                try: PB[(a, b, int(float(w)))] = float(str(y).replace(',', ''))
                except (TypeError, ValueError): pass
        for (pl, R), g in O.groupby(['競馬場', 'レース番号']):
            e = g[(g['分'] >= 10) & (g['分'] <= 20)]; l = g[g['分'] >= 1]
            if not len(e) or not len(l): continue
            e = e[e['分'] == e['分'].max()].drop_duplicates('n').set_index('n')['o']; l = l[l['分'] == l['分'].min()].drop_duplicates('n')
            l = l.assign(rk=l['o'].rank(method='min')).set_index('n')
            fin = H[(H['競馬場'] == pl) & (H['レース番号'] == R)].set_index('n')['着']
            if not fin.notna().any(): continue
            for n, x in l.iterrows():
                if n not in e.index or n not in fin.index or fin[n] != fin[n]: continue
                win = fin[n] == 1; pay = PB.get((pl, R, int(n)), x['o'] * 100) if win else 0.0
                rows.append((d, kind, pl, R, int(n), e[n], x['o'], int(x['rk']), x['o'] / e[n], win, pay))
X = pd.DataFrame(rows, columns=['日', '場', '競馬場', 'R', '馬番', '早い', '遅い', '人気', 'r', '勝', '払戻'])
X['動き'] = pd.cut(X['r'], [0, 0.75, 0.9, 1.1, 99], labels=['大きく売れた', '売れた', '変わらない', '売れなくなった'])
X['人気帯'] = pd.cut(X['人気'], [0, 3, 6, 99], labels=['1〜3', '4〜6', '7以下'])
days = sorted(X['日'].unique()); mid = days[len(days) // 2]; X['半'] = np.where(X['日'] < mid, '前半', '後半')
def ci(g):
    du, ix = np.unique(g['日'].to_numpy(), return_inverse=True); W = rng.poisson(1.0, (2000, len(du))).astype(float)
    bs = (W @ np.bincount(ix, g['払戻'].to_numpy(float), len(du))) / (W @ np.bincount(ix, None, len(du))); return np.percentile(bs, 2.5)
print(f'{X["日"].nunique()}日・{X.groupby(["日", "競馬場", "R"]).ngroups}レース・{len(X):,}頭（前半は {mid} より前）。全部の馬の単勝 {X["払戻"].mean():.1f}%')
for (mv, pp), g in X.groupby(['動き', '人気帯'], observed=True):
    a, b = g[g['半'] == '前半'], g[g['半'] == '後半']
    imp = (1 / g['遅い']).sum(); 
    print(f'{mv}×{pp}番人気：{len(g):,}頭・1着 {g["勝"].mean() * 100:.1f}%・実際÷直前のオッズの見込み {g["勝"].sum() / (0.8 * imp):.2f}・払戻の割合 前半 {a["払戻"].mean():.1f}%（下 {ci(a):.0f}）／後半 {b["払戻"].mean():.1f}%（下 {ci(b):.0f}）')
X.to_csv('/home/claude/work/gs2a_rows.csv.gz', index=False)
