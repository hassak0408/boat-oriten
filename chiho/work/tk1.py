# TK1：AIが低く見た馬が3着内に来るのはなぜか（説明のための数え。検証計画 TK1。判断はしない）
# 地方 5場（nk_m6_pred・nk_hdump・nk_z2r_pred）、中央（m8_pred・hdump・z2r_pred）。2021〜23（A）／2024〜26（B）。8頭以上のレース。
import numpy as np, pandas as pd
rng = np.random.default_rng(1207)
ST = '/home/claude/chiho-keiba'

def num(D, cols):
    for c in cols: D[c] = pd.to_numeric(D[c], errors='coerce')
    return D

def load(K, files, ren):
    out = []
    for y in range(2021, 2027):
        Ds = []
        for path, cols in files:
            D = pd.read_csv(path.format(y=y), usecols=K + cols, dtype={K[0]: str, K[1]: str})
            Ds.append(num(D, K[2:]).drop_duplicates(K))
        X = Ds[0]
        for D in Ds[1:]: X = X.merge(D, on=K, how='left')
        out.append(X)
    return pd.concat(out, ignore_index=True).rename(columns=ren)

def nar():
    K = ['競馬場', '競走年月日', 'レース番号', '馬番']
    X = load(K, [(f'{ST}/data/exp/nk_m6_pred_{{y}}.csv.gz', ['年', '3着内', '人気', 'pl_1_EV', 'pl_3_EV']),
                 (f'{ST}/data/exp/nk_hdump_{{y}}.csv.gz', ['初角', '逃げ型', '他の逃げ型']),
                 (f'{ST}/data/exp/nk_z2r_pred_{{y}}.csv.gz', ['f'])],
             {'競馬場': '場', '競走年月日': '日', 'レース番号': 'R', 'pl_1_EV': 'p1', 'pl_3_EV': 'p3'})
    X['単騎の逃げ型'] = X['逃げ型'].astype(str).isin(['1', '1.0', 'True']) & (pd.to_numeric(X['他の逃げ型'], errors='coerce') == 0)
    return X

def jra():
    K = ['年月日', '場', 'R', '馬番']
    X = load(K, [(f'{ST}/jra/exp/m8_pred_{{y}}.csv.gz', ['年', '3着内', 'p1_EV', 'p3_EV']),
                 (f'{ST}/jra/exp/hdump_{{y}}.csv.gz', ['人気', '初角']),
                 (f'{ST}/jra/exp/z2r_pred_{{y}}.csv.gz', ['f'])],
             {'年月日': '日', 'p1_EV': 'p1', 'p3_EV': 'p3'})
    X['単騎の逃げ型'] = np.nan
    return X

def ratio_ci(D):
    du, ix = np.unique(D['日'].astype(str).to_numpy(), return_inverse=True)
    a = np.bincount(ix, D['3着内'].to_numpy(float), len(du)); b = np.bincount(ix, D['p3'].to_numpy(float), len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float)
    r = (W @ a) / (W @ b)
    return a.sum() / b.sum(), np.percentile(r, 2.5), np.percentile(r, 97.5)

def run(X, name, up, lo):
    X = X.dropna(subset=['p1', 'p3', '3着内']).copy()
    X['3着内'] = (pd.to_numeric(X['3着内'], errors='coerce') > 0).astype(int)
    X['race'] = X['場'].astype(str) + '_' + X['日'].astype(str) + '_' + X['R'].astype(int).astype(str)
    X['nn'] = X.groupby('race')['p1'].transform('size'); X = X[X['nn'] >= 8].copy()
    X['p3'] = X['p3'] * 3 / X.groupby('race')['p3'].transform('sum')
    X['AI順'] = X.groupby('race')['p1'].rank(ascending=False, method='first')
    X['期'] = np.where(pd.to_numeric(X['年']) <= 2023, 'A', 'B')
    print(f'\n■ {name}（8頭以上のレース）')
    for g in 'AB':
        Q = X[X['期'] == g]; nr = Q['race'].nunique(); s = f' {g} {nr:,}レース：'
        for lab, m in [('4番手以下', Q['AI順'] >= 4), ('7番手以下', Q['AI順'] >= 7)]:
            act = Q.loc[m, '3着内'].sum() / nr; exp = Q.loc[m, 'p3'].sum() / nr
            atl = (Q[m].groupby('race')['3着内'].sum() > 0).mean()
            s += f' AIの{lab}が3着内に 1レースあたり {act:.2f}頭（見込み {exp:.2f}頭）・1頭以上来たレース {atl * 100:.0f}%／'
        print(s.rstrip('／'))
    L = X[X['AI順'] >= 7].copy()
    pop = pd.to_numeric(L['人気'], errors='coerce'); c1 = pd.to_numeric(L['初角'], errors='coerce')
    L['人気'] = np.select([pop <= 3, pop <= 6, pop >= 7], ['1〜3番人気', '4〜6番人気', '7番人気以下'], '不明')
    L['型'] = np.select([L['f'] >= up, L['f'] <= lo, L['f'].notna()], ['来やすい型', '来にくい型', '型なし'], '不明')
    L['最初の角'] = np.select([c1 <= 2, c1 <= 5, c1 >= 6], ['2番手以内', '3〜5番手', '6番手以下'], '不明')
    print(' AIの7番手以下の馬：3着内の実際とAIの見込み（実際÷見込み、カッコは日を単位の95%幅）')
    groups = [('全部', None, None), ('人気', '人気', ['1〜3番人気', '4〜6番人気', '7番人気以下']), ('型', '型', ['来やすい型', '型なし', '来にくい型']),
              ('最初の角', '最初の角', ['2番手以内', '3〜5番手', '6番手以下'])]
    if L['単騎の逃げ型'].notna().any(): groups.append(('単騎の逃げ型', '単騎の逃げ型', [True, False]))
    for lab, col, vals in groups:
        for v in (vals or [None]):
            s = f'  {lab}{"" if v is None else "＝" + str(v)}：'
            for g in 'AB':
                Q = L[L['期'] == g] if col is None else L[(L['期'] == g) & (L[col] == v)]
                if len(Q) < 50: s += f' {g} {len(Q)}頭／'; continue
                r, l, u = ratio_ci(Q)
                s += f' {g} {len(Q):,}頭・3着内 {Q["3着内"].mean() * 100:.1f}%（見込み {Q["p3"].mean() * 100:.1f}%）・{r:.2f}（{l:.2f}〜{u:.2f}）／'
            print(s.rstrip('／'))
    print(' AIの7番手以下で3着内に来た馬の中身（カッコは7番手以下の全部の馬。分からない馬は除く）')
    for g in 'AB':
        Q = L[L['期'] == g]; W = Q[Q['3着内'] == 1]
        def sh(D, col, v): K = D[D[col] != '不明']; return (K[col] == v).mean() * 100
        print(f'  {g}：{len(W):,}頭のうち 最初の角で2番手以内 {sh(W, "最初の角", "2番手以内"):.0f}%（{sh(Q, "最初の角", "2番手以内"):.0f}%）・'
              f'3番人気以内 {sh(W, "人気", "1〜3番人気"):.0f}%（{sh(Q, "人気", "1〜3番人気"):.0f}%）・来やすい型 {sh(W, "型", "来やすい型"):.0f}%（{sh(Q, "型", "来やすい型"):.0f}%）')

run(nar(), '地方 5場', 0.2964, -0.8271)
run(jra(), '中央', 0.165, -0.2528)
