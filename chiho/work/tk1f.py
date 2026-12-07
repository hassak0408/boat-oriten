# TK1 の追加：ページの見込み（三着内・一着の順）でも、AIの低い馬が見込みより来ているか（地方 5場 11/17〜・中央 11/21〜。判断はしない）
import glob, json, os, numpy as np, pandas as pd
rng = np.random.default_rng(12071)
ST = '/home/claude/chiho-keiba'

def rows_nar():
    out = []
    for f in sorted(glob.glob(f'{ST}/data/picks/2026????.json')):
        d = os.path.basename(f)[:8]; hl = f'{ST}/data/daily/{d}/race_horselist.csv.gz'
        if d < '20261117' or not os.path.exists(hl): continue
        H = pd.read_csv(hl, dtype=str)
        res = {(b, int(r), int(n)): (pd.to_numeric(c, errors='coerce'), pd.to_numeric(p, errors='coerce'))
               for b, r, n, c, p in zip(H['競馬場'], H['レース番号'], pd.to_numeric(H['馬番'], errors='coerce').fillna(0), H['着順'], H['人気'])}
        for r in json.load(open(f, encoding='utf-8'))['レース']:
            hs = sorted(r['馬'], key=lambda h: (-float(h['一着']), -float(h['p1'])))
            got = [res.get((r['場'], int(r['R']), int(h['馬番']))) for h in hs]
            if len(hs) < 8 or any(g is None or pd.isna(g[0]) for g in got): continue
            for k, (h, g) in enumerate(zip(hs, got), 1): out.append((d, f"{d}{r['場']}{r['R']}", k, float(h['三着内']) / 100, int(g[0] <= 3), g[1]))
    return pd.DataFrame(out, columns=['日', 'race', '順', 'p3', 'y', '人気'])

def rows_jra():
    H = pd.concat([pd.read_csv(f, dtype=str, usecols=['年月日', '場', 'R', '馬番', '着順', '人気']) for f in glob.glob(f'{ST}/jra/data/2026/*_horses.csv.gz')], ignore_index=True)
    res = {(d, b, int(r), int(n)): (pd.to_numeric(c, errors='coerce'), pd.to_numeric(p, errors='coerce'))
           for d, b, r, n, c, p in zip(H['年月日'], H['場'], pd.to_numeric(H['R'], errors='coerce').fillna(0), pd.to_numeric(H['馬番'], errors='coerce').fillna(0), H['着順'], H['人気'])}
    out = []
    for f in sorted(glob.glob(f'{ST}/data/picks/2026*_jra.json')):
        d = os.path.basename(f)[:8]
        if d < '20261121': continue
        for r in json.load(open(f, encoding='utf-8'))['レース']:
            hs = sorted(r['馬'], key=lambda h: (-float(h['一着']), -float(h['p1'])))
            got = [res.get((d, r['場'], int(r['R']), int(h['馬番']))) for h in hs]
            if len(hs) < 8 or any(g is None or pd.isna(g[0]) for g in got): continue
            for k, (h, g) in enumerate(zip(hs, got), 1): out.append((d, f"{d}{r['場']}{r['R']}", k, float(h['三着内']) / 100, int(g[0] <= 3), g[1]))
    return pd.DataFrame(out, columns=['日', 'race', '順', 'p3', 'y', '人気'])

def ratio(D):
    du, ix = np.unique(D['日'].to_numpy(), return_inverse=True)
    a = np.bincount(ix, D['y'].to_numpy(float), len(du)); b = np.bincount(ix, D['p3'].to_numpy(float), len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ b)
    return f'{len(D):,}頭・3着内 {D["y"].mean() * 100:.1f}%（見込み {D["p3"].mean() * 100:.1f}%）・実際÷見込み {a.sum() / b.sum():.2f}（{np.nanpercentile(r, 2.5):.2f}〜{np.nanpercentile(r, 97.5):.2f}）'

for name, T in [('地方 5場（11/17〜）', rows_nar()), ('中央（11/21〜）', rows_jra())]:
    nr = T['race'].nunique(); print(f'\n■ {name}：{T["日"].nunique()}日・8頭以上の {nr}レース')
    for lab, m in [('4番手以下', T['順'] >= 4), ('7番手以下', T['順'] >= 7)]:
        print(f' AIの{lab}が3着内に 1レースあたり {T.loc[m, "y"].sum() / nr:.2f}頭（見込み {T.loc[m, "p3"].sum() / nr:.2f}頭）・1頭以上来たレース {(T[m].groupby("race")["y"].sum() > 0).mean() * 100:.0f}%')
    L = T[T['順'] >= 7]
    print(' 7番手以下 全部：', ratio(L))
    print(' 7番手以下 1〜6番人気：', ratio(L[L['人気'] <= 6]))
    print(' 7番手以下 7番人気以下：', ratio(L[L['人気'] >= 7]))
