# CB1：ページの3着内の見込みが合っているか（検証計画 CB1。決めごとは数える前に書いた：11da776）
# 地方は 11/17〜 の data/picks/D.json（5場）、中央は 11/21〜 の data/picks/D_jra.json（その日の最後の一覧）。帯ごとに見込みと実際、日を交互に A・B。
import glob, json, os, numpy as np, pandas as pd
rng = np.random.default_rng(1207)
ST = '/home/claude/chiho-keiba'
BANDS = [(0, 10), (10, 20), (20, 35), (35, 50), (50, 70), (70, 101)]

def nar():
    rows = []
    for f in sorted(glob.glob(f'{ST}/data/picks/2026*.json')):
        d = os.path.basename(f)[:8]
        if not d.isdigit() or d < '20261117': continue
        hf = f'{ST}/data/daily/{d}/race_horselist.csv.gz'
        if not os.path.exists(hf): continue
        H = pd.read_csv(hf, dtype=str); H['着'] = pd.to_numeric(H['着順'], errors='coerce')
        res = {(b, int(r), int(n)): c for b, r, n, c in zip(H['競馬場'], H['レース番号'], pd.to_numeric(H['馬番'], errors='coerce').fillna(0), H['着'])}
        j = json.load(open(f, encoding='utf-8'))
        for r in j['レース']:
            for h in r['馬']:
                c = res.get((r['場'], int(r['R']), int(h['馬番'])))
                if c is None or pd.isna(c): continue
                rows.append((d, float(h['三着内']), int(c <= 3)))
    return pd.DataFrame(rows, columns=['日', 'p', 'y'])

def jra():
    H = pd.concat([pd.read_csv(f, dtype=str, usecols=['年月日', '場', 'R', '馬番', '着順']) for f in glob.glob(f'{ST}/jra/data/2026/*_horses.csv.gz')], ignore_index=True)
    H['着'] = pd.to_numeric(H['着順'], errors='coerce')
    res = {(d, b, int(r), int(n)): c for d, b, r, n, c in zip(H['年月日'], H['場'], pd.to_numeric(H['R'], errors='coerce').fillna(0), pd.to_numeric(H['馬番'], errors='coerce').fillna(0), H['着'])}
    rows = []
    for f in sorted(glob.glob(f'{ST}/data/picks/2026*_jra.json')):
        d = os.path.basename(f)[:8]
        if d < '20261121': continue
        j = json.load(open(f, encoding='utf-8'))
        for r in j['レース']:
            for h in r['馬']:
                c = res.get((d, r['場'], int(r['R']), int(h['馬番'])))
                if c is None or pd.isna(c): continue
                rows.append((d, float(h['三着内']), int(c <= 3)))
    return pd.DataFrame(rows, columns=['日', 'p', 'y'])

def show(T, name):
    ds = sorted(T['日'].unique()); grp = {d: 'AB'[i % 2] for i, d in enumerate(ds)}; T['組'] = T['日'].map(grp)
    print(f"\n■ {name}：{len(ds)}日（{ds[0]}〜{ds[-1]}）・{len(T)}頭。全体：見込みの和 {T['p'].sum() / 100:.1f}・実際 {T['y'].sum()}（実際÷見込み {T['y'].sum() / (T['p'].sum() / 100):.2f}）")
    bad = []
    for lo, hi in BANDS:
        B = T[(T['p'] >= lo) & (T['p'] < hi)]; s = f" {lo}〜{hi if hi < 101 else ''}%："
        side = {}
        for g in 'AB':
            Q = B[B['組'] == g]
            if len(Q) == 0: s += f" {g} 0頭／"; continue
            du, ix = np.unique(Q['日'].to_numpy(), return_inverse=True); W = rng.poisson(1.0, (2000, len(du)))
            a = np.bincount(ix, Q['y'].to_numpy(float), len(du)); b = np.bincount(ix, Q['p'].to_numpy(float) / 100, len(du))
            with np.errstate(invalid='ignore', divide='ignore'): r = (W @ a) / (W @ b)
            l, u = np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)
            side[g] = ('上' if l > 1 else '下' if u < 1 else '') if len(Q) >= 100 else 'x'
            s += f" {g} {len(Q)}頭・見込み {Q['p'].mean():.0f}%・実際 {Q['y'].mean() * 100:.0f}%・実際÷見込み {a.sum() / b.sum():.2f}（{l:.2f}〜{u:.2f}）／"
        print(s.rstrip('／'))
        if side.get('A') in ('上', '下') and side.get('A') == side.get('B'): bad.append(f'{lo}〜{hi}%（{side["A"]}に外れる）')
    print(' 判断：', '合っていない帯 ' + '、'.join(bad) if bad else 'どの帯も外れない（見込みどおり）')

show(nar(), '地方（5場、11/17〜）')
show(jra(), '中央（11/21〜）')
