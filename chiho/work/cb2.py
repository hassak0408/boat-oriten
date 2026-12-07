# CB2：1着の見込みと、中央のワイドの組の見込みが合っているか（検証計画 CB2。決めごとは数える前に書いた）
# (1) ページの「一着」（地方 11/17〜・中央 11/21〜）、(2) 中央の全部の組のワイドの見込み（jk_wide.pairprob＋jra_wide_calib.json）。日を交互に A・B、幅は日を単位の95%（2,000回）。
import glob, json, os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/boat-oriten/chiho/jra')
import jk_wide
rng = np.random.default_rng(1207)
ST = '/home/claude/chiho-keiba'
CAL = json.load(open('/home/claude/boat-oriten/chiho/jra/jra_wide_calib.json', encoding='utf-8'))

def nar_rows():
    rows = []
    for f in sorted(glob.glob(f'{ST}/data/picks/2026*.json')):
        d = os.path.basename(f)[:8]
        if not d.isdigit() or d < '20261117' or not os.path.exists(f'{ST}/data/daily/{d}/race_horselist.csv.gz'): continue
        H = pd.read_csv(f'{ST}/data/daily/{d}/race_horselist.csv.gz', dtype=str); H['着'] = pd.to_numeric(H['着順'], errors='coerce')
        res = {(b, int(r), int(n)): c for b, r, n, c in zip(H['競馬場'], H['レース番号'], pd.to_numeric(H['馬番'], errors='coerce').fillna(0), H['着'])}
        for r in json.load(open(f, encoding='utf-8'))['レース']:
            for h in r['馬']:
                c = res.get((r['場'], int(r['R']), int(h['馬番'])))
                if c is not None and not pd.isna(c): rows.append((d, float(h['一着']), int(c == 1)))
    return pd.DataFrame(rows, columns=['日', 'p', 'y'])

def jra_load():
    H = pd.concat([pd.read_csv(f, dtype=str, usecols=['年月日', '場', 'R', '馬番', '着順']) for f in glob.glob(f'{ST}/jra/data/2026/*_horses.csv.gz')], ignore_index=True)
    H['着'] = pd.to_numeric(H['着順'], errors='coerce')
    res = {(d, b, int(r), int(n)): c for d, b, r, n, c in zip(H['年月日'], H['場'], pd.to_numeric(H['R'], errors='coerce').fillna(0), pd.to_numeric(H['馬番'], errors='coerce').fillna(0), H['着'])}
    win, pair = [], []
    for f in sorted(glob.glob(f'{ST}/data/picks/2026*_jra.json')):
        d = os.path.basename(f)[:8]
        if d < '20261121': continue
        for r in json.load(open(f, encoding='utf-8'))['レース']:
            hs = [h for h in r['馬'] if (c := res.get((d, r['場'], int(r['R']), int(h['馬番'])))) is not None and not pd.isna(c)]
            if len(hs) < len(r['馬']) or len(hs) < 4: continue      # 結果の無い馬がいるレースは組の数えから外す
            fin = np.array([res[(d, r['場'], int(r['R']), int(h['馬番']))] for h in hs])
            for h, c in zip(hs, fin): win.append((d, float(h['一着']), int(c == 1)))
            p = np.array([h['p1'] for h in hs], float); p = p / p.sum()
            M = jk_wide.pairprob(p, CAL['λ2'], CAL['λ3']); iu = np.triu_indices(len(hs), 1)
            v = np.interp(M[iu], CAL['見込み'], CAL['直した見込み']); y = ((fin[iu[0]] <= 3) & (fin[iu[1]] <= 3)).astype(int)
            pair += [(d, vv * 100, yy) for vv, yy in zip(v, y)]
    return pd.DataFrame(win, columns=['日', 'p', 'y']), pd.DataFrame(pair, columns=['日', 'p', 'y'])

def show(T, name, bands, nmin):
    ds = sorted(T['日'].unique()); grp = {d: 'AB'[i % 2] for i, d in enumerate(ds)}; T = T.assign(組=T['日'].map(grp))
    print(f"\n■ {name}：{len(ds)}日・{len(T)}。全体：見込みの和 {T['p'].sum() / 100:.1f}・実際 {T['y'].sum()}（実際÷見込み {T['y'].sum() / (T['p'].sum() / 100):.2f}）")
    bad = []
    for lo, hi in bands:
        B = T[(T['p'] >= lo) & (T['p'] < hi)]; s = f" {lo}〜{hi if hi < 101 else ''}%："; side = {}
        for g in 'AB':
            Q = B[B['組'] == g]
            if len(Q) == 0: s += f" {g} 0／"; continue
            du, ix = np.unique(Q['日'].to_numpy(), return_inverse=True); W = rng.poisson(1.0, (2000, len(du)))
            a = np.bincount(ix, Q['y'].to_numpy(float), len(du)); b = np.bincount(ix, Q['p'].to_numpy(float) / 100, len(du))
            with np.errstate(invalid='ignore', divide='ignore'): r = (W @ a) / (W @ b)
            l, u = np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)
            side[g] = ('上' if l > 1 else '下' if u < 1 else '') if len(Q) >= nmin else 'x'
            s += f" {g} {len(Q)}・見込み {Q['p'].mean():.1f}%・実際 {Q['y'].mean() * 100:.1f}%・実際÷見込み {a.sum() / b.sum():.2f}（{l:.2f}〜{u:.2f}）／"
        print(s.rstrip('／'))
        if side.get('A') in ('上', '下') and side.get('A') == side.get('B'): bad.append(f'{lo}〜{hi}%（{side["A"]}に外れる）')
    print(' 判断：', '合っていない帯 ' + '、'.join(bad) if bad else 'どの帯も外れない（見込みどおり）')

WB = [(0, 5), (5, 10), (10, 20), (20, 35), (35, 50), (50, 101)]
show(nar_rows(), '地方の1着（5場、11/17〜）', WB, 100)
jw, jp = jra_load()
show(jw, '中央の1着（11/21〜）', WB, 100)
show(jp, '中央のワイドの組（11/21〜、全部の組）', [(0, 3), (3, 6), (6, 10), (10, 20), (20, 35), (35, 101)], 300)
