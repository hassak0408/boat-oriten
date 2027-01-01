"""騎手のずれ（検証計画 KZ4・KZ5 の (イ)）：騎手×地域ごとに、その日より前の365日の「3着内に来た数」と「AIの3着内の見込みの和」から、
θ＝log((来た数＋足す数)÷(見込みの和＋足す数)) を出す。pipe.py が3着内の帯の直し（KN2）のあとに logit(3着内)＋θ の形で掛ける。
材料：①2026/9/29 まで＝STORE/data/ref/kishu_zure_base.csv.gz（騎手名|所属|地域×日ごとの和。chiho/work/kz5_base.py で作る）
      ②2026/9/30 から＝毎朝の一覧（STORE/data/picks/日付.json）と、pipe.py の H に入っている結果。
      直しを入れたあとの一覧には直す前の見込み（p3前）が入っているので、そちらを使う（直した物のずれを、もう一度直さないため）。"""
import glob, json, os
import numpy as np
import pandas as pd

REG = {'盛岡': '岩手', '水沢': '岩手', '園田': '兵庫', '姫路': '兵庫', '笠松': '笠松'}
KEY = ['競馬場', '競走年月日', 'レース番号']


def jkey(ki, ba):
    """騎（騎手名|所属）と競馬場から、騎手名|所属|地域。地域の無い場（5場の外）は空"""
    k = ki.astype(str).str.split('|', n=1, expand=True)
    a = k[0].str.strip() + '|' + (k[1] if 1 in k else '').astype(str).str.strip()
    r = ba.astype(str).str.strip().map(REG)
    return (a + '|' + r).where(r.notna(), '')


def picks_rows(store, last, today):
    """毎朝の一覧のうち、last より後で today より前の日の、馬ごとの3着内の見込み（0〜1）"""
    rows = []
    for f in sorted(glob.glob(f'{store}/data/picks/2*.json')):
        d = os.path.basename(f)[:8]
        if not (last < d < today): continue
        for r in json.load(open(f, encoding='utf-8')).get('レース', []):
            for h in r['馬']:
                p = h.get('p3前')
                rows.append((str(r['場']).strip(), d, int(r['R']), int(h['馬番']), float(p) if p is not None else max(float(h['三着内']), 0.5) / 100))
    return pd.DataFrame(rows, columns=['場', '日', 'R', '番', 'p']).drop_duplicates(['場', '日', 'R', '番'], keep='last')


def theta(store, H, today, days=365, k=50.0, base='kishu_zure_base.csv.gz'):
    """{騎手名|所属|地域: θ} と、記録用のことば"""
    B = pd.read_csv(f'{store}/data/ref/{base}', dtype={'key': str, '日': str})
    last = B['日'].max()
    lo = (pd.Timestamp(today) - pd.Timedelta(days=days)).strftime('%Y%m%d')
    P = picks_rows(store, last, today)
    X = H.loc[~H['予測'].astype(bool), KEY + ['馬番', '騎', '3着内']].copy()
    X['場'] = X['競馬場'].astype(str).str.strip(); X['日'] = X['競走年月日'].astype(str); X = X[(X['日'] > last) & (X['日'] < today)]
    X['R'] = pd.to_numeric(X['レース番号'], errors='coerce'); X['番'] = pd.to_numeric(X['馬番'], errors='coerce'); X = X.dropna(subset=['R', '番'])
    X['R'] = X['R'].astype(int); X['番'] = X['番'].astype(int)
    n0 = 0
    if len(P) and len(X):
        X['key'] = jkey(X['騎'], X['競馬場'])
        M = P.merge(X[['場', '日', 'R', '番', 'key', '3着内']], on=['場', '日', 'R', '番'], how='inner'); M['w'] = M['3着内'].astype(float)
        g = M.groupby(['場', '日', 'R']); M = M[(g['w'].transform('sum') >= 3) & (g['w'].transform('size') >= 5)].copy()
        if len(M):
            g = M.groupby(['場', '日', 'R']); M['p'] = (M['p'] * 3 / g['p'].transform('sum')).clip(1e-4, 0.97); n0 = g.ngroups
            B = pd.concat([B, M.groupby(['key', '日'])[['w', 'p']].sum().reset_index()], ignore_index=True)
    B = B[(B['日'] >= lo) & (B['日'] < today) & (B['key'] != '')]
    s = B.groupby('key')[['w', 'p']].sum()
    t = np.log((s['w'] + k) / (s['p'] + k))
    return t.to_dict(), f'元表の最後 {last}・一覧から足したレース {n0}・騎手 {len(t)}・期間 {lo}〜'
