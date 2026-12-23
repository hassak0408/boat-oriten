"""能力検査の直し（検証計画 AB1・AB2）。毎朝の一覧で、盛岡・水沢の「能検のあとの最初のレース」の馬を見つけ、
1着の見込みに掛ける材料（速さ・日数・不合格・印）と、ページに出す能検の中身を返す。
- 能検は STORE/abl/abl.csv.gz（chiho-abl が毎朝取り込み、parse_abl.py が表にする）の岩手の分。今日より前の365日以内で、いちばん新しい合格。
- 馬名（全角・空白をそろえる）と年齢（1月1日に1つ上がる）で合わせる。
- 能検のあとに、もうどこかの場で走っていれば外す（5場は H の昨日まで、ほかの場は data_all の月ごと）。
- 速さ＝1000mあたりの秒の、同じ場・同じ距離の基準（2016〜2020年の合格の中央値。nar_fix.json「能検の直し」の「基準」）との差。±3で切る。
"""
import os, glob, unicodedata, datetime as dt
import numpy as np, pandas as pd

SITES = ('盛岡', '水沢')
XCOLS = ['x_spd', 'x_days', 'x_fail', 'x_ab']


def nz(s):
    return unicodedata.normalize('NFKC', str(s or '')).replace(' ', '').replace('　', '').strip()


def _tstr(v):
    if v is None or v != v: return None
    m, s = divmod(round(float(v) * 10) / 10, 60)
    return f'{int(m)}:{s:04.1f}' if m else f'{s:.1f}'


def build(TE, H, store, today, cfg):
    X = pd.DataFrame(0.0, index=TE.index, columns=XCOLS)
    info = pd.Series([None] * len(TE), index=TE.index, dtype=object)
    p = os.path.join(store, 'abl', 'abl.csv.gz')
    if not os.path.exists(p): return X, info, 'abl.csv.gz が無い'
    if not TE['競馬場'].isin(SITES).any(): return X, info, '盛岡・水沢のレースなし'
    td = pd.Timestamp(dt.datetime.strptime(today, '%Y%m%d'))
    ab = pd.read_csv(p, dtype={'日付': str})
    ab = ab[ab['組合'] == '岩手'].copy()
    ab['馬名'] = ab['馬名'].map(nz); ab['d'] = pd.to_datetime(ab['日付'], format='%Y%m%d', errors='coerce')
    ab = ab[ab['d'].notna() & (ab['d'] < td) & (ab['d'] >= td - pd.Timedelta(days=365))]
    ok = ab['合否'].fillna('').str.contains('合格') & ~ab['合否'].fillna('').str.contains('不合格')
    P = ab[ok].sort_values('d'); F = ab[ab['合否'].fillna('').str.contains('不合格')]
    # 最後に走った日
    last = H.loc[~H['予測'].astype(bool) & (pd.to_datetime(H['日']) < td)].groupby('馬')['日'].max()      # 今日より前だけ（過去の日で試すときに、あとのレースを数えない）
    lo = (td - pd.Timedelta(days=400)).strftime('%Y%m'); la = []
    for m in sorted(glob.glob(os.path.join(store, 'data_all', 'race', '20*'))):
        if os.path.basename(m) < lo: continue
        for f in glob.glob(os.path.join(m, '02_*_horselist.csv.gz')):
            try: la.append(pd.read_csv(f, usecols=['競馬場', '競走年月日', '馬名', '生年月日'], dtype={'競走年月日': str, '生年月日': str}))
            except Exception: pass
    if la:
        la = pd.concat(la, ignore_index=True); la = la[~la['競馬場'].astype(str).str.contains('ば')]
        la['馬'] = la['馬名'].astype(str) + '|' + la['生年月日'].astype(str); la['日'] = pd.to_datetime(la['競走年月日'], format='%Y%m%d', errors='coerce')
        la = la[la['日'] < td].groupby('馬')['日'].max()
        last = pd.concat([last, la]).groupby(level=0).max()
    base = cfg.get('基準', {}); fast = float(cfg.get('速い線', -0.70)); slow = float(cfg.get('遅い線', 0.61))
    n = nf = 0
    for i, r in TE[TE['競馬場'].isin(SITES)].iterrows():
        nm = nz(r['馬名']); c = P[P['馬名'] == nm]
        if c.empty: continue
        a = c.iloc[-1]
        if pd.notna(a['年齢']) and pd.notna(r.get('齢')) and int(r['齢']) - int(a['年齢']) != td.year - a['d'].year: continue
        lr = last.get(r['馬'])
        if lr is not None and pd.notna(lr) and lr > a['d']: continue      # 能検のあとにもう走っている
        dist = int(a['距離']) if pd.notna(a['距離']) else None
        b = base.get(f"{a['場']}・{dist}") if dist else None
        spd = float(a['タイム秒'] / dist * 1000 - b) if (b is not None and pd.notna(a['タイム秒'])) else None
        days = (td - a['d']).days
        fl = int(((F['馬名'] == nm) & (F['d'] < a['d']) & (F['d'] >= a['d'] - pd.Timedelta(days=180))).any())
        X.loc[i] = [float(np.clip(spd, -3, 3)) if spd is not None else 0.0, float(np.log1p(days)), float(fl), 1.0]
        band = None if spd is None else ('速い' if spd <= fast else ('遅い' if spd >= slow else 'ふつう'))
        info[i] = {'日': a['日付'], '場': a['場'], '距離': dist, 'タイム': _tstr(a['タイム秒']), '差': None if spd is None else round(spd, 2),
                   '帯': band, '不合格あり': bool(fl)}
        n += 1; nf += band == '速い'
    return X, info, f'能検のあとの最初のレースの馬 {n}頭（速い {nf}頭）'
