"""地方のページ：中央から地方に来て初戦の馬（印が「中央から初戦」「転入初戦」）に、中央での直近3走を足す（1/3 の一覧から）。AIは前の走りを知らないので、はっさくさんが自分で見られるように事実だけを出す。
馬は 馬名（カナだけ）＋生まれ年 で、置き場の jra/data（中央の成績）とつなぐ。drop_scratch.py の終わりで呼ぶ：add(一覧, 置き場, 日付)"""
import glob, os
import pandas as pd
TAGS = ('中央から初戦', '転入初戦'); num = lambda v: pd.to_numeric(v, errors='coerce'); kana = lambda s: s.astype(str).str.replace(r'[^ァ-ヶー]', '', regex=True); K = ['年月日', '場', 'R']


def add(O, store, day, last=3):
    want = [(r, h) for r in O['レース'] for h in r['馬'] if h.get('印') in TAGS]
    if not want: return 0
    L = [pd.read_csv(f, dtype=str, keep_default_na=False, usecols=['競馬場', 'レース番号', '馬番', '馬名', '生年月日']) for f in glob.glob(f'{store}/data/daily/{day}/race_horselist.csv.gz') + glob.glob(f'{store}/data/daily/{day}/race_horselist_other.csv.gz')]
    if not L: return 0
    L = pd.concat(L, ignore_index=True); by = {(p.strip(), int(r), int(u)): (k, int(b[:4])) for p, r, u, k, b in zip(L['競馬場'], L['レース番号'], L['馬番'], kana(L['馬名']), L['生年月日']) if b[:4].isdigit() and u.isdigit()}
    key = {id(h): by.get((r['場'], int(r['R']), int(h['馬番']))) for r, h in want}; names = {k[0] for k in key.values() if k}
    if not names: return 0
    y0 = str(int(day[:4]) - 4); H, R = [], []
    for f in sorted(glob.glob(f'{store}/jra/data/20*/*_horses.csv.gz')):
        if f.split('/')[-2] < y0: continue
        X = pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬名', '齢', '着順', '人気', '状態']); X['名'] = kana(X['馬名']); X['頭'] = X.groupby(K)['馬名'].transform('size'); X = X[X['名'].isin(names)]
        if len(X): H.append(X); R.append(pd.read_csv(f.replace('_horses', '_races'), dtype=str, keep_default_na=False, usecols=K + ['芝ダ', '距離', '条件', '格', 'レース名']))
    if not H: return 0
    H = pd.concat(H, ignore_index=True).merge(pd.concat(R, ignore_index=True).drop_duplicates(K, keep='last'), on=K, how='left'); H['生'] = num(H['年月日'].str[:4]) - num(H['齢']); H = H[H['年月日'] < day].sort_values('年月日'); n = 0
    for r, h in want:
        k = key[id(h)]
        if not k: continue
        Z = H[(H['名'] == k[0]) & (H['生'] == k[1])]
        if not len(Z): continue
        c = num(Z['着順']); yr = lambda d: '' if int(day) - int(d) < 10000 else d[:4] + '/'; txt = lambda x: f"{yr(x['年月日'])}{int(x['年月日'][4:6])}/{int(x['年月日'][6:])} {str(x['芝ダ'])[:1]}{x['距離']} {x['格'] or x['条件']} " + (f"{x['着順']}着" if str(x['着順']).isdigit() else (x['状態'] or '着なし')) + f"（{x['頭']}頭{x['人気'] + '人気' if str(x['人気']).isdigit() else ''}）"
        h['中央の走り'] = {'通算': f'{len(Z)}走・1着{int((c == 1).sum())}回・3着内{int((c <= 3).sum())}回', '直近': [txt(x) for x in Z.tail(last).iloc[::-1].to_dict('records')]}; n += 1
    return n
