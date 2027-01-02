"""地方：血統と、馬のまわりの人（馬主・生産牧場）の成績の材料（検証計画 PD1）。今のAIの材料には、父・母父・馬主・牧場の「場のまとまりの中での勝率・3着内率」だけが入っている（ここは全部の場・距離の帯などで分けた物と、母＝きょうだい）。結果は通らず、使っていない。
地方の全部の場（ばんえいを除く）の、その日より前の3年（馬主は1年も）の成績から、ほかの馬の分だけで数える（その馬自身の走りは引く）。
値は「来た数 − 頭数から見たふつうの数」を、走った数＋30 で割ったもの（少ない時は0に近づける）と、走った数の対数。
  父：全部・同じ距離の帯・同じ場・同じ年齢の時・初めて走った時、母父：全部・同じ距離の帯、母（きょうだい）：全部、馬主：3年・1年、生産牧場：全部
make(data_all の置き場, 今日の出馬表（あれば）) → KEY＋馬番 と材料の表"""
import glob, os
import numpy as np, pandas as pd
KEY = ['競馬場', '競走年月日', 'レース番号']; K = 30.0
HC = KEY + ['馬番', '馬名', '生年月日', '齢', '父馬名', '母馬名', '母父馬名', '馬主氏名', '生産牧場名', '着順']
NAMES = ['血_父3', '血_父1', '血_父n', '血_父距3', '血_父距n', '血_父場3', '血_父場n', '血_父齢3', '血_父齢n', '血_父初3', '血_父初n', '血_母父3', '血_母父1', '血_母父n', '血_母父距3', '血_母父距n', '血_母3', '血_母1', '血_母n', '主_3', '主_1', '主_n', '主年3', '主年n', '牧_3', '牧_1', '牧_n']


def read(roots, since=None):
    hs, rs = [], []
    for root in roots:
        for d in sorted(glob.glob(f'{root}/race/2*')):
            if since and os.path.basename(d) < since: continue
            for f in glob.glob(f'{d}/*horselist*.csv.gz'): hs.append(pd.read_csv(f, dtype=str, keep_default_na=False, usecols=HC))
            for f in glob.glob(f'{d}/*racelist*.csv.gz'): rs.append(pd.read_csv(f, dtype=str, keep_default_na=False, usecols=KEY + ['距離']))
    return pd.concat([h for h in hs if len(h)], ignore_index=True), pd.concat([r for r in rs if len(r)], ignore_index=True)


def make(roots, today=None, since=None, log=None):
    """roots：data_all（と昔の分）の置き場。today=(今日の出馬表の馬, 今日のレース) を渡すと、その行の材料も作る（着順は空でよい）"""
    H, R = read(roots, since)
    if today is not None: H = pd.concat([H, today[0][HC]], ignore_index=True); R = pd.concat([R, today[1][KEY + ['距離']]], ignore_index=True)
    H = H[~H['競馬場'].str.startswith('帯広')].drop_duplicates(KEY + ['馬番'], keep='last').reset_index(drop=True); R = R.drop_duplicates(KEY, keep='last')
    H = H.merge(R, on=KEY, how='left'); ch = pd.to_numeric(H['着順'], errors='coerce'); ran = (ch.notna() | H['着順'].str.contains('中止|失格|降着', regex=True)).values
    n = pd.Series(ran.astype(float)).groupby([H[k] for k in KEY]).transform('sum').values; n = np.where(n > 0, n, 1.0); day = (pd.to_datetime(H['競走年月日'], format='%Y%m%d') - pd.Timestamp('1998-01-01')).dt.days.values.astype(np.int64)
    V = np.column_stack([ran * ((ch <= 3).values - np.minimum(3, n) / n), ran * ((ch == 1).values - 1 / n), ran.astype(float)]); dist = pd.to_numeric(H['距離'], errors='coerce').fillna(0).values
    band = np.select([dist <= 1000, dist <= 1300, dist <= 1500, dist <= 1700], [0, 1, 2, 3], 4).astype(str); age = pd.to_numeric(H['齢'].str.extract(r'(\d+)')[0], errors='coerce').fillna(9).clip(2, 5).astype(int).astype(str).values
    horse = pd.factorize(H['馬名'] + '|' + H['生年月日'])[0].astype(np.int64); H['_d'] = day; first = (pd.Series(day).groupby(horse).transform('min').values == day)

    def wsum(code, v, w):
        """同じ鍵の、その日より前の w 日の和（同じ日は入れない）"""
        c = code.astype(np.int64) * 20000 + day; o = np.argsort(c, kind='stable'); s = c[o]; cs = np.vstack([np.zeros((1, v.shape[1])), np.cumsum(v[o], axis=0)]); return cs[np.searchsorted(s, c, 'left')] - cs[np.searchsorted(s, c - w, 'left')]

    def other(name, key, w=1095, v=None):
        v = V if v is None else v; blank = (name == '').values if hasattr(name, 'values') else (name == ''); a = pd.factorize(key)[0].astype(np.int64); b = pd.factorize(pd.Series(a).astype(str) + '#' + pd.Series(horse).astype(str))[0].astype(np.int64)
        s = wsum(a, v, w) - wsum(b, v, w); s[blank] = 0; return s

    O = H[KEY + ['馬番']].copy(); r3 = lambda s: (s[:, 0] / (s[:, 2] + K)).astype(np.float32); r1 = lambda s: (s[:, 1] / (s[:, 2] + K)).astype(np.float32); ln = lambda s: np.log1p(np.maximum(s[:, 2], 0)).astype(np.float32)
    f = H['父馬名']; s = other(f, f); O['血_父3'], O['血_父1'], O['血_父n'] = r3(s), r1(s), ln(s)
    for nm, k in (('父距', f + '#' + band), ('父場', f + '#' + H['競馬場']), ('父齢', f + '#' + age)): s = other(f, k); O[f'血_{nm}3'], O[f'血_{nm}n'] = r3(s), ln(s)
    s = other(f, f, v=V * first[:, None]); O['血_父初3'], O['血_父初n'] = r3(s), ln(s); m = H['母父馬名']; s = other(m, m); O['血_母父3'], O['血_母父1'], O['血_母父n'] = r3(s), r1(s), ln(s)
    s = other(m, m + '#' + band); O['血_母父距3'], O['血_母父距n'] = r3(s), ln(s); m = H['母馬名'] + '#' + H['母父馬名']; s = other(H['母馬名'], m, 3650); O['血_母3'], O['血_母1'], O['血_母n'] = (s[:, 0] / (s[:, 2] + 10)).astype(np.float32), (s[:, 1] / (s[:, 2] + 10)).astype(np.float32), ln(s)
    w = H['馬主氏名']; s = other(w, w); O['主_3'], O['主_1'], O['主_n'] = r3(s), r1(s), ln(s); s = other(w, w, 365); O['主年3'], O['主年n'] = r3(s), ln(s); b = H['生産牧場名']; s = other(b, b); O['牧_3'], O['牧_1'], O['牧_n'] = r3(s), r1(s), ln(s)
    if log: log('血統・馬主・牧場の材料', len(O), '行', len(NAMES), '種類')
    return O
