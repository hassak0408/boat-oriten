"""地方と中央の走りを、馬ごとに1本の並びにする（検証計画 SQ1）。過去の走りを1つずつ読む NN（zen_nn4.py）に渡す。
  nar(roots, last, card)：地方の全部の場（帯広を除く）の1走1行の表。roots＝月ごとのデータの置き場（data_all・枝 old）、card＝今日の出馬表 {'R': レース, 'H': 馬}（結果なし）
  jra(jroot, ses, card)：中央の平地の1走1行の表（jra/data・jra/ses）
  build([表…], K, pop)：つないで、馬（馬名のカナ＋生まれ年）ごとに前の走り K 走の行番号と、1走ごとの数を作る。pop＝過去の人気を入れるか（地方のAIは入れる、中央のAIは入れない）
  rows(T, 場, 日, R, 馬番)：その馬が表の何番目か
1走の数：着順の割合・1着・3着内・着差（1000mあたりの秒）・タイム指数（その場・距離・馬場の勝ち馬のふつうと、その日の速さで直した 1000mあたりの秒）・最初と最後の角の位置・上り3Fの順と差・距離・賞金・頭数・馬番・斤量・馬体重・増減・年齢・
強さの点数（地方と中央を1つにつないで動かした物。その走りの後の値）・相手の点数の平均・人気。どれもその走りが終わった時点の値で、今回のレースより前の日の走りだけを使う"""
import glob, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import cj_feat as CJ
num = lambda v: pd.to_numeric(v, errors='coerce'); K0 = ['年月日', '場', 'R']; GO = {'良': 0, '稍重': 1, '重': 2, '不良': 3}; COL = K0 + ['馬番', '名', '生年', '系', '芝', '馬場c', '距離', '賞', '斤量', '馬体重', '増減', '齢', '着順', '今日', '秒', '指数', '初角', '終角', '上り', '人気']
PL = ['門別', '盛岡', '水沢', '浦和', '船橋', '大井', '川崎', '金沢', '笠松', '名古屋', '園田', '姫路', '高知', '佐賀', '中央札幌', '中央函館', '中央福島', '中央新潟', '中央東京', '中央中山', '中央中京', '中央京都', '中央阪神', '中央小倉']      # 無くなった地方の場は「ほか」（-1）


def _corner(s):
    import re
    o = {}; r = 1
    for a, b in re.findall(r'\(([^)]*)\)|([0-9]+)', str(s).replace('-', ',').replace('=', ',')):
        v = re.findall(r'[0-9]+', a or b)
        for x in v: o[int(x)] = r
        r += len(v)
    return o


def nar(roots, last='99999999', card=None, log=None):
    from feat import tsec
    K = ['競馬場', '競走年月日', 'レース番号']; RC = K + ['芝ダート区分', '距離', '馬場', '1着賞金(円)'] + [f'コーナー通過順{i}' for i in range(1, 9)]; HC = K + ['馬番', '馬名', '齢', '生年月日', '負担重量', '馬体重', '馬体重増減', '着順', 'タイム', '着差', '上がり3F', '人気']; rs, hs = [], []
    rd = lambda f, c: (lambda X: X.reindex(columns=c, fill_value='')[(X['競走年月日'] <= last) & (X['競馬場'].str.strip() != '帯広ば')] if len(X) else None)(pd.read_csv(f, dtype=str, keep_default_na=False))
    for r in roots:
        for f in sorted(glob.glob(f'{r}/race/2*/*racelist*.csv.gz')): rs.append(rd(f, RC))
        for f in sorted(glob.glob(f'{r}/race/2*/*horselist*.csv.gz')): hs.append(rd(f, HC))
    R = pd.concat([x for x in rs if x is not None and len(x)], ignore_index=True); H = pd.concat([x for x in hs if x is not None and len(x)], ignore_index=True).assign(今日=0)
    if card is not None: R = pd.concat([R, card['R'].reindex(columns=RC, fill_value='')], ignore_index=True); H = pd.concat([H, card['H'].reindex(columns=HC, fill_value='').assign(今日=1, 着順='', タイム='', 着差='')], ignore_index=True)
    for X in (R, H): X['競馬場'] = X['競馬場'].str.strip(); X['レース番号'] = num(X['レース番号']); X['競走年月日'] = X['競走年月日'].astype(str)
    R = R.drop_duplicates(K, keep='last'); H['馬番'] = num(H['馬番']); H = H[H['馬番'].notna() & H['レース番号'].notna()].drop_duplicates(K + ['馬番'], keep='last'); ch = num(H['着順']); H = H[ch.notna() | H['着差'].isin(['競走中止', '失格']) | (H['今日'] == 1)].copy()
    cf = {}; cl = {}
    for row in R[K + [f'コーナー通過順{i}' for i in range(1, 9)]].itertuples(index=False):
        v = [x for x in row[3:] if x]
        if v: cf[row[:3]] = _corner(v[0]); cl[row[:3]] = _corner(v[-1])
    k = list(zip(H['競馬場'], H['競走年月日'], H['レース番号'])); b = H['馬番'].astype(int).tolist(); f0 = np.array([cf.get(x, {}).get(y, np.nan) for x, y in zip(k, b)], float); f1 = np.array([cl.get(x, {}).get(y, np.nan) for x, y in zip(k, b)], float)
    Z = H.merge(R[K + ['芝ダート区分', '距離', '馬場', '1着賞金(円)']], on=K, how='left'); Z['n'] = Z.groupby(K)['馬番'].transform('size'); o = pd.DataFrame({'年月日': Z['競走年月日'], '場': Z['競馬場'], 'R': Z['レース番号'].astype(int), '馬番': Z['馬番'].astype(int), '名': CJ.kana(Z['馬名']), '生年': num(Z['生年月日'].str[:4]).fillna(0).astype('int64'), '系': 0, '芝': (Z['芝ダート区分'] == '芝').astype(int), '馬場c': Z['馬場'].map(GO), '距離': num(Z['距離']), '賞': np.log10(num(Z['1着賞金(円)'].str.replace(',', '')).clip(lower=1e4)),
                      '斤量': num(Z['負担重量'].str.replace(r'[^0-9.]', '', regex=True)), '馬体重': num(Z['馬体重']), '増減': num(Z['馬体重増減'].str.replace('+', '', regex=False)), '齢': num(Z['齢'].str.replace(r'[^0-9]', '', regex=True)), '着順': num(Z['着順']), '今日': Z['今日'], '秒': Z['タイム'].map(tsec), '初角': (f0 - 1) / (Z['n'] - 1).clip(lower=1).to_numpy(), '終角': (f1 - 1) / (Z['n'] - 1).clip(lower=1).to_numpy(), '上り': num(Z['上がり3F']).where(lambda v: v.between(25, 70)), '人気': num(Z['人気'])})
    W = o[(o['着順'] == 1) & o['秒'].notna() & (o['距離'] > 0)].drop_duplicates(K0).copy(); g3 = ['場', '芝', '距離', '馬場c']; g2 = g3[:3]; B = W[W['年月日'] < '20200101']; W = W.join(B.groupby(g3)['秒'].median().rename('a'), on=g3).join(B.groupby(g2)['秒'].median().rename('b'), on=g2).join(W.groupby(g2)['秒'].median().rename('c'), on=g2); W['基'] = W['a'].fillna(W['b']).fillna(W['c']); W['ず'] = (W['秒'] - W['基']) / W['距離'] * 1000; W['日ず'] = W.groupby(['年月日', '場', '芝'])['ず'].transform('median')
    o = o.merge(W[K0 + ['基', '日ず']], on=K0, how='left'); o['指数'] = (-((o['秒'] - o['基']) / o['距離'] * 1000 - o['日ず'])).clip(-12, 5)
    if log: log('地方の走り', len(o), o['年月日'].min(), o['年月日'].max())
    return o[COL]


def jra(jroot, ses, card=None, years=None, log=None):
    import jfeat
    R, H = jfeat.read_all(jroot, years); R = R.drop_duplicates(K0, keep='last'); H = H.drop_duplicates(K0 + ['馬番', '馬名'], keep='last'); H['今日'] = 0
    if card is not None: C = card.copy(); R = pd.concat([R, C.drop_duplicates(K0)[[c for c in R.columns if c in C]]], ignore_index=True); H = pd.concat([H, C[[c for c in H.columns if c in C]].assign(着順='', タイム='', 状態='', 今日=1)], ignore_index=True)
    R['障'] = ~R['コース'].str.contains('右|左|直') | ~R['芝ダ'].isin(['芝', 'ダート']); R['距離'] = num(R['距離']); R['賞'] = np.log10(num(R['賞金']).clip(lower=1e4)); J = H.merge(R[K0 + ['芝ダ', 'コース', '距離', '賞', '障', '馬場', '角']], on=K0, how='inner'); J = J[~J['障']].copy(); J = J.merge(CJ.corners(R), on=K0 + ['馬番'], how='left').merge(CJ.speed(R, J), on=K0 + ['馬番', '馬名'], how='left')
    for c in ('齢', 'タイム', '着順', '斤量', '馬体重', '増減', '馬番', 'R', '単勝オッズ'): J[c] = num(J[c]) if c in J else np.nan
    J['名'] = CJ.kana(J['馬名']); J = J[(J['名'] != '') & J['馬番'].notna() & J['R'].notna() & (J['着順'].notna() | J['状態'].isin(['競走中止', '中止', '失格']) | (J['今日'] == 1))].drop_duplicates(K0 + ['馬番'], keep='last').copy(); up = jfeat.up_from_ses(ses); U = None
    fs = sorted(glob.glob(f'{ses}/*/*.csv.gz')) if ses and os.path.isdir(ses) else []
    if fs: U = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K0 + ['馬番', '推定上り']) for f in fs], ignore_index=True); U['上り'] = num(U['推定上り']); U['R'] = num(U['R']); U['馬番'] = num(U['馬番']); U = U[U['馬番'].notna()].drop_duplicates(K0 + ['馬番']); J = J.merge(U[K0 + ['馬番', '上り']], on=K0 + ['馬番'], how='left')
    else: J['上り'] = np.nan
    n = J.groupby(K0)['馬番'].transform('size'); od = J['単勝オッズ'].where(J['単勝オッズ'] >= 1); o = pd.DataFrame({'年月日': J['年月日'].astype(str), '場': '中央' + J['場'], 'R': J['R'].astype(int), '馬番': J['馬番'].astype(int), '名': J['名'], '生年': (num(J['年月日'].str[:4]) - J['齢']).fillna(0).astype('int64'), '系': 1, '芝': (J['芝ダ'] == '芝').astype(int), '馬場c': J['馬場'].map(GO), '距離': J['距離'], '賞': J['賞'], '斤量': J['斤量'], '馬体重': J['馬体重'], '増減': J['増減'], '齢': J['齢'], '着順': J['着順'], '今日': J['今日'], '秒': J['タイム'], '指数': J['指'], '初角': J['初角'], '終角': J['終角'], '上り': J['上り'], '人気': od.groupby([J[k] for k in K0]).rank(method='min')})
    if log: log('中央の走り', len(o), o['年月日'].min(), o['年月日'].max())
    return o[COL]


NUM = ['着率', '1着', '3着内', '着差', '指数', '初角', '終角', '上順', '上差', '距離', '賞', 'n', '馬番率', '斤量', '馬体重', '増減', '齢', 'E', 'E相手']


def build(tabs, K=10, pop=True, log=None):
    """tabs＝nar・jra の表の並び。返すのは (T, sq)。T＝鍵の表（行の番号＝走りの番号）"""
    T = pd.concat(tabs, ignore_index=True); T['日'] = T['年月日'].astype('int64'); g = T.groupby(K0, sort=False); n = g['馬番'].transform('size').to_numpy(float); ch = T['着順'].to_numpy(float); dead = np.isnan(ch); T['E'] = CJ.rating(T.assign(着順=T['着順'].where(T['今日'] == 0)))
    up = T['上り']; V = pd.DataFrame({'着率': np.where(dead, 1., np.clip((ch - 1) / np.maximum(n - 1, 1), 0, 1)), '1着': (ch == 1) * 1., '3着内': (ch <= 3) * 1., '着差': ((T['秒'] - g['秒'].transform('min')) / T['距離'] * 1000).clip(0, 6), '指数': T['指数'], '初角': T['初角'], '終角': T['終角'], '上順': up.groupby([T[k] for k in K0], sort=False).rank(method='min') / n, '上差': (up - g['上り'].transform('min')).clip(0, 10), '距離': T['距離'], '賞': T['賞'], 'n': n, '馬番率': T['馬番'] / n, '斤量': T['斤量'], '馬体重': T['馬体重'].where(T['馬体重'].between(300, 700)), '増減': T['増減'].clip(-40, 40), '齢': T['齢'], 'E': T['E'], 'E相手': g['E'].transform('mean')})
    if pop: V['人気率'] = T['人気'] / n
    day = pd.to_datetime(T['年月日'], format='%Y%m%d').to_numpy().astype('datetime64[D]').astype(np.int64); h = pd.factorize(T['名'] + '|' + T['生年'].astype(str))[0]; h[((T['名'] == '') | (T['生年'] <= 1900)).to_numpy()] = -1; o = np.lexsort((T['R'].to_numpy(), day, h)); ho = h[o]; st = np.maximum.accumulate(np.where(np.r_[True, ho[1:] != ho[:-1]] | (ho < 0), np.arange(len(o)), 0)); pos = np.arange(len(o)); prev = np.full((len(o), K), -1, np.int32)
    for k in range(1, K + 1): j = pos - k; ok = j >= st; prev[o[ok], k - 1] = o[j[ok]]
    for k in range(K): v = prev[:, k]; prev[(v >= 0) & (day[np.maximum(v, 0)] >= day), k] = -1      # 同じ日の走りは使わない
    pc = T['場'].map({p: i for i, p in enumerate(PL)}).fillna(-1).to_numpy(np.int16); gc = T['馬場c'].fillna(-1).to_numpy(np.int16); X = np.column_stack([T['系'] == 1, T['芝'] == 1] + [pc == i for i in range(len(PL))]).astype(np.uint8)
    if log: log('走りの並び', len(T), '前の走りの数の平均', round(float((prev >= 0).sum(1).mean()), 2), '馬の分からない行', int((h < 0).sum()))
    return T[K0 + ['馬番', '系', '今日', '名', '生年']], dict(R=V.astype('float32'), X=X, prev=prev, B=dict(day=day.astype(np.int32), d=T['距離'].to_numpy(np.float32), pc=pc, gc=gc, gi=gc.copy(), w=T['斤量'].to_numpy(np.float32), z=(T['賞'] * np.log(10)).to_numpy(np.float32), s=T['芝'].to_numpy(np.int8)))


def rows(T, ba, day, r, no):
    """場（中央は「中央◯◯」）・日・レース番号・馬番 → 表の行番号。無い行があれば止める"""
    k = lambda a, b, c, d: pd.Series(np.asarray(a, dtype=object)).astype(str).str.strip() + '|' + pd.Series(np.asarray(b, dtype=object)).astype(str) + '|' + num(pd.Series(np.asarray(c))).astype('Int64').astype(str) + '|' + num(pd.Series(np.asarray(d))).astype('Int64').astype(str)
    s = pd.Series(np.arange(len(T)), index=k(T['場'], T['年月日'], T['R'], T['馬番']).values); s = s[~s.index.duplicated(keep='last')]; v = s.reindex(k(ba, day, r, no).values).to_numpy()
    if np.isnan(v).any(): raise RuntimeError(f'走りの表に無い行 {int(np.isnan(v).sum())}')
    return v.astype(np.int64)
