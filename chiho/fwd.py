"""これからのレースで数える記録（前向きの確かめ）をまとめて作る。STORE/data/fwd/matome.txt（読む用）に置く。買い方の決まりではない。外れも全部数える。
数えるもの（検証計画の名前）：
  1) 一覧の当たり方：AIの1番手の1着・3着内、1番人気、上位3頭の3着内、ワイドの上位1組（地方 2026-11-17〜＝N6＋NQ1、中央 2026-11-21〜＝M8＋Q1。地方のワイドは 12/16 から WP1 で、その前とあとを分けても出す）
  2) WD5：1番人気を軸に、7番人気以下の馬へのワイド。相手がAIの5位以内（A）と6位以下（B）
  3) Z1の印：中央の「市場より来やすい型／来にくい型」の1着の数と、市場の見込み（確定オッズ）の和（2026-11-14〜）
  4) R1中央c：中央の連対の見込み（直す前の値に、先に決めた直しをかけたもの）の帯ごとの合い方（2026-11-14〜）
  ※ 3) と 6) には、窓口で見える表示で選んだ形（AC3b・AC3）も並べる（確定は窓口では見えないため）
  9) JN4：地方の乗り替わりの区分ごとの単勝（一覧に区分が出た日から。2026-11-20〜の予定）
  10) JN6：地方の新顔（初めて5場で走る馬）の1番人気と、それ以外の1番人気の単勝（2026-11-21〜）
  11) UF4：地方の馬複。AIの1番手×かなり来やすい型（U3）と、同じレースのAIの組の1位（U0）（2026-11-21〜）
  12) K2F：中央の「前走で出遅れなど」の印の馬の1着・回収（2026-11-21〜）
  13) FR2：地方の、脚質が逃げ・先行×来やすい型×4〜6番人気の単勝（2026-11-22〜）
  7) WD9：地方のワイドを、AI・ワイドのオッズ・3連複のオッズを合わせた見込みの値打ち別（2026-11-18〜）
  8) E1：地方の当日の馬体重の増減の帯ごとの単勝（1〜6番人気。2026-11-18〜）
  15) ZN4：地方の、かなり来やすい型×7番人気以下の複勝（2026-11-27〜）
  14) BL3：地方の、AIと窓口のオッズを合わせた見込みで割安な馬の単勝（2026-11-26〜）
  6) ZN1・ZN2：地方の市場のずれの印（型ごとの頭数・1着・単勝の回収）と、来やすい型（かなり含む）で4〜6番人気（確定）の単勝（2026-11-18〜）
  18) NB2・KS5：地方の1着の見込みの帯ごとの合い方（2026-11-17〜。12/14 から KS5 あり）
  19) KS1：地方のよその騎手の1着（2026-11-17〜）
  20) HC2：中央の荒れやすさの印（2026-12-13〜）
  5) WD8：地方の締切前（発走の1分以上前でいちばんあとの回）のワイドのオッズと、AIの見込みを合わせた見込みの値打ち別（2026-11-12〜。重みは 11/11 までの167レースで決めて固定）
使い方：python chiho/fwd.py STORE [nosave]"""
import os, sys, glob, json, subprocess, datetime as dt, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{HERE}/jra')
import jk_wide
store = sys.argv[1]; NOSAVE = 'nosave' in sys.argv[2:]
GIT_ID = ['-c', 'user.name=github-actions[bot]', '-c', 'user.email=41898282+github-actions[bot]@users.noreply.github.com']
START = {'地方': '20261117', '中央': '20261121'}; ZN_FROM = '20261118'; Z1_FROM = '20261114'; R1C_FROM = '20261114'; WD8_FROM = '20261112'
WD8 = dict(c=0.3397, a=0.5826, b=0.5940)                   # 合わせた見込み＝1/(1+exp(−(c＋a×L(AI)＋b×L(0.75÷オッズ))))
R1C = dict(alpha=0.1429, beta=1.1026)
num = lambda v: pd.to_numeric(v, errors='coerce'); L = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
WCAL = {'地方': json.load(open(f'{HERE}/an/wide_calib.json', encoding='utf-8')), '中央': json.load(open(f'{HERE}/jra/jra_wide_calib.json', encoding='utf-8'))}
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
_WT = {}


def wcal(day):
    """地方のワイドの直しの表。その日の一覧を作った時の表（JSON の「表」。12/31 の全部の場で学ぶ形から、形ごとに作り直している）を使う。書いていない日は元の表（1/2 だけは「表」を書く前の一覧なので、学びの言葉で見分ける）"""
    if day not in _WT:
        f = f'{store}/data/picks/{day}.json'; O = json.load(open(f, encoding='utf-8')) if os.path.exists(f) else {}; t = O.get('表') or ('_zen_nn' if '全部の場' in (O.get('学び') or '') else ''); p = f'{HERE}/an/wide_calib{t}.json'; _WT[day] = json.load(open(p, encoding='utf-8')) if t and os.path.exists(p) else WCAL['地方']
    return _WT[day]




def nar_results():
    """{(日, 場, R): dict(fin={馬番: 着}, pop={馬番: 人気}, W={組: 払戻})}"""
    out = {}
    for d in sorted(glob.glob(f'{store}/data/daily/2*')):
        hp, pp = f'{d}/race_horselist.csv.gz', f'{d}/race_payback.csv.gz'
        if not (os.path.exists(hp) and os.path.exists(pp)): continue
        H, P = rd(hp), rd(pp)
        for k, g in H.groupby(['競走年月日', '競馬場', 'レース番号']):
            out[(k[0], k[1], int(k[2]))] = dict(fin=dict(zip(num(g['馬番']), num(g['着順']))), pop=dict(zip(num(g['馬番']), num(g['人気']))), odds={}, W={}, tan={}, Q={}, fuku={})
        for _, r in P.iterrows():
            k = (r['競走年月日'], r['競馬場'], int(r['レース番号']))
            if k not in out: continue
            a, y = num(r.get('単勝組番', '')), num(str(r.get('単勝払戻金（円）', '')).replace(',', ''))
            if a == a and y == y: out[k]['tan'][int(a)] = y
            for i in (1, 2, 3):
                a, y = num(r.get(f'複勝組番{i}', '')), num(str(r.get(f'複勝払戻金{i}（円）', '')).replace(',', ''))
                if a == a and y == y: out[k]['fuku'][int(a)] = y
            a, b, y = num(r.get('馬複組番1', '')), num(r.get('馬複組番2', '')), num(str(r.get('馬複払戻金（円）', '')).replace(',', ''))
            if a == a and b == b and y == y: out[k]['Q'][frozenset((int(a), int(b)))] = y
            for i in (1, 2, 3):
                a, b, y = num(r.get(f'ワイド組番{i}馬番1', '')), num(r.get(f'ワイド組番{i}馬番2', '')), num(str(r.get(f'ワイド払戻金{i}（円）', '')).replace(',', ''))
                if a == a and b == b and y == y: out[k]['W'][frozenset((int(a), int(b)))] = y
    return out


def jra_results():
    out = {}; y = dt.date.today().year
    hs = [rd(f) for yy in (y - 1, y) for f in glob.glob(f'{store}/jra/data/{yy}/*_horses.csv.gz')]; rs = [rd(f) for yy in (y - 1, y) for f in glob.glob(f'{store}/jra/data/{yy}/*_races.csv.gz')]
    if not hs: return out
    H = pd.concat(hs, ignore_index=True); H = H[H['年月日'] >= '20261101']; R = pd.concat(rs, ignore_index=True); R = R[R['年月日'] >= '20261101']
    for k, g in H.groupby(['年月日', '場', 'R']):
        out[(k[0], k[1], int(k[2]))] = dict(fin=dict(zip(num(g['馬番']), num(g['着順']))), pop=dict(zip(num(g['馬番']), num(g['人気']))), odds=dict(zip(num(g['馬番']), num(g['単勝オッズ']))), W={},
                                            jk=dict(zip(num(g['馬番']), g['騎手'].astype(str).str.strip())))
    for _, r in R.iterrows():
        k = (r['年月日'], r['場'], int(r['R'])); p = json.loads(r['払戻']) if r.get('払戻') else {}; w = p.get('ワイド')
        if k in out:   # レースの組（SN2）：重賞・オープン・条件戦・新馬と未勝利・障害
            out[k]['sd'] = r.get('芝ダ', ''); out[k]['new'] = r.get('条件', '') == '新馬'
            g_, c_ = r.get('格', ''), r.get('条件', '')
            out[k]['cls'] = '障害' if r.get('芝ダ', '') == '障害' else '重賞' if g_ in ('GI', 'GII', 'GIII') else 'オープン' if c_ == 'オープン' else '条件戦' if c_ in ('1勝', '2勝', '3勝') else '新馬・未勝利'
        if k not in out or not w or len(w) != 3: continue
        fin = out[k]['fin']; t = sorted((v, n) for n, v in fin.items() if v == v and v <= 3)
        if [v for v, _ in t] != [1, 2, 3]: continue
        a, b, c = (int(n) for _, n in t); out[k]['W'] = {frozenset((a, b)): w[0], frozenset((a, c)): w[1], frozenset((b, c)): w[2]}
        fk = p.get('複勝') or []
        if len(fk) >= 3: out[k]['F'] = {a: fk[0], b: fk[1], c: fk[2]}
    return out


def picks(kind):
    out = {}
    for f in sorted(glob.glob(f'{store}/data/picks/2*_jra.json' if kind == '中央' else f'{store}/data/picks/2???????.json')):
        day = os.path.basename(f)[:8]
        try: J = json.load(open(f, encoding='utf-8'))
        except Exception: continue
        for r in J.get('レース', []): out[(day, r['場'], int(r['R']))] = r
    return out


lines = [f'これからのレースで数える記録（{dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%Y-%m-%d %H:%M")} に作った）。買い方の決まりではない。回収は確定の払戻、1点100円。', '']
RES = {'地方': nar_results(), '中央': jra_results()}; PK = {'地方': picks('地方'), '中央': picks('中央')}
pct = lambda a, b: f'{a / b * 100:.1f}%' if b else '—'
SNC = {}
def snap_last(kind, day):
    """{(場, R): {馬番: (表示のオッズ, 表示の人気)}}：1分以上前のいちばんあとの回の単勝（検証計画 AC3・AC3b）"""
    if (kind, day) in SNC: return SNC[(kind, day)]
    p = f'{store}/data/daily/{day}/odds_snap.csv.gz' if kind == '地方' else f'{store}/jra/odds/{day}.csv.gz'; out = {}
    if os.path.exists(p):
        O = rd(p); pl, rc = ('競馬場', 'レース番号') if kind == '地方' else ('場', 'R'); O = O[O['賭式'] == '単勝'].copy()
        for c in ('発走まで分', '番号1', 'オッズ'): O[c] = num(O[c])
        O = O[(O['発走まで分'] >= 1) & (O['オッズ'] > 0)]
        if len(O):
            O = O[O['発走まで分'] == O.groupby([pl, rc])['発走まで分'].transform('min')]
            for (a_, b_), g in O.groupby([pl, rc]):
                g = g.drop_duplicates('番号1'); rk = g['オッズ'].rank(method='min')
                out[(a_, int(b_))] = {int(n): (float(o), int(r)) for n, o, r in zip(g['番号1'], g['オッズ'], rk)}
    SNC[(kind, day)] = out; return out
# 1) 一覧の当たり方 ／ 2) WD5
for kind in ('地方', '中央'):
    n = w1 = t1 = fw = ft = t3 = n3 = wn = wh = 0; wq = 0.0; A = [0, 0, 0.0]; B = [0, 0, 0.0]; days = set()
    WPS = {'〜12/15（WP1 なし）': [0, 0, 0.0], '12/16〜（WP1 あり）': [0, 0, 0.0]}      # 地方：ワイドの組に3着内の見込みを足した日（検証計画 WP1）で分ける
    for k, r in PK[kind].items():
        if k[0] < START[kind] or k not in RES[kind]: continue
        res = RES[kind][k]; hs = [h for h in r['馬'] if res['fin'].get(h['馬番']) == res['fin'].get(h['馬番'])]      # 着順のある馬（取消・中止は外す）
        fin = res['fin']; pop = res['pop']
        if len(hs) < 5 or not any(fin.get(h['馬番']) == 1 for h in hs): continue
        n += 1; days.add(k[0]); a = hs[0]['馬番']; w1 += fin[a] == 1; t1 += fin[a] <= 3
        fav = [x for x, p in pop.items() if p == 1]
        if len(fav) == 1: fw += fin.get(fav[0]) == 1; ft += (fin.get(fav[0]) or 99) <= 3
        for h in hs[:3]: n3 += 1; t3 += fin[h['馬番']] <= 3
        if r.get('ワイド') and res['W']:
            x, y = (int(v) for v in r['ワイド'][0]['組'].split('-')); wn += 1; wh += frozenset((x, y)) in res['W']; wq += r['ワイド'][0]['見込み'] / 100
            ws = WPS['12/16〜（WP1 あり）' if k[0] >= '20261216' else '〜12/15（WP1 なし）']; ws[0] += 1; ws[1] += frozenset((x, y)) in res['W']; ws[2] += r['ワイド'][0]['見込み'] / 100
        if len(fav) == 1 and res['W']:
            for rk, h in enumerate(hs, 1):
                if (pop.get(h['馬番']) or 0) >= 7:
                    acc = A if rk <= 5 else B; acc[0] += 1; pay = res['W'].get(frozenset((int(fav[0]), int(h['馬番']))), 0); acc[1] += pay > 0; acc[2] += pay
    lines += [f'【{kind}】一覧の当たり方（{START[kind][4:6]}/{START[kind][6:]}〜、{len(days)}日・{n}レース）',
              f'  AIの1番手：1着 {w1}（{pct(w1, n)}）・3着内 {t1}（{pct(t1, n)}）／1番人気：1着 {fw}（{pct(fw, n)}）・3着内 {ft}（{pct(ft, n)}）',
              f'  上位3頭の3着内 {t3}/{n3}（{pct(t3, n3)}）／ワイドの上位1組 的中 {wh}/{wn}（{pct(wh, wn)}。見込みの平均 {pct(wq, wn)}）',
              *([f'  ワイドの上位1組の区切り（WP1）：' + '／'.join(f'{nm} 的中 {v[1]}/{v[0]}（{pct(v[1], v[0])}。見込みの平均 {pct(v[2], v[0])}）' for nm, v in WPS.items())] if kind == '地方' else []),
              f'  WD5（1番人気×7番人気以下のワイド）：相手がAIの5位以内 {A[0]}点・的中 {pct(A[1], A[0])}・回収 {pct(A[2] / 100, A[0])}／6位以下 {B[0]}点・的中 {pct(B[1], B[0])}・回収 {pct(B[2] / 100, B[0])}', '']
# 3) Z1の印 ／ 4) R1中央c
Z = {'市場よりかなり来やすい型': [0, 0, 0.0], '市場より来やすい型': [0, 0, 0.0], '市場より来にくい型': [0, 0, 0.0]}; ZB = [0, 0, 0.0]; ZBw = [0, 0, 0.0]; bands = {}; zr = set()      # ZB：来やすい型（かなり含む）で単勝3〜6倍（確定オッズ）
for k, r in PK['中央'].items():
    if k not in RES['中央']: continue
    res = RES['中央'][k]; od = res['odds']; fin = res['fin']; hs = r['馬']
    if any(od.get(h['馬番']) != od.get(h['馬番']) or not od.get(h['馬番']) for h in hs if fin.get(h['馬番']) == fin.get(h['馬番'])): continue
    run = [h for h in hs if fin.get(h['馬番']) == fin.get(h['馬番'])]
    if len(run) < 5: continue
    inv = sum(1 / od[h['馬番']] for h in run)
    for h in run:
        if k[0] >= Z1_FROM and h.get('型') in Z: zr.add(k); Z[h['型']][0] += 1; Z[h['型']][1] += fin[h['馬番']] == 1; Z[h['型']][2] += (1 / od[h['馬番']]) / inv
        if k[0] >= '20261121' and h.get('型') in ('市場よりかなり来やすい型', '市場より来やすい型') and 3 <= od[h['馬番']] < 6: ZB[0] += 1; ZB[1] += fin[h['馬番']] == 1; ZB[2] += od[h['馬番']] * 100 * (fin[h['馬番']] == 1)
        sw = snap_last('中央', k[0]).get((k[1], k[2]), {}) if k[0] >= '20261121' else {}
        if h.get('型') in ('市場よりかなり来やすい型', '市場より来やすい型') and h['馬番'] in sw and 3 <= sw[h['馬番']][0] < 6: ZBw[0] += 1; ZBw[1] += fin[h['馬番']] == 1; ZBw[2] += od[h['馬番']] * 100 * (fin[h['馬番']] == 1)
        if k[0] >= R1C_FROM and h.get('連対の素') is not None:
            p = h['連対の素'] / 100; q = 1 / (1 + np.exp(-(R1C['alpha'] + R1C['beta'] * L(p)))); b = min(int(q * 10), 9); x = bands.setdefault(b, [0, 0.0, 0, 0.0]); x[0] += 1; x[1] += q; x[2] += fin[h['馬番']] <= 2; x[3] += p
lines += [f'【中央】市場のずれの印（11/14〜16 は Z1、11/21〜 は Z2。{len(zr)}レース。1,000レースで判断）', f'  ZS2：来やすい型（かなりも含む）で単勝3〜6倍（11/21〜）：{ZB[0]}頭・1着 {ZB[1]}・回収 {pct(ZB[2] / 100, ZB[0])}', f'  AC3b：同じ形を、窓口で見える締切前のオッズ（1分以上前のいちばんあとの回）で3〜6倍に選んだ時：{ZBw[0]}頭・1着 {ZBw[1]}・回収 {pct(ZBw[2] / 100, ZBw[0])}'] + [f'  {nm}：{v[0]}頭・1着 {v[1]}・市場の見込みの和 {v[2]:.1f}（実際÷市場 {v[1] / v[2]:.2f}）' if v[2] else f'  {nm}：まだ無い' for nm, v in Z.items()] + ['']
# SN2：中央の重賞・オープンの★（来やすい型 f≥0.165 × 4〜9番人気、1レース1頭＝f がいちばん高い馬）の単勝（検証計画 SN2。12/12〜2027年末。途中では判断しない）
SN2_FROM, SN2_TO = '20261212', '20271231'; S2a, S2w = [], []
for k, r in PK['中央'].items():
    if not (SN2_FROM <= k[0] <= SN2_TO) or k not in RES['中央']: continue
    res = RES['中央'][k]
    if res.get('cls') not in ('重賞', 'オープン'): continue
    fin, od = res['fin'], res['odds']; sw = snap_last('中央', k[0]).get((k[1], k[2]), {})
    for pm_, out_ in ({h['馬番']: res['pop'].get(h['馬番']) for h in r['馬']}, S2a), ({n: v[1] for n, v in sw.items()}, S2w):
        cand = [h for h in r['馬'] if h.get('f') is not None and h['f'] >= 0.165 and pm_.get(h['馬番']) is not None and 4 <= pm_[h['馬番']] <= 9 and fin.get(h['馬番']) == fin.get(h['馬番'])]
        if not cand: continue
        n = max(cand, key=lambda x: x['f'])['馬番']; fav = [m for m in sorted(pm_, key=lambda m: pm_[m] if pm_[m] == pm_[m] else 99) if pm_[m] in (1, 2)][:2]
        out_.append((k[0], od[n] * 100 if fin.get(n) == 1 else 0.0, sum(res['W'].get(frozenset((n, m)), 0) for m in fav), res.get('F', {}).get(n, 0)))
def _sn(L_, lab):
    if not L_: return f'  {lab}：まだ無い'
    D_ = pd.DataFrame(L_, columns=['日', '単', 'ワ', '複'])
    return f"  {lab}：{len(D_)}レース・単勝 的中 {(D_['単'] > 0).mean() * 100:.1f}%・回収 {D_['単'].sum() / len(D_):.1f}%／数字だけ：ワイド ★−1・2番人気の2点 {D_['ワ'].sum() / (2 * len(D_)):.1f}%・複勝 {D_['複'].sum() / len(D_):.1f}%"
lines += ['【中央】SN2：重賞・オープンの★（来やすい型×4〜9番人気、1レース1頭）の単勝（12/12〜2027年末。途中では判断しない）', _sn(S2w, '窓口で見える人気で4〜9番人気'), _sn(S2a, '数字だけ：確定の人気で4〜9番人気'), '']

# JK1 の騎手の印（12/12〜。数だけ。判断はしない）：決めごとごとに、実際の数と、同じ単勝オッズの帯×頭数の平均どおりの数（前の年の1月からの中央の全部の馬で出した平均）
JK1_FROM = '20261212'
def _jk_base():
    y = dt.date.today().year; hs = [rd(f) for yy in (y - 1, y) for f in glob.glob(f'{store}/jra/data/{yy}/*_horses.csv.gz')]
    if not hs: return None
    B = pd.concat(hs, ignore_index=True); B['o'] = num(B['単勝オッズ']); B = B[B['o'].notna()].copy(); B['f'] = num(B['着順'])
    B['n'] = B.groupby(['年月日', '場', 'R'])['馬番'].transform('size')
    B['帯'] = pd.cut(B['o'], [0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0, 1e9], right=False, labels=False); B['頭'] = pd.cut(B['n'], [0, 10, 14, 16, 99], labels=False)
    B['w'] = (B['f'] == 1).astype(int); B['t'] = (B['f'] <= 3).astype(int)
    return B.groupby(['帯', '頭'])[['w', 't']].mean()
JKR = [('幸の1番人気（3着内↓）', lambda j, sd, nw, p: j == '幸英明' and p == 1, 't'), ('岩田望来の1〜3番人気（3着内↑）', lambda j, sd, nw, p: j == '岩田望来' and p <= 3, 't'),
       ('西村淳也の京都の芝（3着内↑）', None, 't'), ('三浦の芝の1〜3番人気（1着↓）', lambda j, sd, nw, p: j == '三浦皇成' and sd == '芝' and p <= 3, 'w'),
       ('三浦のダートの1〜3番人気（3着内↑）', lambda j, sd, nw, p: j == '三浦皇成' and sd == 'ダート' and p <= 3, 't'), ('松山の新馬以外の1番人気（3着内↓）', lambda j, sd, nw, p: j == '松山弘平' and not nw and p == 1, 't'),
       ('北村友一の新馬（1着↑）', lambda j, sd, nw, p: j == '北村友一' and nw, 'w')]
_JB = _jk_base(); JKC = {nm: [0, 0, 0.0] for nm, _, _ in JKR}
if _JB is not None:
    _bands = [0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0, 1e9]
    for k, res in RES['中央'].items():
        if k[0] < JK1_FROM or 'jk' not in res: continue
        nrun = sum(1 for v in res['odds'].values() if v == v); hb = 0 if nrun <= 10 else 1 if nrun <= 14 else 2 if nrun <= 16 else 3
        for b, j in res['jk'].items():
            o, p, f = res['odds'].get(b), res['pop'].get(b), res['fin'].get(b)
            if not (o == o and p == p) or o is None: continue
            ob = max(i for i, x in enumerate(_bands[:-1]) if o >= x)
            for nm, fn, met in JKR:
                hit = (j == '西村淳也' and k[1] == '京都' and res.get('sd') == '芝') if fn is None else fn(j, res.get('sd', ''), res.get('new', False), p)
                if not hit: continue
                e = _JB.loc[(ob, hb), met] if (ob, hb) in _JB.index else np.nan
                c = JKC[nm]; c[0] += 1; c[1] += int((f == 1) if met == 'w' else (f == f and f <= 3)); c[2] += float(e) if e == e else 0.0
lines += ['【中央】JK1 の騎手の印（12/12〜。これまで合っていた形が、これからも続くか。数だけ・判断はしない）'] + [
    f"  {nm}：{c[0]}回・{'1着' if met == 'w' else '3着内'} {c[1]}（同じオッズの馬の平均どおりなら {c[2]:.1f}" + (f"、×{c[1] / c[2]:.2f}）" if c[2] > 0 else '）') for (nm, _, met), c in ((x, JKC[x[0]]) for x in JKR)] + ['']
lines += ['【中央】連対の見込み（R1中央c。11/14〜。40〜70%の帯が500頭ずつたまったら判断）'] + [f'  {b * 10}〜{b * 10 + 10}%：{v[0]}頭・直した見込み {v[1] / v[0] * 100:.1f}%・実際 {v[2] / v[0] * 100:.1f}%（直す前の見込み {v[3] / v[0] * 100:.1f}%）' for b, v in sorted(bands.items())] + ['']
# 6) ZN1・ZN2
ZN = {'市場よりかなり来やすい型': [0, 0, 0.0], '市場より来やすい型': [0, 0, 0.0], '市場より来にくい型': [0, 0, 0.0], '印なし': [0, 0, 0.0]}; ZN2 = [0, 0, 0.0]; ZN2w = [0, 0, 0.0]; znr = set()
for k, r in PK['地方'].items():
    if k[0] < ZN_FROM or k not in RES['地方']: continue
    res = RES['地方'][k]; fin = res['fin']; pop = res['pop']
    if not res['tan'] or not any(h.get('型') for h in r['馬']): continue
    znr.add(k)
    for h in r['馬']:
        b = h['馬番']
        if fin.get(b) != fin.get(b): continue
        t = h.get('型') or '印なし'; pay = res['tan'].get(b, 0) if fin.get(b) == 1 else 0
        ZN[t][0] += 1; ZN[t][1] += fin[b] == 1; ZN[t][2] += pay
        if '来やすい' in t and 4 <= (pop.get(b) or 0) <= 6: ZN2[0] += 1; ZN2[1] += fin[b] == 1; ZN2[2] += pay
        sw = snap_last('地方', k[0]).get((k[1], k[2]), {})
        if '来やすい' in t and b in sw and 4 <= sw[b][1] <= 6: ZN2w[0] += 1; ZN2w[1] += fin[b] == 1; ZN2w[2] += pay
lines += [f'【地方】市場のずれの印（ZN1。11/18〜、{len(znr)}レース。1,000頭で判断）'] + [f'  {nm}：{v[0]}頭・1着 {v[1]}（{pct(v[1], v[0])}）・単勝の回収 {pct(v[2] / 100, v[0])}' for nm, v in ZN.items()] + \
         [f'  ZN2：来やすい型（かなり含む）で4〜6番人気：{ZN2[0]}頭・1着 {ZN2[1]}・回収 {pct(ZN2[2] / 100, ZN2[0])}', f'  AC3：同じ形を、窓口で見える人気（1分以上前のいちばんあとの表示）で4〜6番人気に選んだ時：{ZN2w[0]}頭・1着 {ZN2w[1]}・回収 {pct(ZN2w[2] / 100, ZN2w[0])}', '']
# 9) JN4：地方の乗り替わりの区分ごとの単勝（検証計画 JN4。一覧に区分が出た日から。確定の人気・確定の払戻）
def pband(p): return '1番人気' if p == 1 else '2〜3番人気' if p <= 3 else '4〜6番人気' if p <= 6 else '7番人気以下'
JB = {}; jr = set(); JD = []; JU = [0, 0, 0.0]
for k, r in PK['地方'].items():
    if k not in RES['地方'] or not any(h.get('乗替区分') for h in r['馬']): continue
    res = RES['地方'][k]; fin = res['fin']; pop = res['pop']
    if not res['tan']: continue
    jr.add(k)
    for h in r['馬']:
        b = h['馬番']; c = h.get('乗替区分') or '無'; p = pop.get(b)
        if fin.get(b) != fin.get(b) or p is None or p != p: continue
        pay = res['tan'].get(b, 0) if fin.get(b) == 1 else 0; x = JB.setdefault((c, pband(p)), [0, 0, 0.0]); x[0] += 1; x[1] += fin[b] == 1; x[2] += pay
        if c in ('大きく格上げ', '同じ騎手'): JD.append((k[0], pband(p), c, pay))
        if c == '大きく格上げ' and '来やすい' in (h.get('型') or ''): JU[0] += 1; JU[1] += fin[b] == 1; JU[2] += pay
lines.append(f'【地方】JN4：乗り替わりの区分ごとの単勝（{len(jr)}レース。大きく格上げが1,000頭たまったら判断）')
if JB:
    for c in ('大きく格上げ', '格上げ', '同じくらい', '格下げ', '大きく格下げ', '同じ騎手', '無'):
        n = sum(v[0] for (cc, _), v in JB.items() if cc == c); y = sum(v[2] for (cc, _), v in JB.items() if cc == c)
        if n: lines.append(f'  {c}：{n}頭・回収 {pct(y / 100, n)}（' + '・'.join(f"{b} {JB[(c, b)][0]}頭 {pct(JB[(c, b)][2] / 100, JB[(c, b)][0])}" for b in ('1番人気', '2〜3番人気', '4〜6番人気', '7番人気以下') if (c, b) in JB) + '）')
    J4 = pd.DataFrame(JD, columns=['日', '帯', '区分', '払戻'])
    def diff(J):
        up = J[J['区分'] == '大きく格上げ']; sm = J[J['区分'] == '同じ騎手']
        if not len(up): return np.nan
        w = up['帯'].value_counts(normalize=True); ru = up.groupby('帯')['払戻'].mean(); rs = sm.groupby('帯')['払戻'].mean()
        return float(sum(w[b] * (ru[b] - rs.get(b, np.nan)) for b in w.index if b in rs.index))
    nu = int((J4['区分'] == '大きく格上げ').sum()); pt = diff(J4); ds = J4['日'].unique(); rng = np.random.default_rng(0); bs = []
    for _ in range(1000 if nu else 0):
        pick = rng.choice(ds, len(ds)); bs.append(diff(pd.concat([J4[J4['日'] == d] for d in pick])))
    ci = f'（95%幅 {np.nanpercentile(bs, 2.5):+.1f}〜{np.nanpercentile(bs, 97.5):+.1f}）' if len(bs) else ''
    lines.append(f'  大きく格上げ − 同じ人気の帯の同じ騎手（回収の差）：{pt:+.1f}ポイント{ci}・大きく格上げ {nu}頭' + ('' if nu >= 1000 else '（まだ判断しない）'))
    lines.append(f'  数字だけ：大きく格上げで来やすい型（かなり含む）：{JU[0]}頭・1着 {JU[1]}・回収 {pct(JU[2] / 100, JU[0])}')
else: lines.append('  まだ無い')
lines.append('')
# 10) JN6：地方の新顔（初めて5場で走る馬）の1番人気（検証計画 JN6。2026-11-21〜。確定の人気・確定の払戻）
NEWF = {'中央から初戦', 'ほかの地方から初戦', '転入初戦', '初出走'}; J6 = []
for k, r in PK['地方'].items():
    if k[0] < '20261121' or k not in RES['地方']: continue
    res = RES['地方'][k]; fin = res['fin']; pop = res['pop']
    if not res['tan']: continue
    for h in r['馬']:
        b = h['馬番']
        if pop.get(b) != 1 or fin.get(b) != fin.get(b): continue
        J6.append((k[0], h.get('印') in NEWF, res['tan'].get(b, 0) if fin.get(b) == 1 else 0))
lines.append('【地方】JN6：新顔（初めて5場で走る馬）の1番人気（11/21〜。新顔の1番人気が300頭たまったら判断）')
if J6:
    J6 = pd.DataFrame(J6, columns=['日', '新顔', '払戻']); a6, b6 = J6[J6['新顔']], J6[~J6['新顔']]
    lines.append(f"  新顔の1番人気：{len(a6)}頭・1着 {int((a6['払戻'] > 0).sum())}・回収 {pct(a6['払戻'].sum() / 100, len(a6))} ／ それ以外の1番人気：{len(b6)}頭・回収 {pct(b6['払戻'].sum() / 100, len(b6))}")
    if len(a6) >= 300:
        ds = J6['日'].unique(); rng6 = np.random.default_rng(0); bs = []
        for _ in range(1000):
            X6 = pd.concat([J6[J6['日'] == d] for d in rng6.choice(ds, len(ds))]); bs.append(X6.loc[X6['新顔'], '払戻'].mean() - X6.loc[~X6['新顔'], '払戻'].mean())
        lines.append(f"  差 {a6['払戻'].mean() - b6['払戻'].mean():+.1f}ポイント（95%幅 {np.nanpercentile(bs, 2.5):+.1f}〜{np.nanpercentile(bs, 97.5):+.1f}）")
else: lines.append('  まだ無い')
lines.append('')
# 11) UF4：地方の馬複（検証計画 UF4。2026-11-21〜）。U3＝AIの1番手（1着の見込みが一番）とかなり来やすい型の馬の組、U0＝一覧の馬連の1組目（同じレース）、U2＝1番人気×かなり来やすい型
U4 = []; U2 = []
for k, r in PK['地方'].items():
    if k[0] < '20261121' or k not in RES['地方']: continue
    res = RES['地方'][k]
    if not res['Q']: continue
    fin = res['fin']; run = {h['馬番'] for h in r['馬'] if fin.get(h['馬番']) == fin.get(h['馬番'])}
    hs = [h for h in r['馬'] if h['馬番'] in run]
    if len(hs) < 4: continue
    top = max(hs, key=lambda h: h.get('p1', h['一着'] / 100))['馬番']; mk = [h['馬番'] for h in hs if h.get('型') == '市場よりかなり来やすい型' and h['馬番'] != top]
    q0 = r.get('馬連') or []; u0 = frozenset(int(v) for v in q0[0]['組'].split('-')) if q0 else None
    pay = lambda pr: res['Q'].get(pr, 0)
    if mk and u0 is not None and u0 <= run:
        for m in mk: U4.append((k[0], 'U3', pay(frozenset((top, m)))))
        U4.append((k[0], 'U0', pay(u0)))
    pop = res['pop']; fav = [b for b in run if pop.get(b) == 1]
    if fav:
        for h in hs:
            if h.get('型') == '市場よりかなり来やすい型' and h['馬番'] != fav[0]: U2.append(pay(frozenset((fav[0], h['馬番']))))
lines.append('【地方】UF4：馬複 U3（AIの1番手×かなり来やすい型）と同じレースの U0（AIの組の1位）（11/21〜。U3 が1,000点たまったら判断）')
if U4:
    U4 = pd.DataFrame(U4, columns=['日', '形', '払戻']); a4, b4 = U4[U4['形'] == 'U3'], U4[U4['形'] == 'U0']
    lines.append(f"  U3：{len(a4)}点・的中 {int((a4['払戻'] > 0).sum())}・回収 {pct(a4['払戻'].sum() / 100, len(a4))} ／ U0：{len(b4)}点・的中 {int((b4['払戻'] > 0).sum())}・回収 {pct(b4['払戻'].sum() / 100, len(b4))}")
    if len(a4) >= 1000:
        ds = U4['日'].unique(); rng4 = np.random.default_rng(0); bs = []
        for _ in range(1000):
            X4 = pd.concat([U4[U4['日'] == d] for d in rng4.choice(ds, len(ds))]); bs.append(X4.loc[X4['形'] == 'U3', '払戻'].mean() - X4.loc[X4['形'] == 'U0', '払戻'].mean())
        lines.append(f"  差 {a4['払戻'].mean() - b4['払戻'].mean():+.1f}ポイント（95%幅 {np.nanpercentile(bs, 2.5):+.1f}〜{np.nanpercentile(bs, 97.5):+.1f}）")
else: lines.append('  まだ無い')
lines.append(f"  数字だけ：U2（1番人気×かなり来やすい型）：{len(U2)}点・的中 {sum(1 for v in U2 if v > 0)}・回収 {pct(sum(U2) / 100, len(U2))}")
lines.append('')
# 12) K2F：中央の「前走で出遅れなど」の印の馬（検証計画 K2F。2026-11-21〜。確定の単勝オッズ）
K2 = []
for k, r in PK['中央'].items():
    if k[0] < '20261121' or k not in RES['中央']: continue
    res = RES['中央'][k]; fin, od = res['fin'], res['odds']
    if not od or any(v != v or v <= 0 for v in od.values()): continue
    z = sum(1 / v for v in od.values())
    for h in r['馬']:
        b = h['馬番']
        if '出遅れ' not in (h.get('不利明け') or '') or b not in od or fin.get(b) != fin.get(b): continue
        K2.append((k[0], int(fin[b] == 1), (1 / od[b]) / z, od[b] * 100 if fin[b] == 1 else 0.0))
lines.append('【中央】K2F：「前走で出遅れなど」の印の馬（11/21〜。300頭たまったら判断）')
if K2:
    K2 = pd.DataFrame(K2, columns=['日', '勝', '見込み', '払戻'])
    lines.append(f"  {len(K2)}頭・1着 {int(K2['勝'].sum())}（オッズの見込みの和 {K2['見込み'].sum():.1f}）・実際÷見込み {K2['勝'].sum() / K2['見込み'].sum():.2f}・回収 {pct(K2['払戻'].sum() / 100, len(K2))}")
    if len(K2) >= 300:
        ds = K2['日'].unique(); rk = np.random.default_rng(0); bs = []
        for _ in range(1000):
            X2 = pd.concat([K2[K2['日'] == d] for d in rk.choice(ds, len(ds))]); bs.append(X2['勝'].sum() / X2['見込み'].sum())
        lines.append(f"  実際÷見込みの95%幅 {np.nanpercentile(bs, 2.5):.2f}〜{np.nanpercentile(bs, 97.5):.2f}")
else: lines.append('  まだ無い')
lines.append('')
# 13) FR2：地方の、脚質が逃げ・先行で来やすい型（かなり含む）の4〜6番人気の単勝（検証計画 FR2。2026-11-22〜）
F2a, F2w, F2n = [], [], []
for k, r in PK['地方'].items():
    if k[0] < '20261122' or k not in RES['地方']: continue
    res = RES['地方'][k]; fin, pop = res['fin'], res['pop']
    if not res['tan']: continue
    sw = snap_last('地方', k[0]).get((k[1], k[2]), {})
    for h in r['馬']:
        b = h['馬番']
        if '来やすい' not in (h.get('型') or '') or fin.get(b) != fin.get(b): continue
        pay = res['tan'].get(b, 0) if fin.get(b) == 1 else 0; front = h.get('脚質') in ('逃げ', '先行')
        if 4 <= (pop.get(b) or 0) <= 6: (F2a if front else F2n).append((k[0], pay))
        if front and b in sw and 4 <= sw[b][1] <= 6: F2w.append((k[0], pay))
lines.append('【地方】FR2：脚質が逃げ・先行×来やすい型×4〜6番人気の単勝（11/22〜。500頭たまったら判断）')
def _ln(L, nm): return f"  {nm}：{len(L)}頭・1着 {sum(1 for _, v in L if v > 0)}・回収 {pct(sum(v for _, v in L) / 100, len(L))}"
lines += [_ln(F2a, '逃げ・先行（確定の人気）'), _ln(F2w, '逃げ・先行（窓口で見える人気）'), _ln(F2n, 'くらべる相手：逃げ・先行でない来やすい型（確定の人気）')]
if len(F2a) >= 500:
    F2d = pd.DataFrame(F2a, columns=['日', '払戻']); ds = F2d['日'].unique(); rf = np.random.default_rng(0); bs = []
    for _ in range(1000):
        X = pd.concat([F2d[F2d['日'] == d] for d in rf.choice(ds, len(ds))]); bs.append(X['払戻'].mean())
    lines.append(f"  回収の95%幅 {np.nanpercentile(bs, 2.5):.0f}〜{np.nanpercentile(bs, 97.5):.0f}%")
lines.append('')
# 5) WD8
T = []
for d in sorted(glob.glob(f'{store}/data/daily/2*')):
    day = os.path.basename(d); op = f'{d}/odds_snap.csv.gz'
    if day < WD8_FROM or not os.path.exists(op): continue
    O = rd(op); O = O[O['賭式'] == 'ワイド']
    for c in ('発走まで分', '番号1', '番号2', 'オッズ'): O[c] = num(O[c])
    O = O[O['発走まで分'] >= 1]
    if not len(O): continue
    O = O[O['発走まで分'] == O.groupby(['競馬場', 'レース番号'])['発走まで分'].transform('min')]
    for (pl, rno), g in O.groupby(['競馬場', 'レース番号']):
        k = (day, pl, int(rno)); r = PK['地方'].get(k); res = RES['地方'].get(k)
        if r is None or res is None or len(res['W']) != 3: continue
        hs = r['馬']; nums = [h['馬番'] for h in hs]; p1 = np.array([h.get('p1', max(h['一着'], 0.5) / 100) for h in hs], float); p1 = p1 / p1.sum()
        C0 = wcal(day); M = jk_wide.pairprob(p1, C0['λ2'], C0['λ3']); pos = {int(x): i for i, x in enumerate(nums)}
        for a, b, o in zip(g['番号1'], g['番号2'], g['オッズ']):
            if a != a or b != b or o != o or o <= 0 or int(a) not in pos or int(b) not in pos: continue
            q = float(np.interp(M[pos[int(a)], pos[int(b)]], C0['見込み'], C0['直した見込み']))
            bb = 1 / (1 + np.exp(-(WD8['c'] + WD8['a'] * L(q) + WD8['b'] * L(min(0.75 / o, 0.99))))); T.append((day, f'{pl}{rno}', bb, o, res['W'].get(frozenset((int(a), int(b))), 0)))
lines.append(f'【地方】WD8：AIとオッズを合わせた見込みの値打ち別のワイド（11/12〜。1,000レースで判断）')
if T:
    T = pd.DataFrame(T, columns=['日', 'レース', 'b', 'o', '払戻']); T['v'] = T['b'] * T['o']; T['帯'] = pd.cut(T['v'], [0, .7, .8, .9, 1.0, 99], labels=['0.7未満', '0.7〜0.8', '0.8〜0.9', '0.9〜1.0', '1.0以上'], right=False)
    lines.append(f"  {T['日'].nunique()}日・{T.groupby(['日', 'レース']).ngroups}レース・{len(T)}組")
    for b, g in T.groupby('帯', observed=True): lines.append(f"  値打ち {b}：{len(g)}点・合わせた見込み {g['b'].mean() * 100:.1f}%・的中 {(g['払戻'] > 0).mean() * 100:.1f}%・回収 {g['払戻'].mean():.1f}%")
else: lines.append('  まだ無い')
# 7) WD9：地方のワイドを、AI・ワイドのオッズ・3連複のオッズを合わせた見込みで見る（検証計画 E4。重みは 10/25〜11/11 の167レースで決めて固定。11/18〜）
WD9 = dict(c=0.4509, ai=0.4785, ww=0.1531, w3=0.5749); WD9_FROM = '20261118'; T9 = []
WD12_FROM = '20261201'; T12 = []   # WD12：AI無し。3連複から見たワイドの見込み10%以上の組の値打ち（検証計画 WD11・WD12。12/1〜）
for d in sorted(glob.glob(f'{store}/data/daily/2*')):
    day = os.path.basename(d); op = f'{d}/odds_snap.csv.gz'
    if day < WD9_FROM or not os.path.exists(op): continue
    O = rd(op)
    for c in ('発走まで分', '番号1', '番号2', '番号3', 'オッズ'): O[c] = num(O[c])
    O = O[O['発走まで分'] >= 1]
    if not len(O): continue
    lastt = O.groupby(['競馬場', 'レース番号'])['発走まで分'].transform('min'); O = O[O['発走まで分'] == lastt]
    for (pl, rno), g in O.groupby(['競馬場', 'レース番号']):
        k = (day, pl, int(rno)); r = PK['地方'].get(k); res = RES['地方'].get(k)
        if r is None or res is None or len(res['W']) != 3: continue
        w = g[(g['賭式'] == 'ワイド') & (g['オッズ'] > 0)]; t3 = g[(g['賭式'] == '３連複') & (g['オッズ'] > 0)]
        if not len(w) or not len(t3): continue
        q3 = (1 / t3['オッズ']).values; q3 = q3 / q3.sum(); w3 = {}
        for (a1, a2, a3), v in zip(t3[['番号1', '番号2', '番号3']].astype(int).values, q3):
            for pr in ((a1, a2), (a1, a3), (a2, a3)): w3[frozenset(pr)] = w3.get(frozenset(pr), 0) + v
        iw = 1 / w['オッズ'].values; iw = 3 * iw / iw.sum()
        hs = r['馬']; nums = [h['馬番'] for h in hs]; p1 = np.array([h.get('p1', max(h['一着'], 0.5) / 100) for h in hs], float); p1 = p1 / p1.sum()
        C0 = wcal(day); M = jk_wide.pairprob(p1, C0['λ2'], C0['λ3']); pos = {int(x): i for i, x in enumerate(nums)}
        for (a1, a2), ww, o in zip(w[['番号1', '番号2']].astype(int).values, iw, w['オッズ'].values):
            pr = frozenset((a1, a2))
            if a1 not in pos or a2 not in pos or pr not in w3: continue
            ai = float(np.interp(M[pos[a1], pos[a2]], C0['見込み'], C0['直した見込み']))
            bb = 1 / (1 + np.exp(-(WD9['c'] + WD9['ai'] * L(ai) + WD9['ww'] * L(ww) + WD9['w3'] * L(w3[pr])))); T9.append((day, f'{pl}{rno}', bb, o, res['W'].get(pr, 0)))
            if day >= WD12_FROM and w3[pr] >= 0.10: T12.append((day, f'{pl}{rno}', w3[pr], o, res['W'].get(pr, 0)))
lines.append('【地方】WD9：AI・ワイドのオッズ・3連複のオッズを合わせた見込みの値打ち別のワイド（11/18〜。1,000レースで判断）')
if T9:
    T9 = pd.DataFrame(T9, columns=['日', 'レース', 'b', 'o', '払戻']); T9['v'] = T9['b'] * T9['o']; T9['帯'] = pd.cut(T9['v'], [0, .7, .8, .9, 1.0, 1.1, 99], labels=['0.7未満', '0.7〜0.8', '0.8〜0.9', '0.9〜1.0', '1.0〜1.1', '1.1以上'], right=False)
    lines.append(f"  {T9['日'].nunique()}日・{T9.groupby(['日', 'レース']).ngroups}レース・{len(T9)}組")
    for b, g in T9.groupby('帯', observed=True): lines.append(f"  値打ち {b}：{len(g)}点・合わせた見込み {g['b'].mean() * 100:.1f}%・的中 {(g['払戻'] > 0).mean() * 100:.1f}%・回収 {g['払戻'].mean():.1f}%")
else: lines.append('  まだ無い')
lines.append('【地方】WD12：AI無し。3連複から見て来る見込み10%以上の組で、ワイドだけ安く売られている組（値打ち＝3連複から見た見込み×ワイドの下のオッズ。12/1〜。値打ち0.9以上が1,000点で判断）')
if T12:
    T12 = pd.DataFrame(T12, columns=['日', 'レース', 'b', 'o', '払戻']); T12['v'] = T12['b'] * T12['o']
    lines.append(f"  {T12['日'].nunique()}日・{T12.groupby(['日', 'レース']).ngroups}レース・{len(T12)}組")
    for nm, g in (('0.8〜0.9', T12[(T12['v'] >= .8) & (T12['v'] < .9)]), ('0.9以上（判断の所）', T12[T12['v'] >= .9])):
        if not len(g): lines.append(f'  値打ち {nm}：まだ無い'); continue
        du, ix = np.unique(g['日'].to_numpy(), return_inverse=True); Wb = np.random.default_rng(12).poisson(1.0, (2000, len(du))).astype(float)
        bs = (Wb @ np.bincount(ix, g['払戻'].to_numpy(float), len(du))) / np.maximum(Wb @ np.bincount(ix, None, len(du)), 1e-9)
        lines.append(f"  値打ち {nm}：{len(g)}点・見込み {g['b'].mean() * 100:.1f}%・的中 {(g['払戻'] > 0).mean() * 100:.1f}%・払戻の割合 {g['払戻'].mean():.1f}%（95%幅 {np.percentile(bs, 2.5):.0f}〜{np.percentile(bs, 97.5):.0f}）")
else: lines.append('  まだ無い')
lines.append('')
# 8) E1：地方の当日の馬体重の増減と単勝の戻り（検証計画 E1。11/18〜）
WB = {}; E1_FROM = '20261118'
for d in sorted(glob.glob(f'{store}/data/daily/2*')):
    day = os.path.basename(d); hp, pp = f'{d}/race_horselist.csv.gz', f'{d}/race_payback.csv.gz'
    if day < E1_FROM or not (os.path.exists(hp) and os.path.exists(pp)): continue
    Hh = rd(hp); FIVE = {'盛岡', '水沢', '園田', '姫路', '笠松'}; Hh = Hh[Hh['競馬場'].isin(FIVE)]
    for _, h in Hh.iterrows():
        k = (day, h['競馬場'], int(h['レース番号'])); res = RES['地方'].get(k); fin = num(h['着順']); pop = num(h['人気']); w = num(h['馬体重増減'])
        if res is None or fin != fin or pop != pop or pop > 6: continue
        band = 'なし' if w != w else ('−10以下' if w <= -10 else '−9〜−4' if w <= -4 else '±3' if w <= 3 else '+4〜+9' if w <= 9 else '+10以上')
        x = WB.setdefault(('1〜3番人気' if pop <= 3 else '4〜6番人気', band), [0, 0, 0.0]); x[0] += 1; x[1] += fin == 1; x[2] += res['tan'].get(int(h['馬番']), 0) if fin == 1 else 0
lines.append('【地方】E1：当日の馬体重の増減と単勝（1〜6番人気。11/18〜。−9〜−4kg と +4〜+9kg がそれぞれ1,000頭たまったら判断）')
for pg in ('1〜3番人気', '4〜6番人気'):
    lines.append(f'  {pg}：' + '・'.join(f"{b} {WB[(pg, b)][0]}頭 回収{pct(WB[(pg, b)][2] / 100, WB[(pg, b)][0])}" for b in ('−10以下', '−9〜−4', '±3', '+4〜+9', '+10以上') if (pg, b) in WB) if any((pg, b) in WB for b in ('−10以下', '−9〜−4', '±3', '+4〜+9', '+10以上')) else f'  {pg}：まだ無い')
lines.append('')
# 14) BL3：地方の、AIと窓口のオッズを合わせた見込みで割安な馬の単勝（検証計画 BL3。2026-11-26〜。α・β は BL2 の全部の日の値に固定）
BL3 = dict(a=0.447, b=0.757, r=1.3, lo=3.0, hi=20.0, FROM='20261126')
def bl3_rows(frm, to='99999999'):
    """[(日, 選んだ時の人気の見込み, 1着か, 払戻)]：q ∝ 一着^a × 人気^b（足して1）、q÷人気 ≥ r・表示の単勝 lo〜hi 倍"""
    out = []
    for k, r in PK['地方'].items():
        if not (frm <= k[0] <= to) or k not in RES['地方']: continue
        res = RES['地方'][k]; fin = res['fin']
        if not res['tan']: continue
        sw = snap_last('地方', k[0]).get((k[1], k[2]), {})
        hs = [h for h in r['馬'] if h['馬番'] in sw and fin.get(h['馬番']) == fin.get(h['馬番'])]
        if len(hs) < 2: continue
        ai = np.array([max(float(h.get('一着') or 0), 0.5) / 100 for h in hs]); mk = np.array([1 / sw[h['馬番']][0] for h in hs])
        ai, mk = ai / ai.sum(), mk / mk.sum(); q = ai ** BL3['a'] * mk ** BL3['b']; q = q / q.sum()
        for h, qq, mm in zip(hs, q, mk):
            o = sw[h['馬番']][0]
            if qq / mm >= BL3['r'] and BL3['lo'] <= o <= BL3['hi']:
                win = fin.get(h['馬番']) == 1; out.append((k[0], float(mm), bool(win), res['tan'].get(h['馬番'], 0) if win else 0))
    return out
def bl3_line(R, nm):
    if not R: return f'  {nm}：まだ無い'
    n = len(R); w = sum(x[2] for x in R); e = sum(x[1] for x in R); pay = sum(x[3] for x in R)
    return f'  {nm}：{n}頭・1着 {w}・実際÷人気 {w / e:.2f}・単勝の回収 {pct(pay / 100, n)}'
B3 = bl3_rows(BL3['FROM'])
lines.append('【地方】BL3：AIと窓口のオッズを合わせた見込みで割安な馬（合わせた÷人気 1.3以上・表示の単勝3〜20倍）の単勝（11/26〜。300頭で判断）')
lines.append(bl3_line(B3, 'これからのレース'))
if len(B3) >= 300:
    B3d = pd.DataFrame(B3, columns=['日', 'm', 'w', '払戻']); ds = B3d['日'].unique(); rf = np.random.default_rng(0); bs = []
    for _ in range(1000):
        X = pd.concat([B3d[B3d['日'] == d] for d in rf.choice(ds, len(ds))]); bs.append(X['払戻'].mean())
    lines.append(f"  回収の95%幅 {np.nanpercentile(bs, 2.5):.0f}〜{np.nanpercentile(bs, 97.5):.0f}%（下の端が100%を超えれば割安）")
lines.append(bl3_line(bl3_rows('20261025', '20261124'), '数字だけ：α・β を決めた26日（10/25〜11/24。甘く出る）'))
lines.append('')
# 15) ZN4：地方の、かなり来やすい型×窓口の人気7番人気以下の複勝（検証計画 ZN4。2026-11-27〜）
Z4w, Z4a = [], []
for k, r in PK['地方'].items():
    if k[0] < '20261127' or k not in RES['地方']: continue
    res = RES['地方'][k]; fin, pop = res['fin'], res['pop']
    if not res['fuku']: continue
    sw = snap_last('地方', k[0]).get((k[1], k[2]), {})
    for h in r['馬']:
        b = h['馬番']
        if (h.get('型') or '') != '市場よりかなり来やすい型' or fin.get(b) != fin.get(b): continue
        v = res['fuku'].get(b, 0)
        if b in sw and sw[b][1] >= 7: Z4w.append((k[0], v))
        if (pop.get(b) or 0) >= 7: Z4a.append((k[0], v))
lines.append('【地方】ZN4：かなり来やすい型×7番人気以下の複勝（11/27〜。1,000頭で判断）')
lines += [_ln(Z4w, '窓口で見える人気で7番人気以下').replace('1着', '3着内（払戻あり）'), _ln(Z4a, '数字だけ：確定の人気で7番人気以下').replace('1着', '3着内（払戻あり）')]
if len(Z4w) >= 1000:
    Z4d = pd.DataFrame(Z4w, columns=['日', '払戻']); ds = Z4d['日'].unique(); rf = np.random.default_rng(0); bs = []
    for _ in range(1000):
        X = pd.concat([Z4d[Z4d['日'] == d] for d in rf.choice(ds, len(ds))]); bs.append(X['払戻'].mean())
    lines.append(f"  回収の95%幅 {np.nanpercentile(bs, 2.5):.0f}〜{np.nanpercentile(bs, 97.5):.0f}%（下の端が100%を超えれば割安）")
lines.append('')
# SN7：地方の★（かなり来やすい型×窓口で4〜6番人気）の単勝（検証計画 SN7。12/10〜。300回で78%を下回ったらやめる線。それより前は数だけ）
S7 = []
for k, r in PK['地方'].items():
    if k[0] < '20261210' or k not in RES['地方']: continue
    res = RES['地方'][k]; fin = res['fin']; sw = snap_last('地方', k[0]).get((k[1], k[2]), {})
    top = sorted(r['馬'], key=lambda h: (-h['指数'], -(h.get('p1') or h.get('一着', 0) / 100)))[0]['馬番'] if k[0] >= '20261212' else None      # 12/12 から指数1位には★を出さない（ST1）
    for h in r['馬']:
        b = h['馬番']
        if 'かなり来やすい' in (h.get('型') or '') and b in sw and 4 <= sw[b][1] <= 6 and fin.get(b) == fin.get(b) and b != top:
            S7.append((k[0], res['tan'].get(b, sw[b][0] * 100) if fin.get(b) == 1 else 0.0))
lines.append('【地方】SN7：★（かなり来やすい型×窓口で4〜6番人気）の単勝（12/10〜。300回で78%を下回ったらやめる線）')
lines.append(f"  {len(S7)}回・1着 {sum(1 for _, y in S7 if y > 0)}・払戻 {sum(y for _, y in S7):,.0f}円・回収 {pct(sum(y for _, y in S7) / 100, len(S7))}" if S7 else '  まだ無い')
lines.append('')
# SN9（前向き）：★（かなり来やすい型×窓口で4〜9番人気、指数1位を除く）の単勝（12/22〜。ページの★の決まりを4〜9番人気に広げた）
S9 = []
for k, r in PK['地方'].items():
    if k[0] < '20261222' or k not in RES['地方']: continue
    res = RES['地方'][k]; fin = res['fin']; sw = snap_last('地方', k[0]).get((k[1], k[2]), {})
    top = sorted(r['馬'], key=lambda h: (-h['指数'], -(h.get('p1') or h.get('一着', 0) / 100)))[0]['馬番']
    for h in r['馬']:
        b = h['馬番']
        if 'かなり来やすい' in (h.get('型') or '') and b in sw and 4 <= sw[b][1] <= 9 and fin.get(b) == fin.get(b) and b != top:
            S9.append((k[0], res['tan'].get(b, sw[b][0] * 100) if fin.get(b) == 1 else 0.0))
lines.append('【地方】SN9：★（かなり来やすい型×窓口で4〜9番人気）の単勝（12/22〜。数だけ。ページは12/22昼に4〜6番人気へ戻した＝GS1）')
lines.append(f"  {len(S9)}回・1着 {sum(1 for _, y in S9 if y > 0)}・払戻 {sum(y for _, y in S9):,.0f}円・回収 {pct(sum(y for _, y in S9) / 100, len(S9))}" if S9 else '  まだ無い')
lines.append('')
# AB2（前向き）：盛岡・水沢の「能検が速い」馬（能力検査のあとの最初のレースで、能検のタイムが基準より1000mあたり0.70秒以上速い）の、窓口で1〜9番人気の単勝（12/24〜。150点で85%未満・300点で100%未満ならやめる。検証計画 AB2）
AB = []
for k, r in PK['地方'].items():
    if k[0] < '20261224' or k not in RES['地方'] or k[1] not in ('盛岡', '水沢'): continue
    res = RES['地方'][k]; fin = res['fin']; sw = snap_last('地方', k[0]).get((k[1], k[2]), {})
    for h in r['馬']:
        b = h['馬番']; nk = h.get('能検') or {}
        if nk.get('帯') == '速い' and b in sw and 1 <= sw[b][1] <= 9 and fin.get(b) == fin.get(b):
            AB.append((k[0], res['tan'].get(b, sw[b][0] * 100) if fin.get(b) == 1 else 0.0))
lines.append('【地方】AB2：盛岡・水沢の「能検が速い」馬（能検のあとの最初のレース）で、窓口1〜9番人気の単勝（12/24〜。150点で85%未満・300点で100%未満ならやめる）')
lines.append(f"  {len(AB)}回・1着 {sum(1 for _, y in AB if y > 0)}・払戻 {sum(y for _, y in AB):,.0f}円・回収 {pct(sum(y for _, y in AB) / 100, len(AB))}" if AB else '  まだ無い')
lines.append('')
# FV6：地方の不安な1番人気（窓口の1番人気の f ≤ −0.285）のレースの、来やすい型（かなり含む、1番人気を除く）の単勝（検証計画 FV6。12/3〜。300点で判断）
F6 = []; F6n = 0
for k, r in PK['地方'].items():
    if k[0] < '20261203' or k not in RES['地方']: continue
    res = RES['地方'][k]; fin = res['fin']; sw = snap_last('地方', k[0]).get((k[1], k[2]), {})
    fv = [b for b, v in sw.items() if v[1] == 1]
    if len(fv) != 1: continue
    fh = next((h for h in r['馬'] if h['馬番'] == fv[0]), None)
    if fh is None or fh.get('f') is None or fh['f'] > -0.285: continue
    F6n += 1
    for h in r['馬']:
        b = h['馬番']
        if b != fv[0] and (h.get('f') if h.get('f') is not None else -9) >= 0.2964 and b in sw and fin.get(b) == fin.get(b):
            F6.append((k[0], res['tan'].get(b, sw[b][0] * 100) if fin.get(b) == 1 else 0.0))
lines.append('【地方】FV6：不安な1番人気（窓口の1番人気の f が −0.285 以下）のレースの、来やすい型（1番人気を除く）の単勝（12/3〜。300点で判断。数えるだけ）')
lines.append(f"  不安な1番人気のレース {F6n}・{len(F6)}点・1着 {sum(1 for _, y in F6 if y > 0)}・払戻 {sum(y for _, y in F6):,.0f}円・回収 {pct(sum(y for _, y in F6) / 100, len(F6))}" if F6 else f'  不安な1番人気のレース {F6n}・まだ無い')
lines.append('')
# TR1：ページの試し（5場、指数の上位3頭で f ≤ −0.285 の「1番人気なら不安」の馬が窓口で1番人気になったレースの、来やすい型の単勝。12/21〜。数だけ）
T1 = []; T1n = 0
for k, r in PK['地方'].items():
    if k[0] < '20261221' or k not in RES['地方']: continue
    res = RES['地方'][k]; fin = res['fin']; sw = snap_last('地方', k[0]).get((k[1], k[2]), {})
    fv = [b for b, v in sw.items() if v[1] == 1]
    if len(fv) != 1: continue
    t3 = [h['馬番'] for h in sorted(r['馬'], key=lambda h: (-h['指数'], -(h.get('p1') or h.get('一着', 0) / 100)))[:3]]
    fh = next((h for h in r['馬'] if h['馬番'] == fv[0]), None)
    if fh is None or fv[0] not in t3 or fh.get('f') is None or fh['f'] > -0.285: continue
    T1n += 1
    for h in r['馬']:
        b = h['馬番']
        if b != fv[0] and (h.get('f') if h.get('f') is not None else -9) >= 0.2964 and b in sw and fin.get(b) == fin.get(b):
            T1.append((k[0], res['tan'].get(b, sw[b][0] * 100) if fin.get(b) == 1 else 0.0))
lines.append('【地方】TR1：5場の「1番人気なら不安」（印の馬が窓口で1番人気になったレースの、来やすい型の単勝。12/21〜。数だけ。ページは12/22昼に外の場へ移した＝GS1）')
lines.append(f"  当たったレース {T1n}・{len(T1)}点・1着 {sum(1 for _, y in T1 if y > 0)}・払戻 {sum(y for _, y in T1):,.0f}円・回収 {pct(sum(y for _, y in T1) / 100, len(T1))}" if T1 else f'  当たったレース {T1n}・まだ無い')
lines.append('')
# FV8：地方すべての場の不安な1番人気のレースの、来やすい型（1番人気を除く）の単勝（検証計画 FV8。5場 12/3〜・外の場 12/10〜。300点で判断）
FV8_TH = {'5場': -0.285, '名古屋': -0.346, '金沢': -0.346, '佐賀': -0.344, '高知': -0.344, '門別': -0.283, '大井': -0.304, '川崎': -0.304, '船橋': -0.304, '浦和': -0.304}
def snap_other(day):
    p = f'{store}/data/daily/{day}/odds_snap_other.csv.gz'; out = {}
    if os.path.exists(p):
        O = rd(p); O = O[O['賭式'] == '単勝'].copy()
        for c in ('発走まで分', '番号1', 'オッズ'): O[c] = num(O[c])
        O = O[(O['発走まで分'] >= 1) & (O['オッズ'] > 0)]
        if len(O):
            O = O[O['発走まで分'] == O.groupby(['競馬場', 'レース番号'])['発走まで分'].transform('min')]
            for (a_, b_), g in O.groupby(['競馬場', 'レース番号']):
                g = g.drop_duplicates('番号1'); rk = g['オッズ'].rank(method='min')
                out[(a_, int(b_))] = {int(n): (float(o), int(r)) for n, o, r in zip(g['番号1'], g['オッズ'], rk)}
    return out
F8 = []; F8n = 0
for k, r in PK['地方'].items():      # 5場（窓口の人気は odds_snap、払戻は確定）
    if k[0] < '20261203' or k not in RES['地方']: continue
    res = RES['地方'][k]; fin = res['fin']; sw = snap_last('地方', k[0]).get((k[1], k[2]), {})
    fv = [b for b, v in sw.items() if v[1] == 1]
    if len(fv) != 1: continue
    fh = next((h for h in r['馬'] if h['馬番'] == fv[0]), None)
    if fh is None or fh.get('f') is None or fh['f'] > FV8_TH['5場']: continue
    F8n += 1
    for h in r['馬']:
        b = h['馬番']
        if b != fv[0] and (h.get('f') if h.get('f') is not None else -9) >= 0.2964 and b in sw and fin.get(b) == fin.get(b):
            F8.append((k[0], res['tan'].get(b, sw[b][0] * 100) if fin.get(b) == 1 else 0.0))
for f_ in sorted(glob.glob(f'{store}/data/picks_extra/2026*_*.json')):      # 外の場（窓口の人気は odds_snap_other、払戻は窓口のオッズ×100）
    day = os.path.basename(f_)[:8]; hl = f'{store}/data/daily/{day}/race_horselist_other.csv.gz'
    if day < '20261210' or not os.path.exists(hl): continue
    Hh = rd(hl); FIN = {}
    for a_, b_, c_, e_ in zip(Hh['競馬場'], Hh['レース番号'], Hh['馬番'], Hh['着順']):
        if num(b_) == num(b_) and num(c_) == num(c_): FIN.setdefault((a_, int(num(b_))), {})[int(num(c_))] = num(e_)
    SWo = snap_other(day)
    for r in json.load(open(f_, encoding='utf-8')).get('レース', []):
        pl, R = r['場'], int(r['R']); th = FV8_TH.get(pl); finr = FIN.get((pl, R), {}); sw = SWo.get((pl, R), {})
        if th is None or not any(v == v for v in finr.values()): continue
        fv = [b for b, v in sw.items() if v[1] == 1]
        if len(fv) != 1: continue
        fh = next((h for h in r['馬'] if int(h['馬番']) == fv[0]), None)
        if fh is None or fh.get('f') is None or fh['f'] > th: continue
        F8n += 1
        for h in r['馬']:
            b = int(h['馬番'])
            if b != fv[0] and (h.get('f') if h.get('f') is not None else -9) >= 0.2964 and b in sw and finr.get(b) == finr.get(b):
                F8.append((day, sw[b][0] * 100 if finr.get(b) == 1 else 0.0))
lines.append('【地方】FV8：地方すべての場の、不安な1番人気（窓口の1番人気の f がまとまりの線以下）のレースの来やすい型（1番人気を除く）の単勝（5場 12/3〜・外の場 12/10〜。300点で判断。数えるだけ）')
if F8:
    yy = np.array([y for _, y in F8]); dd = np.array([d_ for d_, _ in F8]); du, ix = np.unique(dd, return_inverse=True)
    Wb = np.random.default_rng(8).poisson(1.0, (2000, len(du))).astype(float); bs = (Wb @ np.bincount(ix, yy, len(du))) / np.maximum(Wb @ np.bincount(ix, None, len(du)), 1e-9)
    lines.append(f"  不安な1番人気のレース {F8n}・{len(F8)}点・1着 {int((yy > 0).sum())}・払戻 {yy.sum():,.0f}円・回収 {pct(yy.sum() / 100, len(F8))}（95%幅 {np.percentile(bs, 2.5):.0f}〜{np.percentile(bs, 97.5):.0f}%）")
else: lines.append(f'  不安な1番人気のレース {F8n}・まだ無い')
lines.append('')
# TR2：外の場の「1番人気なら不安」（指数の上位3頭で f がまとまりの線以下の馬が窓口で1番人気になったレースの、来やすい型（f ≥ 0.2964）で窓口で4〜9番人気の馬の単勝。12/23〜。150点で85%未満・300点で100%未満ならやめる。検証計画 GS1b）
T2 = []; T2n = 0
for f_ in sorted(glob.glob(f'{store}/data/picks_extra/2026*_*.json')):
    day = os.path.basename(f_)[:8]; hl = f'{store}/data/daily/{day}/race_horselist_other.csv.gz'
    if day < '20261223' or not os.path.exists(hl): continue
    Hh = rd(hl); FIN = {}
    for a_, b_, c_, e_ in zip(Hh['競馬場'], Hh['レース番号'], Hh['馬番'], Hh['着順']):
        if num(b_) == num(b_) and num(c_) == num(c_): FIN.setdefault((a_, int(num(b_))), {})[int(num(c_))] = num(e_)
    SWo = snap_other(day)
    for r in json.load(open(f_, encoding='utf-8')).get('レース', []):
        pl, R = r['場'], int(r['R']); th = FV8_TH.get(pl); finr = FIN.get((pl, R), {}); sw = SWo.get((pl, R), {})
        if th is None or pl in ('5場', '大井', '川崎', '船橋', '浦和') or not any(v == v for v in finr.values()): continue      # 南関東は窓口で買えない（はっさくさん 12/22）
        fv = [b for b, v in sw.items() if v[1] == 1]
        if len(fv) != 1: continue
        t3 = [int(h['馬番']) for h in sorted(r['馬'], key=lambda h: (-(h.get('指数') or 0), -(h.get('p1') or (h.get('一着') or 0) / 100)))[:3]]
        fh = next((h for h in r['馬'] if int(h['馬番']) == fv[0]), None)
        if fh is None or fv[0] not in t3 or fh.get('f') is None or fh['f'] > th: continue
        T2n += 1
        for h in r['馬']:
            b = int(h['馬番'])
            if b != fv[0] and (h.get('f') if h.get('f') is not None else -9) >= 0.2964 and b in sw and 4 <= sw[b][1] <= 9 and finr.get(b) == finr.get(b):
                T2.append((day, sw[b][0] * 100 if finr.get(b) == 1 else 0.0))
lines.append('【地方】TR2：名古屋・金沢・佐賀・高知・門別の「1番人気なら不安」（印の馬が窓口で1番人気になったレースの、来やすい型で窓口4〜9番人気の単勝。12/23〜。150点で85%未満・300点で100%未満ならやめる）')
lines.append(f"  当たったレース {T2n}・{len(T2)}点・1着 {sum(1 for _, y in T2 if y > 0)}・払戻 {sum(y for _, y in T2):,.0f}円・回収 {pct(sum(y for _, y in T2) / 100, len(T2))}" if T2 else f'  当たったレース {T2n}・まだ無い')
lines.append('')
# 18) NB2・KS5：地方の1着の見込みの帯ごとの合い方（本物の一覧の p1。取消などで着の無い馬を外して足して1に直す。KS5＝体の大きさの直しは 12/14 の5場の一覧から。外の場は 12/13 から）
NBB = [0, .05, .10, .20, .30, .40, .50, 1.01]; NBL = ['〜5', '5〜10', '10〜20', '20〜30', '30〜40', '40〜50', '50〜']; KS5_FROM = '20261214'
NB = {}
for k, r in PK['地方'].items():
    if k[0] < START['地方'] or k not in RES['地方']: continue
    fin = RES['地方'][k]['fin']; hs = [h for h in r['馬'] if fin.get(h['馬番']) == fin.get(h['馬番']) and 'p1' in h]
    if len(hs) < 5 or not any(fin.get(h['馬番']) == 1 for h in hs): continue
    s_ = sum(h['p1'] for h in hs); per_ = '12/14〜（KS5 あり）' if k[0] >= KS5_FROM else '〜12/13（KS5 なし）'
    for h in hs:
        q = h['p1'] / s_; b = NBL[int(np.searchsorted(NBB, q, side='right')) - 1]; v = NB.setdefault((per_, b), [0, 0, 0.0]); v[0] += 1; v[1] += fin[h['馬番']] == 1; v[2] += q
lines.append('【地方】NB2・KS5：1着の見込みの帯ごとの合い方（11/17〜。実際÷見込み。NB2 は 5〜20% が1より上・30%以上が1より下の形が続くかを見張る。数だけ）')
for per_ in ('〜12/13（KS5 なし）', '12/14〜（KS5 あり）'):
    vs = [(b, NB[(per_, b)]) for b in NBL if (per_, b) in NB]
    lines.append(f'  {per_}：' + ('・'.join(f'{b} {v[0]}頭 {v[1] / v[2]:.2f}' for b, v in vs) if vs else 'まだ無い'))
# 19) KS1：地方のよその騎手（所属がその場の地元でない騎手）の1着の 実際÷見込み（11/17〜。数だけ）
LOCAL = {'盛岡': {'岩手'}, '水沢': {'岩手'}, '園田': {'兵庫'}, '姫路': {'兵庫'}, '笠松': {'笠松', '愛知'}}; AFF = {}
for d in sorted(glob.glob(f'{store}/data/daily/2*')):
    hp = f'{d}/race_horselist.csv.gz'
    if os.path.basename(d) < START['地方'] or not os.path.exists(hp): continue
    Hh = rd(hp)
    if '騎手所属' not in Hh: continue
    for a_, b_, c_, e_, f_ in zip(Hh['競走年月日'], Hh['競馬場'], Hh['レース番号'], Hh['馬番'], Hh['騎手所属']):
        if num(c_) == num(c_) and num(e_) == num(e_): AFF[(a_, b_, int(num(c_)), int(num(e_)))] = f_
KJ = {'よその騎手': [0, 0, 0.0], '地元の騎手': [0, 0, 0.0]}
for k, r in PK['地方'].items():
    if k[0] < START['地方'] or k not in RES['地方'] or k[1] not in LOCAL: continue
    fin = RES['地方'][k]['fin']; hs = [h for h in r['馬'] if fin.get(h['馬番']) == fin.get(h['馬番']) and 'p1' in h]
    if len(hs) < 5 or not any(fin.get(h['馬番']) == 1 for h in hs): continue
    s_ = sum(h['p1'] for h in hs)
    for h in hs:
        a_ = AFF.get((k[0], k[1], k[2], int(h['馬番'])))
        if a_ is None: continue
        v = KJ['よその騎手' if a_ not in LOCAL[k[1]] else '地元の騎手']; v[0] += 1; v[1] += fin[h['馬番']] == 1; v[2] += h['p1'] / s_
lines.append('【地方】KS1：よその騎手の1着（11/17〜。過去は 1.17・1.08。数だけ）')
lines += [f'  {nm}：{v[0]}頭・1着 {v[1]}・見込みの和 {v[2]:.1f}（実際÷見込み {v[1] / v[2]:.2f}）' if v[2] else f'  {nm}：まだ無い' for nm, v in KJ.items()]
# 20) HC2：中央の荒れやすさの印（12/13〜）。上位3頭（3着内の順）の3着内の見込みの和 E と、実際に来た頭数
HC2_FROM = '20261213'; HC = {}
for k, r in PK['中央'].items():
    if k[0] < HC2_FROM or k not in RES['中央']: continue
    fin = RES['中央'][k]['fin']; top3 = [h for h in r['馬'] if h.get('順位', 99) <= 3]
    if len(top3) < 3 or not any(v == 1 for v in fin.values()): continue
    E = sum(h['三着内'] for h in top3) / 100; lab = '荒れやすい' if E < 1.25 else 'かたい' if E >= 1.75 else 'ふつう'
    v = HC.setdefault(lab, [0, 0.0, 0]); v[0] += 1; v[1] += E; v[2] += sum(1 for h in top3 if (fin.get(h['馬番']) or 99) <= 3)
lines.append('【中央】HC2：荒れやすさの印（12/13〜。上位3頭で3着内に来る見込みの頭数と実際。過去は どの印も差 0.03頭以内）')
lines += [f'  {lab}：{HC[lab][0]}レース・見込み {HC[lab][1] / HC[lab][0]:.2f}頭・実際 {HC[lab][2] / HC[lab][0]:.2f}頭' if lab in HC else f'  {lab}：まだ無い' for lab in ('荒れやすい', 'ふつう', 'かたい')]
lines.append('')
txt = '\n'.join(lines) + '\n'; print(txt)
if not NOSAVE:
    os.makedirs(f'{store}/data/fwd', exist_ok=True); open(f'{store}/data/fwd/matome.txt', 'w', encoding='utf-8').write(txt)
    run = lambda *a: subprocess.run(['git', '-C', store] + GIT_ID + list(a), capture_output=True, text=True)
    run('add', 'data/fwd/matome.txt')
    if run('diff', '--cached', '--quiet').returncode != 0:
        run('commit', '-q', '-m', '前向きの記録のまとめ（fwd.py）')
        for i in range(5):
            if run('push', 'origin', 'HEAD:main').returncode == 0: break
            run('fetch', '-q', '--depth', '5', 'origin', 'main'); run('rebase', '-q', 'origin/main')
