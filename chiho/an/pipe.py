"""地方競馬の来そうな馬（毎朝の一覧。検証計画「来そうな馬の候補」）。
STORE（非公開のリポジトリ）の data/race（月ごと）と data/daily/日付（毎日の記録）から、今日の出馬表の馬ごとに
3着内・1着の見込みと脚質の予想を出し、STORE/data/picks/日付.json と 日付.txt に置く。
- モデルは毎回作る（Y年はY−1年まで、2017年から）。材料はレース前に分かるものだけで、人気・オッズは使わない。
- 1着と3着内は、レースの中で1〜3着の順を学ぶやり方（jsoft.py、中央と同じ作り方）とHGBの3着内（乱数0・1・2の平均）を合わせる（検証計画「地方：精度を上げる」。値は nar_fix.json）。
  LightGBM が無いときは前のやり方（HGB 乱数0の1着・3着内）に戻す。脚質（先頭・先行）は前のまま。
- 1着の見込みは、場×枠の群ごとの値を掛けて直す（検証計画 W1。値は nar_fix.json の「枠の付け直し」）。
- 着差を学ぶモデル（HGB、3つの平均）の見込みを、1着と3着内に掛ける（検証計画 N5 の mg。値は nar_fix.json の「着差のモデル」）。
- 朝の出馬表には馬体重が無いレースがあるので、馬体重は使わない。材料は cand3.py の「朝3」と同じ（B2＋全部の場の前の成績＝B3）。
- 全部の場の前の成績は STORE/data_all（環境変数 CHIHO_ALL）から作る。
- 月ごとのデータより後の日は、毎日の記録の最後の分（結果入り）で埋める。
使い方：python chiho/an/pipe.py STORE [日付YYYYMMDD]   （環境変数 CHIHO_DATA が無ければ STORE/data を読む）"""
import os, sys, glob, json, time, datetime as dt, numpy as np, pandas as pd
from itertools import combinations
store = sys.argv[1]
os.environ.setdefault('CHIHO_DATA', f'{store}/data')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feat, feat2, feat3, hist_all
from feat import FEATS, KEY, add_cats, corner_pos
from feat2cols import NEW
from feat3 import EXTRA3
from load import _read
from sklearn.ensemble import HistGradientBoostingClassifier

JST = dt.timezone(dt.timedelta(hours=9))
today = sys.argv[2] if len(sys.argv) > 2 else dt.datetime.now(JST).strftime('%Y%m%d')
DATA = os.environ['CHIHO_DATA']
ALL = os.environ.get('CHIHO_ALL', f'{store}/data_all')
BW = ('馬体重', '馬体重増減', '馬体重差')
t0 = time.time()


def log(*a):
    print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True)


def rd(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False) if os.path.exists(path) else None


# 今日の出馬表（朝の分。無ければ最新の分）
dd = f'{DATA}/daily/{today}'
TR = rd(f'{dd}/race_racelist_am.csv.gz'); TH = rd(f'{dd}/race_horselist_am.csv.gz')
if TR is None or TH is None:
    TR = rd(f'{dd}/race_racelist.csv.gz'); TH = rd(f'{dd}/race_horselist.csv.gz')
if TR is None or TH is None or len(TH) == 0:
    log('今日の出馬表が無い', today); sys.exit(0)
TR = TR[TR['競走年月日'] == today].copy(); TH = TH[TH['競走年月日'] == today]
# 朝は馬場・天候がまだ空のことがある：同じ場の今日の分で入っている値、無ければ「良」「晴」で埋める
for c, dflt in (('馬場', '良'), ('天候', '晴')):
    known = TR[TR[c] != ''].groupby('競馬場')[c].agg(lambda s: s.iloc[0])
    TR[c] = [v if v != '' else known.get(p, dflt) for v, p in zip(TR[c], TR['競馬場'])]
if len(TH) == 0:
    log('今日の5場の出馬表が無い', today); sys.exit(0)
# 月ごとのデータより後で、今日より前の日（毎日の記録の最後の分）
RM = _read('race', 'racelist')
PM = _read('race', 'payback')
last_month_day = PM.loc[PM['単勝組番'] != '', '競走年月日'].max()     # 結果（払戻）が入っている最後の日（月ごとのファイルには先の日の出馬表も入っている）
ER, EP, EH = [], [], []
for d in sorted(glob.glob(f'{DATA}/daily/2*')):
    day = os.path.basename(d)
    if not (last_month_day < day < today): continue
    # 5場のレースが無い日の記録は0行のファイル。0行の表をつなぐと、新しい pandas では差・指数の列が数でなくなる（2026-11-15 の朝の失敗）ので足さない
    for xs, x in ((ER, rd(f'{d}/race_racelist.csv.gz')), (EP, rd(f'{d}/race_payback.csv.gz')), (EH, rd(f'{d}/race_horselist.csv.gz'))):
        if x is not None and len(x[x['競走年月日'] == day]): xs.append(x[x['競走年月日'] == day])
cat_or_none = lambda xs: pd.concat(xs, ignore_index=True) if xs else None
extra = {'R': pd.concat(ER + [TR], ignore_index=True), 'P': cat_or_none(EP), 'H': cat_or_none(EH), 'T': TH}
log('今日', today, 'レース', len(TR), '頭', len(TH), '／月ごとのデータの最後', last_month_day, '／足した日', len(EH))

H = add_cats(feat.build(verbose=False, extra=extra)); log('材料1')
H = feat2.add2(H, pd.concat([RM, extra['R']], ignore_index=True)); log('材料2')
USE3 = False
H['五場走数'] = H['走数']          # 5場だけで数えた前の走数（前の所属の直しに使う）
try:
    if not glob.glob(f'{ALL}/race/2*'): raise FileNotFoundError(ALL)
    if json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nar_fix.json'), encoding='utf-8')).get('相手の材料'):
        os.environ['CHIHO_EV'] = '1'      # 検証計画 N6：強さの点数・前走の相手のその後を、全部の場のレースで作る（hist_all.py）
    H = feat3.apply3(H, hist_all.build_hist(ALL, extra, verbose=False)); USE3 = True; log('材料3（全部の場の前の成績）')
except Exception as e:      # 全部の場のデータが使えないときは、B2の材料のまま作る
    log('全部の場の前の成績は使わない：', type(e).__name__, str(e)[:200])

# 脚質の材料（style.py と同じ）
R = pd.concat([RM, extra['R']], ignore_index=True).drop_duplicates(KEY, keep='last')
cc = [f'コーナー通過順{i}' for i in range(1, 9)]
last = R[cc].replace('', np.nan).ffill(axis=1).iloc[:, -1]
lastpos = dict(zip(map(tuple, R[KEY].values), last.map(lambda s: corner_pos(s) if isinstance(s, str) else {})))
H['終角'] = [lastpos.get(tuple(k), {}).get(int(b)) for k, b in zip(H[KEY].values, H['馬番'])]
H['終角'] = pd.to_numeric(H['終角'], errors='coerce'); H['終角率'] = H['終角'] / H['n']
H['先頭'] = (H['初角'] == 1).astype(float).where(H['初角'].notna())
H['先行'] = (H['初角'] <= 3).astype(float).where(H['初角'].notna())
H['上げ'] = H['終角'] - H['着x']
H = H.sort_values(['馬', '日', 'レース番号']).reset_index(drop=True)
g = H.groupby('馬', sort=False)
for c in ['先頭', '先行']:
    H[c + '率5'] = g[c].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
H['終角率1'] = g['終角率'].shift(1); H['上げ1'] = g['上げ'].shift(1)
H['上げ3'] = g['上げ'].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
H['終角率3'] = g['終角率'].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())      # 一覧の脚質（差し・追込）の表示だけに使う（モデルの材料ではない）
H['逃げ型'] = (H['先頭率5'] >= 0.4).astype(int)
H['他の逃げ型'] = H.groupby(KEY)['逃げ型'].transform('sum') - H['逃げ型']
# 出遅れ癖（検証計画 SG1）：ふだん（その前の5走の真ん中）前半分にいる馬が、最初のコーナーで後ろ4分の1にいた回数を、その日より前の5走で数える。2回以上で「出遅れ癖」（ページの印だけ。AIの材料ではない）
_r0 = (pd.to_numeric(H['初角'], errors='coerce') - 1) / (H['n'] - 1).clip(lower=1)
_md = _r0.groupby(H['馬']).transform(lambda s: s.shift(1).rolling(5, min_periods=2).median())
H['出遅れ5'] = ((_r0 >= 0.75) & (_md <= 0.5)).astype(float).groupby(H['馬']).transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum())
H['先頭率5順'] = H.groupby(KEY)['先頭率5'].rank(ascending=False, method='min')
H['過去3角順'] = H.groupby(KEY)['過去3角'].rank(method='min')
mx = H.groupby(KEY)['先頭率5'].transform(lambda s: s.nlargest(2).iloc[-1] if s.notna().sum() >= 2 else np.nan)
top = H.groupby(KEY)['先頭率5'].transform('max')
H['他の最大先頭率'] = np.where(H['先頭率5'] >= top, mx, top)
SF = ['先頭率5', '先行率5', '終角率1', '上げ1', '上げ3', '他の逃げ型', '先頭率5順', '過去3角順', '他の最大先頭率']
log('材料4（脚質）')

NFIX = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nar_fix.json'), encoding='utf-8')) \
    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nar_fix.json')) else {}
SOFT = 'a' in NFIX
if SOFT:
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'jra'))
        import lightgbm, jsoft      # noqa: F401（LightGBM が入っているかをここで確かめる）
    except ImportError as e:
        log('LightGBM が無いので、前のやり方（HGB 乱数0）', e); SOFT = False
# 騎手の格の差（今の騎手の勝率・3着内率 − 前走の騎手の勝率・3着内率。N2）
H = H.sort_values(['馬', '日', 'レース番号']).reset_index(drop=True); _g = H.groupby('馬', sort=False)
H['騎勝率差'] = H['騎勝率'] - _g['騎勝率'].shift(1); H['騎3率差'] = H['騎3率'] - _g['騎3率'].shift(1)
JF = ['騎勝率差', '騎3率差'] if (SOFT and NFIX.get('騎手の格の差')) else []
if SOFT and NFIX.get('騎手の性能'):      # 騎手の性能（N3）：近ごろの調子（60日）、その競馬場での成績（365日）、厩舎との組み合わせ（365日）
    def _roll(H, ent, cols, days):
        D = H.groupby([ent, '日'])[cols].sum().reset_index().sort_values([ent, '日'])
        out = []
        for e, g in D.groupby(ent, sort=False):
            d = g['日'].values.astype('datetime64[D]').astype(np.int64)
            c = np.vstack([np.zeros(len(cols))] + [g[cols].values]).cumsum(axis=0)
            lo = np.searchsorted(d, d - days, side='left'); hi = np.arange(len(d))
            out.append(pd.DataFrame(c[hi] - c[lo], columns=cols).assign(**{ent: e, '日': g['日'].values}))
        return pd.concat(out, ignore_index=True)
    H['騎場'] = H['騎'] + '#' + H['競馬場'].astype(str); H['騎調'] = H['騎'] + '#' + H['調']
    for ent, days, pre in (('騎', 60, '騎近'), ('騎場', 365, '騎場'), ('騎調', 365, '騎調')):
        _S = _roll(H, ent, ['乗', '勝', '3着内'], days)
        _S[pre + '数'] = _S['乗']; _S[pre + '勝率'] = _S['勝'] / _S['乗'].where(_S['乗'] > 0); _S[pre + '3率'] = _S['3着内'] / _S['乗'].where(_S['乗'] > 0)
        H = H.merge(_S[[ent, '日', pre + '数', pre + '勝率', pre + '3率']], on=[ent, '日'], how='left'); JF += [pre + '数', pre + '勝率', pre + '3率']
    log('騎手の性能の材料', len(JF))

Y = int(today[:4])
ADDF = []      # 検証計画 N6：相手の材料（強さの点数 E・前走の相手のその後 V）。順を学ぶモデルが使う（「HGBにも」が付いていれば、HGBの3着内と着差のモデルにも）
_AIT = NFIX.get('相手の材料') or {}
if _AIT and 'E馬' in H:
    import jk_elo
    H, ADDF = jk_elo.add_elo_rel(H, KEY, ['E馬', 'E騎'])
    ADDF += ['後数1', '後着率1', '後3率1', '後指数差1', '後数3', '後着率3', '後3率3', '後指数差3']
    log('相手の材料', len(ADDF), '今日の馬で点数のある割合', round(float(H.loc[H['予測'], 'E馬'].notna().mean()), 3))
# ローテーションと馬場の得手不得手（検証計画 RT1。2026-12-10 のはっさくさん「出走のローテーション、好走したときの馬場状態など考慮できるところは多いんじゃない?」から）。
# その馬の、その日より前の5場の走りだけで数える。順を学ぶモデル（jsoft）にだけ足す（HGB の3着内と型の f は今の材料のまま）。今日の馬場は朝は分からないので良の側。
RTF = []
if SOFT and (NFIX.get('ローテと馬場') or os.environ.get('CHIHO_RT1') == '1'):
    H = H.reset_index(drop=True)
    _D = H[['馬', '日', 'レース番号', '馬場', '着率', '間隔', '予測']].copy(); _D['_r'] = pd.to_numeric(_D['レース番号'], errors='coerce')
    _D = _D.sort_values(['馬', '日', '_r'], kind='mergesort'); _gm = _D.groupby('馬', sort=False)
    _D['間隔2'] = _gm['間隔'].shift(1)
    _blk = (_D['間隔'].isna() | (_D['間隔'] >= 60)).astype(int).groupby(_D['馬']).cumsum()
    _D['叩き戦目'] = (_D.groupby([_D['馬'], _blk]).cumcount() + 1).clip(upper=5).astype(float)      # 60日以上あいた後の何戦目か（1＝休み明け初戦・初出走）
    _done = (~_D['予測'].astype(bool)) & _D['着率'].notna(); _rr = _D['着率'].where(_done, 0.0).astype(float)
    for _nm, _m in (('重', _D['馬場'].isin(['重', '不良']) & _done), ('良', _D['馬場'].isin(['良', '稍重']) & _done)):
        _c = _m.astype(float); _s = _rr * _c
        _ce = _c.groupby(_D['馬']).cumsum() - _c; _se = _s.groupby(_D['馬']).cumsum() - _s
        _D[_nm + '走'] = _ce; _D[_nm + '着率'] = (_se / _ce).where(_ce > 0)
    _D['道悪差'] = _D['重着率'] - _D['良着率']
    for _c in ('間隔2', '叩き戦目', '重走', '良走', '重着率', '良着率', '道悪差'): H[_c] = _D[_c].reindex(H.index)
    _wet = H['馬場'].isin(['重', '不良']).values
    H['同馬場走'] = np.where(_wet, H['重走'], H['良走']); H['同馬場着率'] = np.where(_wet, H['重着率'], H['良着率'])
    RTF = ['間隔2', '叩き戦目', '重走', '良走', '重着率', '良着率', '道悪差', '同馬場走', '同馬場着率']
    log('ローテと馬場の材料（RT1）', {c: round(float(H.loc[H['予測'], c].notna().mean()), 3) for c in RTF})
TRN = H[(H['年'] >= 2017) & (H['年'] <= Y - 1) & ~H['予測']]
TE = H[H['予測']].copy()
FE3 = [c for c in FEATS + NEW + (EXTRA3 if USE3 else []) if c not in BW] + JF
if SOFT and NFIX.get('展開の材料'):      # 展開の材料（脚質の予想の材料 SF）を3着内・1着のモデルにも入れる（N4）
    FE3 += [c for c in SF if c not in FE3]
FES = [c for c in FEATS + SF if c not in BW]
FE3P = FE3 + ADDF      # 順を学ぶモデルの材料
if _AIT.get('HGBにも'): FE3 = FE3P
FE3P0 = list(FE3P)      # 型の f は今の材料のまま（★ などのしきいを変えないため。RT1）
FE3P = FE3P + RTF       # 順を学ぶモデルにだけ、ローテーションと馬場の材料を足す（RT1。RTF が空なら今のまま）
BIG = dict(max_leaf_nodes=63, min_samples_leaf=200, learning_rate=0.05, max_iter=2000, l2_regularization=1.0, n_iter_no_change=30)
SMALL = dict(max_leaf_nodes=15, min_samples_leaf=1500, learning_rate=0.05, max_iter=500)
# 地方の全部の場（14場）で週1回学んだモデル（検証計画 LD2・NN1・LD3b・NN2）。使えるときは、3着内・順・着差のモデルを毎朝学ぶ代わりに、それで見込みを出す（値は nar_fix.json の「全部の場で学ぶ」の物に替える）。
# 形は「使う形」の順に試す（昔＝2006〜2016年のレースも学ぶ、NN＝ニューラルネット入り、木＝木だけ）。どれも使えないときは、その場のまとまりだけで毎朝学ぶ形に戻る
_zen = None; _ZN = NFIX.get('全部の場で学ぶ') or {}
if SOFT and _ZN.get('値') and (_ZN.get('使う') or os.environ.get('CHIHO_ZEN') == '1') and os.environ.get('CHIHO_ZEN') != '0':
    try:
        import zen
        _mp = os.environ.get('CHIHO_MODEL') or '/tmp/zen_model'
        if not zen.where(_mp, 'ki'): zen.fetch(os.environ.get('CHIHO_STORE') or store, _mp)
        _v0 = '値' if TE['競馬場'].astype(str).str.strip().isin(['盛岡', '水沢', '園田', '姫路', '笠松']).all() or not _ZN.get('値（外の場）') else '値（外の場）'
        for _kt in (os.environ['CHIHO_KATA'].split(',') if os.environ.get('CHIHO_KATA') else _ZN.get('使う形') or ['NN', '木']):
            _vk = {'木': ''}.get(_kt, _kt + '・') + _v0; _fm = {'木': {'順': 'ki', 'NN': None}, 'NN': {'順': 'ki', 'NN': 'nn'}}.get(_kt) or (_ZN.get('形') or {}).get(_vk)
            if not _ZN.get(_vk) or not _fm: continue
            try: _zen, _zm0 = zen.predict(_mp, TE, today, _fm, f"{os.environ.get('CHIHO_STORE') or store}/jra/data", dict(roots=[ALL], card=dict(R=TR, H=TH)))
            except Exception as _e: log('この形は使えない（次の形を試す）', _vk, repr(_e)[:300]); continue
            NFIX = {**NFIX, **_ZN[_vk]}; log('全部の場で学んだモデルを使う', _zm0, '／直しは', _vk); break
        if _zen is None: raise RuntimeError('使える形が無い')
    except Exception as _e:
        _zen = None; log('全部の場で学んだモデルは使えない（今の形で作る）', repr(_e)[:300])
for tgt, col, FE, P, rows, seeds in (((('3着内', 'p3', FE3, BIG, TRN, (0, 1, 2) if SOFT else (0,)),) if _zen is None else ()) + ((('勝', 'p1', FE3, BIG, TRN, (0,)),) if not SOFT else ()) +
                                     (('先頭', 'p先頭', FES, SMALL, TRN[TRN['初角'].notna()], (0,)), ('先行', 'p先行', FES, SMALL, TRN[TRN['初角'].notna()], (0,)))):
    FE = [c for c in FE if rows[c].nunique(dropna=True) >= 2]
    cat = [FE.index(c) for c in ['場c', '馬場c', '天候c', '性c'] if c in FE]
    ps = []
    for sd in seeds:
        m = HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.1, random_state=sd, categorical_features=cat, **P)
        m.fit(rows[FE], rows[tgt]); ps.append(m.predict_proba(TE[FE])[:, 1]); log('モデル', tgt, '乱数', sd, '回数', m.n_iter_)
    TE[col] = np.mean(ps, axis=0)
if _zen is not None:
    for _c, _v in _zen.items(): TE[_c] = _v
if SOFT and _zen is None:      # 1着と3着内：レースの中で1〜3着の順を学ぶ（jsoft.py）
    F = [c for c in FE3P if TRN[c].nunique(dropna=True) >= 2]
    A = TRN.assign(年月日=TRN['競走年月日'], 場=TRN['競馬場'], R=TRN['レース番号'], 着=pd.to_numeric(TRN['着'], errors='coerce'))
    B = TE.assign(年月日=TE['競走年月日'], 場=TE['競馬場'], R=TE['レース番号'])
    TE['p1'], TE['p3順'] = jsoft.predict(jsoft.fit(A, F, ['場c', '馬場c', '天候c', '性c'], wt=tuple(NFIX['重み']), params=NFIX['木'], log=log), B, F)
    del A, B
    if NFIX.get('着差のモデル'):      # 着差を学ぶモデル（検証計画 N5 の mg）：勝ち馬との着差（秒、1000mあたり）の見込み。小さいほど良い
        import jk_rel
        F = [c for c in FE3 if TRN[c].nunique(dropna=True) >= 2]      # 着差のモデルの材料（HGBと同じ）
        TE['mg'] = jk_rel.margin_fit_predict(TRN, TE, F, [F.index(c) for c in ['場c', '馬場c', '天候c', '性c'] if c in F], BIG); log('モデル 着差', '見込みの着差の平均', round(float(TE['mg'].mean()), 3))

# レースの中で足し合わせをそろえる（3着内は合計3、1着は合計1）
TE['p3'] = (TE['p3'] * np.minimum(3, TE['n']) / TE.groupby(KEY)['p3'].transform('sum')).clip(upper=0.97)
if SOFT:      # 1着 ∝ 順を学ぶモデルの1着^a × HGBの3着内^b、3着内 ∝ 順を学ぶモデルの3着内（5場で初めて走る馬だけHGB）^c
    _gk = [TE[k] for k in KEY]
    _MG = (NFIX.get('着差のモデル') or {}) if 'mg' in TE else {}
    _mm = (TE['mg'] - TE['mg'].groupby(_gk).transform('mean')) if _MG else 0.0      # 見込みの着差−レースの平均
    _s = NFIX['a'] * np.log(TE['p1'].clip(1e-6)) + NFIX['b'] * np.log(TE['p3'].clip(1e-6)) - _MG.get('e', 0.0) * _mm; _nn = (NFIX.get('NN') or {}) if 'nn1' in TE else {}
    if _nn: _s = _s + _nn['g'] * np.log(TE['nn1'].clip(1e-6))      # ニューラルネットの1着（検証計画 NN1）
    _na = (NFIX.get('名前のNN') or {}) if 'na1' in TE else {}
    if _na: _s = _s + _na['g'] * np.log(TE['na1'].clip(1e-6))      # 名前も覚えるニューラルネット（検証計画 NN3）
    _sq = (NFIX.get('走りのNN') or {}) if 'sq1' in TE else {}
    if _sq: _s = _s + _sq['g'] * np.log(TE['sq1'].clip(1e-6))      # 過去の走りを1つずつ読むニューラルネット（検証計画 SQ1）
    _s = _s - _s.groupby(_gk).transform('max')
    TE['p1'] = np.exp(_s); TE['p1'] = TE['p1'] / TE['p1'].groupby(_gk).transform('sum')
    _q = (TE['p3順'] * np.minimum(3, TE['n']) / TE['p3順'].groupby(_gk).transform('sum')).clip(1e-4, 0.97)
    _b = pd.Series(np.where((TE['五場走数'] == 0) & (not NFIX.get('初めての馬も順')), TE['p3'], _q), index=TE.index); _b = (_b * np.minimum(3, TE['n']) / _b.groupby(_gk).transform('sum')).clip(1e-4, 0.97)
    _e = _b ** NFIX['c'] * np.exp(-_MG.get('f', 0.0) * _mm)
    for _c, _d in (('nn3', _nn), ('na3', _na), ('sq3', _sq)):      # ニューラルネットの3着内
        if _d: _q = (TE[_c] * np.minimum(3, TE['n']) / TE[_c].groupby(_gk).transform('sum')).clip(1e-4, 0.97); _q = (_q * np.minimum(3, TE['n']) / _q.groupby(_gk).transform('sum')).clip(1e-4, 0.97); _e = _e * _q ** _d['k']
    TE['p3'] = (_e * np.minimum(3, TE['n']) / _e.groupby(_gk).transform('sum')).clip(1e-4, 0.97)
    # 枠の付け直し（検証計画 W1）：場×枠の群（内1〜2枠・中3〜6枠・外7〜8枠）ごとの値を1着の見込みに掛けて、足して1に直す。3着内は直さない。5場のほかの場は1のまま
    _wf = NFIX.get('枠の付け直し', {}).get('1着')
    if _wf:
        _wk = pd.to_numeric(TE['枠番'], errors='coerce')
        _wg = np.where(_wk <= 2, '内（1〜2枠）', np.where(_wk <= 6, '中（3〜6枠）', '外（7〜8枠）'))
        _m = pd.Series(TE['競馬場'].astype(str).values + '・' + _wg, index=TE.index).map(_wf).fillna(1.0)
        _m[_wk.isna()] = 1.0
        TE['p1'] = TE['p1'] * _m; TE['p1'] = TE['p1'] / TE['p1'].groupby(_gk).transform('sum')
        log('枠の付け直し（1着）', '値を掛けた馬', int((_m != 1.0).sum()), '／', len(TE))
    _qf = NFIX.get('偏りの直し')
    if _qf:      # 見込みの偏りの直し（検証計画 NQ1）：齢・間隔・前走の着順・クラスの上がり下がり・距離の変更・5場での走数・前走が5場の外か、の区分ごとの値を1着の見込みに掛ける
        import jk_q1
        _old = TE['p1'].copy(); TE['p1'] = jk_q1.apply(TE['p1'], TE, _qf['値'], _gk, 'nar')
        log('偏りの直し', '1着の見込みの動き 平均', round(float((TE['p1'] - _old).abs().mean()) * 100, 2), 'ポイント・最大', round(float((TE['p1'] - _old).abs().max()) * 100, 1))
    _bwf = NFIX.get('体の大きさの直し') or {}
    if _bwf.get('値') and (_bwf.get('使う') or os.environ.get('CHIHO_BW1') == '1'):
        # 体の大きさの直し（検証計画 KS4・KS5）：前の5場のレースの馬体重と、今回の斤量÷その馬体重の区分ごとの値を1着の見込みに掛けて、足して1に直す（朝のAIは馬体重を材料にしていないため）
        _hs = H.sort_values(['馬', '日', 'レース番号'])
        _pw = pd.to_numeric(_hs['馬体重'], errors='coerce').groupby(_hs['馬']).shift(1).reindex(TE.index).to_numpy()
        _pr = pd.to_numeric(TE['負担重量'], errors='coerce').to_numpy() / _pw
        _lw = np.select([np.isnan(_pw), _pw < 420, _pw < 450, _pw < 480, _pw < 510], ['無い', '〜420', '420〜450', '450〜480', '480〜510'], '510〜')
        _lr = np.select([np.isnan(_pr), _pr < 0.11, _pr < 0.12, _pr < 0.13], ['無い', '〜0.11', '0.11〜0.12', '0.12〜0.13'], '0.13〜')
        _v = _bwf['値']; _k = np.array([_v.get('体重・' + a, 0.0) + _v.get('斤量比・' + b, 0.0) for a, b in zip(_lw, _lr)])
        _old = TE['p1'].copy(); TE['p1'] = TE['p1'] * np.exp(_k); TE['p1'] = TE['p1'] / TE['p1'].groupby(_gk).transform('sum')
        log('体の大きさの直し', '前の馬体重がある馬', int((~np.isnan(_pw)).sum()), '／', len(TE), '1着の見込みの動き 平均', round(float((TE['p1'] - _old).abs().mean()) * 100, 2), 'ポイント・最大', round(float((TE['p1'] - _old).abs().max()) * 100, 1))
# 前の所属による直し（origin_fix.py で2021〜2025年から決めた値。全部の場の前の成績があるときだけ）
H = H.sort_values(['馬', '日', 'レース番号'])
first = np.select([(H['五場走数'] == 0) & (H['全走'] == 0), (H['五場走数'] == 0) & (H['初データ'] == 1) & (H['芝走'] > 0),
                   (H['五場走数'] == 0) & (H['初データ'] == 1), (H['五場走数'] == 0) & (H['初データ'] == 0)], ['デビュー', '中央', '外（芝なし）', 'ほかの地方'], '')
H['来かた'] = pd.Series(first, index=H.index).replace('', np.nan); H['来かた'] = H.groupby('馬')['来かた'].transform(lambda s: s.ffill())
H['戦目'] = H['五場走数'] + 1
H['組'] = np.where(H['来かた'].notna() & (H['戦目'] <= 3), H['来かた'].astype(str) + H['戦目'].astype(int).astype(str), '')
TE = TE.drop(columns=[c for c in ('組', '来かた', '戦目') if c in TE]).merge(H.loc[H['予測'], KEY + ['馬番', '組', '来かた', '戦目']], on=KEY + ['馬番'], how='left')
if USE3:
    _ofv = (NFIX.get('来かたの直し') if _zen is not None else None) or json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'origin_fix.json'), encoding='utf-8'))
    fix = _ofv['掛ける値']
    TE['p3'] = TE['p3'] * TE['組'].map(fix).fillna(1.0)
    TE['p3'] = (TE['p3'] * np.minimum(3, TE['n']) / TE.groupby(KEY)['p3'].transform('sum')).clip(upper=0.97)
# 来た場（南関東の4場）ごとの直し（検証計画 TN2。値は2021〜2026年で決めた）：5場での1戦目で、ほかの地方から来た馬の前の場ごとに、1着・3着内の見込みに掛ける
if USE3:
    _v1, _v3 = _ofv.get('1着の掛ける値（来た場）', {}), _ofv.get('3着内の掛ける値（来た場）', {})
    if (_v1 or _v3) and '前場' in TE:
        _first = ((TE['来かた'] == 'ほかの地方') & (TE['戦目'] == 1)).values; _fr = TE['前場'].astype(str)
        TE['p1'] = TE['p1'] * np.where(_first, _fr.map(_v1).fillna(1.0), 1.0)
        _k3 = np.where(_first, _fr.map(_v3).fillna(1.0), 1.0); TE['p3'] = TE['p3'] * _k3
        _rc = pd.Series(_k3 != 1.0, index=TE.index).groupby([TE[k] for k in KEY]).transform('any').values      # 直した馬のいるレースだけ足し直す（ほかのレースは表示を変えない）
        TE['p3'] = np.where(_rc, (TE['p3'] * np.minimum(3, TE['n']) / TE.groupby(KEY)['p3'].transform('sum')).clip(upper=0.97), TE['p3'])
        log('来た場ごとの直し', {v: int(((_fr == v).values & _first).sum()) for v in sorted(set(_v1) | set(_v3))}, '頭')
# 3着内の帯の直し（検証計画 KN2。値は2021〜2026年で決めた）：3着内の見込みに帯ごとの値を掛けて、レースの中で足して min(3,頭数) に直す（10%未満を下げ、20〜60%を少し上げる）
_bf3 = NFIX.get('3着内の帯の直し') or {}
if _bf3.get('値') and (_bf3.get('使う') or os.environ.get('CHIHO_KN2') == '1'):
    _b3 = np.clip(np.searchsorted(_bf3['帯'], TE['p3'].values, side='right') - 1, 0, len(_bf3['値']) - 1)
    _old3 = TE['p3'].copy(); TE['p3'] = TE['p3'] * np.asarray(_bf3['値'])[_b3]
    TE['p3'] = (TE['p3'] * np.minimum(3, TE['n']) / TE.groupby(KEY)['p3'].transform('sum')).clip(1e-4, 0.97)
    log('3着内の帯の直し', '3着内の見込みの動き 平均', round(float((TE['p3'] - _old3).abs().mean()) * 100, 2), 'ポイント・最大', round(float((TE['p3'] - _old3).abs().max()) * 100, 1))
# 騎手のずれの直し（検証計画 KZ5 の (イ)）：騎手×地域ごとの、その日より前の365日の「来た数÷見込みの和」のずれを、帯の直しのあとの3着内に掛ける（1着は変えない）。直す前の見込みは一覧に p3前 で残す
_jzf = NFIX.get('騎手のずれの直し') or {}
if _jzf and (_jzf.get('使う') or os.environ.get('CHIHO_KZ5') == '1'):
    _p3b = TE['p3'].copy()
    try:
        import kishu_zure
        _jt, _jm = kishu_zure.theta(store, H, today, int(_jzf.get('日数', 365)), float(_jzf.get('足す数', 50)), _jzf.get('元表', 'kishu_zure_base.csv.gz'))
        _jk = kishu_zure.jkey(TE['騎'], TE['競馬場']).map(_jt).fillna(0.0).astype(float)
        _q3 = _p3b.clip(1e-4, 0.97); _q3 = 1 / (1 + np.exp(-(np.log(_q3 / (1 - _q3)) + _jk)))
        for _ in range(8): _q3 = (_q3 * np.minimum(3, TE['n']) / _q3.groupby([TE[k] for k in KEY]).transform('sum')).clip(1e-4, 0.97)
        if not np.isfinite(_q3).all(): raise ValueError('数でない見込みが出た')
        TE['p3前'] = _p3b; TE['騎直'] = _jk; TE['p3'] = _q3
        log('騎手のずれの直し', _jm, '／今日の騎手で値のある馬', int((_jk != 0).sum()), '／', len(TE), '頭・3着内の見込みの動き 平均', round(float((TE['p3'] - _p3b).abs().mean()) * 100, 2), 'ポイント・最大', round(float((TE['p3'] - _p3b).abs().max()) * 100, 1))
    except Exception as _e:
        TE['p3'] = _p3b; TE = TE.drop(columns=[c for c in ('p3前', '騎直') if c in TE]); log('騎手のずれの直し', 'できなかった（直さずに続ける）', repr(_e)[:200])
# 能力検査の直し（検証計画 AB1・AB2）：盛岡・水沢で「能検のあとの最初のレース」の馬の1着の見込みに exp(値・材料) を掛けて足して1に直す。3着内は変えない。能検の中身はページの印に使う
TE['能検'] = None
_abf = NFIX.get('能検の直し') or {}
if _abf.get('値'):
    try:
        import abl_feat
        _X, _inf, _msg = abl_feat.build(TE, H, store, today, _abf)
        _k = _X[abl_feat.XCOLS].to_numpy() @ np.asarray(_abf['値'], dtype=float)
        _old = TE['p1'].copy(); TE['p1'] = TE['p1'] * np.exp(_k); TE['p1'] = TE['p1'] / TE.groupby(KEY)['p1'].transform('sum')
        TE['能検'] = _inf
        log('能検の直し', _msg, '1着の見込みの動き 最大', round(float((TE['p1'] - _old).abs().max()) * 100, 1), 'ポイント')
    except Exception as _e:
        log('能検の直し', 'できなかった', repr(_e)[:200])
TAG = {'中央': '中央から初戦', 'ほかの地方': 'ほかの地方から初戦', '外（芝なし）': '中央から初戦', 'デビュー': '初出走'}      # 外（芝なし）＝芝を走らずに外から来た馬。1/2 に中央の成績とつないだら、全部が中央を走っていた（検証計画 CJ1。それまでは「転入初戦」と出していた）
TE['印'] = [TAG.get(k, '') if (isinstance(k, str) and s == 1) else '' for k, s in zip(TE['来かた'], TE['戦目'])]
TE['p1'] = TE['p1'] / TE.groupby(KEY)['p1'].transform('sum')
TE['型'] = ''
_zf = (NFIX.get('市場のずれ') or (NFIX.get('市場のずれ（試し）') if os.environ.get('PICKS_DIR') else None)) if SOFT else None      # 「試し」の値は nk_pipetmr.py のときだけ
if _zf:      # 市場のずれの型（検証計画 ZN1）：人気の順×頭数ごとの1着率を市場の見込みの代わりにして、その対数を出発点に、今の材料で勝ち馬を当てる形で f を学ぶ。評価（1着・3着内）は変えない
    import jz1
    ZT = TRN.copy(); ZT['年月日'] = ZT['競走年月日']; ZT['場'] = ZT['競馬場']; ZT['R'] = ZT['レース番号']; ZT['着'] = pd.to_numeric(ZT['着'], errors='coerce'); ZT['人気'] = pd.to_numeric(ZT['人気'], errors='coerce')
    ZT = ZT[(ZT['n'] >= 5) & ZT['人気'].groupby([ZT[k] for k in KEY]).transform(lambda s: s.notna().all()) & (ZT.groupby(KEY)['勝'].transform('sum') >= 1)].copy()
    jz1.nar_prior(ZT, [], KEY)
    FZ = [c for c in FE3P0 if ZT[c].nunique(dropna=True) >= 2]
    _zm = jz1.fit_resid(ZT, FZ, ['場c', '馬場c', '天候c', '性c'], log=log); TE['f'] = jz1.predict(_zm, TE, FZ); del ZT
    TE['型'] = np.where(TE['f'] >= _zf['かなりのしきい'], '市場よりかなり来やすい型', np.where(TE['f'] >= _zf['上のしきい'], '市場より来やすい型', np.where(TE['f'] <= _zf['下のしきい'], '市場より来にくい型', '')))
    try:      # 型の理由（2026-12-02 のはっさくさんの「来にくい来やすいの理由つけてくれると分かりやすいかな」）：f の材料ごとの寄与を、まとまりごとに足して型の向きに効いた2つ
        import nk_reason
        TE['理由'] = nk_reason.reasons(jz1.contrib(_zm, TE, FZ), FZ, TE['型'].values)
        log('型の理由', {k: int(v) for k, v in pd.Series([x for x in TE['理由'] if x]).str.split('、').explode().value_counts().head(6).items()})
    except Exception as _e:
        TE['理由'] = ''; log('型の理由', '出せなかった', repr(_e)[:200])
    log('市場のずれ', 'f の標準偏差', round(float(TE['f'].std()), 4), {k: round(float((TE['型'] == k).mean()) * 100, 1) for k in ('市場よりかなり来やすい型', '市場より来やすい型', '市場より来にくい型')})
# 乗り替わりの区分（検証計画 JN2・JN4。数えるだけで、見込みには使わない）：今の騎手の騎勝率 − 前走の騎手の騎勝率（前走の騎手のいちばん新しい値。今日乗る騎手なら今日の値）
try:
    _hk = H.dropna(subset=['騎勝率']).sort_values(['日', 'レース番号']).groupby('騎')['騎勝率'].last()
    _d = pd.to_numeric(TE['騎勝率'], errors='coerce') - TE['前騎'].map(_hk)
    _c = np.select([TE['乗替'] == 0, _d >= 0.08, _d >= 0.03, _d > -0.03, _d > -0.08, _d <= -0.08], ['同じ騎手', '大きく格上げ', '格上げ', '同じくらい', '格下げ', '大きく格下げ'], '無')
    TE['乗替区分'] = np.where(TE['乗替'].isna() | ((TE['乗替'] == 1) & _d.isna()), '無', _c)
    log('乗り替わりの区分', TE['乗替区分'].value_counts().to_dict())
except Exception as e:
    TE['乗替区分'] = ''; log('乗り替わりの区分を作れなかった', repr(e)[:200])
TE['逃げ順'] = TE.groupby(KEY)['p先頭'].rank(ascending=False, method='first')
TE['脚質'] = np.where((TE['逃げ順'] == 1) & (TE['p先頭'] >= 0.3), '逃げ', np.where(TE['p先行'] >= 0.5, '先行',
              np.where((TE['p先行'] >= 0.25) | (TE['終角率3'] <= 0.6), '差し', np.where(TE['終角率3'].notna(), '追込', ''))))
# 差し＝前に行く見込みが2.5割以上か、前の3走の4角の位置（頭数で割る）が前から6割以内。追込＝それより後ろ。空欄＝前の走りの記録が無く、前に行く見込みも低い
TE['順位'] = TE.groupby(KEY)['p3'].rank(ascending=False, method='first').astype(int)
# 勝ちきり度＝1着の見込み÷3着内の見込み（3着内に来たとき1着になる割合の見込み。kachikiri.py で合い方を確かめた）
TE['勝ちきり度'] = TE['p1'] / TE['p3']
# 連対（2着内）の見込み：1着の見込みからハービル（その馬が1着、またはほかの馬が1着のあとで2着）、rentai_calib.json で直す（検証計画 R1）
def _calf(nm):      # 直しの表。全部の場で学んだモデルの時は、それ用の物（名前に _zen が付く）があれば使う
    d = os.path.dirname(os.path.abspath(__file__)); z = os.path.join(d, nm.replace('.json', (NFIX.get('表') or ('_zen_nn' if NFIX.get('NN') else '_zen')) + '.json'))
    return z if _zen is not None and os.path.exists(z) else os.path.join(d, nm)


_rc = _calf('rentai_calib.json')
_r = TE['p1'] / (1 - TE['p1']).clip(lower=1e-9)
TE['p2'] = (TE['p1'] + TE['p1'] * (_r.groupby([TE[k] for k in KEY]).transform('sum') - _r)).clip(1e-4, 0.999)
if os.path.exists(_rc):
    _RC = json.load(open(_rc, encoding='utf-8')); TE['p2'] = np.interp(TE['p2'], _RC['見込み'], _RC['直した見込み'])
# 1着 ≤ 連対 ≤ 3着内 にそろえる（検証計画 PM1。3着内は別の直し方で出すので、強い馬でまれに3着内が連対より下になる。足りない3着内を足し、足した分は同じレースのほかの馬から割合で引く）
TE['p2'] = np.maximum(TE['p2'], TE['p1'])
_up = (TE['p2'] > TE['p3']).values
if _up.any():
    _g = [TE[k] for k in KEY]; _new = np.minimum(np.maximum(TE['p3'], TE['p2']), 0.97)
    _add = (_new - TE['p3']).groupby(_g).transform('sum'); _rest = TE['p3'].where(~_up, 0.0).groupby(_g).transform('sum')
    TE['p3'] = np.where(_up, _new, (TE['p3'] * (1 - _add / _rest.clip(lower=1e-9))).clip(1e-4, 0.97))
    TE['p2'] = np.minimum(TE['p2'], TE['p3'])
    TE['順位'] = TE.groupby(KEY)['p3'].rank(ascending=False, method='first').astype(int); TE['勝ちきり度'] = TE['p1'] / TE['p3']
    log('1着≤連対≤3着内にそろえた馬', int(_up.sum()))
TE['向き'] = np.where(TE['勝ちきり度'] >= 0.5, '頭向き', np.where(TE['勝ちきり度'] <= 0.2, 'ヒモ向き', ''))
# 馬連の組の見込み（pair2.py の B：1着は1着の見込み、2着は3着内の見込みで割り振る。pair_calib.json で直す）
CAL = json.load(open(_calf('pair_calib.json'), encoding='utf-8'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'jra'))
import jk_wide
_wp = _calf('wide_calib.json')
WCAL = json.load(open(_wp, encoding='utf-8')) if os.path.exists(_wp) else None
GX, GY = np.array(CAL['見込み']), np.array(CAL['直した見込み'])


def top_pairs(g, m=3):
    nums = g['馬番'].astype(int).values; p1 = g['p1'].values / g['p1'].sum(); p3 = g['p3'].values / g['p3'].sum()
    if len(nums) < 3: return []
    P = {(i, j): p1[i] * p3[j] / (1 - p3[i]) + p1[j] * p3[i] / (1 - p3[j]) for i, j in combinations(range(len(nums)), 2)}
    z = sum(P.values())
    return [('-'.join(str(v) for v in sorted((nums[i], nums[j]))), float(np.interp(P[(i, j)] / z, GX, GY))) for i, j in sorted(P, key=P.get, reverse=True)[:m]]


RT = TR.drop_duplicates(KEY).set_index(KEY)
wd = '月火水木金土日'[dt.datetime.strptime(today, '%Y%m%d').weekday()]
out = {'日付': today, '作った時刻': dt.datetime.now(JST).strftime('%Y-%m-%d %H:%M'), '材料': 'B3（全部の場の前の成績あり）' if USE3 else 'B2', **({'学び': f'全部の場（{_zm0}）', '表': NFIX.get('表') or ('_zen_nn' if NFIX.get('NN') else '_zen')} if _zen is not None else {'学び': 'その場のまとまりだけ'}), 'レース': []}
lines = [f'地方競馬 来そうな馬（{int(today[4:6])}月{int(today[6:])}日・{wd}）',
         '数字は3着内に来る見込み（かっこは2着内＝連対と1着の見込み）。人気・オッズは見ていない。朝の出馬表で計算（馬体重は入れていない）。',
         '頭向き＝3着内に来れば半分以上は1着の見込み、ヒモ向き＝来ても2・3着が多い見込み。',
         *(['市場より来やすい型・かなり来やすい型・来にくい型＝朝の材料だけで見た「人気とのずれ」の型（上位1割・上位5%・下位1割）。これまで（2021〜2026年）、同じ人気の順の馬にくらべて、来やすい型は1.3倍ほど1着に来て、'
            '来にくい型は0.35倍ほどだった。単勝の戻りは来やすい型で9割前後・来にくい型で3割弱で、買えば得という印ではない（来にくい型を買う前にもう一度考える目印）。'] if _zf else []),
         'ワイド＝2頭とも3着内に来る見込みの高い組（2021〜2023年で合わせ、2024〜2026年で確かめた）。1位から流すときの的中の目安：相手1点で約41%、2点で約58%、3点で約66%、4点で約70%（1位の3着内が70%以上なら 49%・67%・75%・79%）。',
         '馬連＝1・2着に来る見込みの高い組（見込みは2021〜2023年で合わせ、2024〜2026年で確かめた。30%を超える組は高めに出る：実際は見込みより2〜7ポイント低い）。',
         '馬連の相手を2位と3位で迷ったら、連対の数字が高い方（当たりが少し増える。回収率はほぼ同じで、買えば得という意味ではない。検証計画 B2）。',
         '「中央から初戦」などの印は、5場で初めて走る馬（前の成績が少なく、見込みがぶれやすい）。',
         '脚質＝逃げ（先頭に立つ見込みがレースで一番で3割以上）・先行（最初の角で3番手以内の見込みが5割以上）・差し（その見込みが2.5割以上か、前の3走の4角の位置が前から6割以内）・追込（それより後ろ）。', '']
order = {'盛岡': 0, '水沢': 1, '園田': 2, '姫路': 3, '笠松': 4}
for (place, ymd, rno), g in sorted(TE.groupby(KEY), key=lambda kv: (order.get(kv[0][0], 9), int(kv[0][2]))):
    info = RT.loc[(place, ymd, rno)] if (place, ymd, rno) in RT.index else {}
    hhmm = str(info.get('発走時刻', '')).zfill(4) if len(info) else ''
    post = f'{hhmm[:2]}:{hhmm[2:]}' if hhmm.strip('0') else ''
    head = f"{place} {int(rno)}R {post} {info.get('距離', '')}m {len(g)}頭"
    g = g.sort_values('順位')
    # 指数＝AIの評価を1つの数に：50＝このレースの平均の馬（1着の見込みが1÷頭数）、10上がるごとに1着の見込みが2倍
    _ix = lambda p: int(round(min(100.0, max(0.0, 50 + 10 / np.log(2) * np.log(max(float(p), 1e-4) * len(g))))))
    # タイムの指数（過去3走の平均と最高。その場・距離・馬場の勝ち馬の基準より1000mあたり何秒速いか）。ページで見やすい数に直す
    _tv = lambda r, c: None if c not in r or pd.isna(r[c]) else round(float(r[c]), 2)
    hs = [dict(p1=round(float(r['p1']), 5), **({'f': round(float(r['f']), 4)} if 'f' in r and r['f'] == r['f'] else {}), 型=r['型'], **({'理由': r['理由']} if r['型'] and isinstance(r.get('理由'), str) and r.get('理由') else {}), 馬番=int(r['馬番']), 馬名=r['馬名'], 指数=_ix(r['p1']), タイム平均=_tv(r, '指数平均3'), タイム最高=_tv(r, '指数最高3'), 三着内=round(float(r['p3']) * 100), 連対=round(float(r['p2']) * 100), 一着=round(float(r['p1']) * 100), 脚質=r['脚質'], 印=r['印'], 向き=r['向き'],
               逃げ見込み=round(float(r['p先頭']) * 100), 先行見込み=round(float(r['p先行']) * 100), 乗替区分=str(r['乗替区分']), **({'出遅れ癖': True} if r.get('出遅れ5', 0) >= 2 else {}), **({'能検': r['能検']} if isinstance(r.get('能検'), dict) else {}), 来た場=(r.get('前場') if (r['印'] == 'ほかの地方から初戦' and isinstance(r.get('前場'), str)) else '')) for _, r in g.iterrows()]
    if '騎直' in g:      # 騎手のずれの直し（KZ5）を掛けた日：直す前の3着内と、掛けた値を残す（次の日からのずれは直す前の見込みで数える）
        for _h, _a, _b in zip(hs, g['p3前'], g['騎直']): _h['p3前'] = round(float(_a), 4); _h['騎直'] = round(float(_b), 4)
    tp = top_pairs(g)
    _w1 = NFIX.get('ワイドの3着内の直し') or {}
    if WCAL and (_w1.get('使う') or os.environ.get('CHIHO_WP1') == '1'):      # 3着内の見込みも使う（検証計画 WP1）
        wp = jk_wide.top_wide2(g['馬番'].astype(int).values, g['p1'].values, g['p3'].values, WCAL, _w1['係数'])
    else:
        wp = jk_wide.top_wide(g['馬番'].astype(int).values, g['p1'].values, WCAL) if WCAL else []      # ワイドの組の見込み（検証計画 WD3）
    out['レース'].append(dict(場=place, R=int(rno), 発走=post, 距離=info.get('距離', ''), 頭数=len(g), 馬=hs,
                            馬連=[dict(組=a, 見込み=round(b * 100)) for a, b in tp], ワイド=[dict(組=a, 見込み=round(b * 100)) for a, b in wp]))
    lines.append(head)
    for h in hs[:5]:
        tail = ' '.join(x for x in (h['向き'], h['脚質'], h['印'], h['型']) if x)
        lines.append(f" {h['馬番']:>2}番 {h['馬名']} {h['三着内']}%（連対{h['連対']}%・1着{h['一着']}%）{tail}".rstrip())
    if tp:
        any3 = sum(b for _, b in tp)
        if '3組の和' in CAL: any3 = float(np.interp(any3, CAL['3組の和'], CAL['3組の和の直した見込み']))     # 和は高い所で言いすぎるので直す
        lines.append(' 馬連 ' + '・'.join(f'{a} {round(b * 100)}%' for a, b in tp) + f'（3組のどれか {round(any3 * 100)}%）')
    if wp: lines.append(' ワイド ' + '・'.join(f'{a} {round(b * 100)}%' for a, b in wp))
    lines.append('')
pdir = f"{store}/{os.environ.get('PICKS_DIR', 'data/picks')}"      # 試しのときだけ置き場を替える（nk_pipetest.py）
os.makedirs(pdir, exist_ok=True)
json.dump(out, open(f'{pdir}/{today}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
open(f'{pdir}/{today}.txt', 'w', encoding='utf-8').write('\n'.join(lines).rstrip() + '\n')
log('できた', len(out['レース']), 'レース')
