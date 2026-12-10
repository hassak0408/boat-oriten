"""5場の外の場：SN8（検証計画「★の単勝を、場のまとまりごとに確かめる」）のための見込み。
nk_z2.py（ZN1 市場のずれ）と同じ作り方を、nk_pipeo.py と同じ「まとまりの場のデータだけ」で動かす。Y年は 2017〜Y−1年で学ぶ。
出力：STORE/data/exp/nk_z2o_g<番号>_pred_年.csv.gz（ファイル名は英数字だけ。日本語の名前は保存の段の git で引っかかる）（f・pm・勝・人気・単勝の払戻）。ログに出すのはまとめの数字だけ。
使い方：python chiho/an/nk_z2o.py STORE まとまりの番号 [年…]  （1＝名古屋・金沢、2＝佐賀・高知、3＝門別、4＝南関東）"""
import os, sys, glob, shutil, tempfile, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import jsoft, jk_elo, jz1
GROUPS = {1: ('名古屋金沢', ['名古屋', '金沢']), 2: ('佐賀高知', ['佐賀', '高知']), 3: ('門別', ['門別']), 4: ('南関東', ['大井', '川崎', '船橋', '浦和'])}
store, gno = sys.argv[1], int(sys.argv[2]); YEARS = [int(v) for v in sys.argv[3:]] or list(range(2018, 2027))
GN, VEN = GROUPS[gno]
# 出馬表のある日（そのまとまりの場で、いちばん新しい開催日）
day = None
for f in sorted(glob.glob(f'{store}/data_all/race/2*/00_*racelist*.csv.gz'), reverse=True):
    R = pd.read_csv(f, dtype=str, keep_default_na=False, usecols=['競馬場', '競走年月日'])
    R = R[R['競馬場'].isin(VEN)]
    if len(R): day = R['競走年月日'].max(); break
if day is None: raise SystemExit(f'{VEN} の出馬表が無い')
tmp = tempfile.mkdtemp(); n = 0
for d in sorted(glob.glob(f'{store}/data_all/race/2*')):
    b = os.path.basename(d)
    if b > day[:6]: continue
    os.makedirs(f'{tmp}/race/{b}')
    for f in glob.glob(f'{d}/*.csv.gz'):
        X = pd.read_csv(f, dtype=str, keep_default_na=False)
        if '競馬場' in X.columns: X = X[X['競馬場'].isin(VEN)]
        if '競走年月日' in X.columns: X = X[X['競走年月日'] < day]
        if 'horselist' in f: n += len(X)
        X.to_csv(f'{tmp}/race/{b}/{os.path.basename(f)}', index=False, compression='gzip')
    if os.path.exists(f'{d}/done.json'): shutil.copy(f'{d}/done.json', f'{tmp}/race/{b}/done.json')
RL = pd.read_csv(glob.glob(f'{store}/data_all/race/{day[:6]}/*racelist*')[0], dtype=str, keep_default_na=False)
HL = pd.read_csv(glob.glob(f'{store}/data_all/race/{day[:6]}/*horselist*')[0], dtype=str, keep_default_na=False)
RL = RL[RL['競馬場'].isin(VEN) & (RL['競走年月日'] == day)]; HL = HL[HL['競馬場'].isin(VEN) & (HL['競走年月日'] == day)]
os.makedirs(f'{tmp}/daily/{day}')
RL.to_csv(f'{tmp}/daily/{day}/race_racelist_am.csv.gz', index=False, compression='gzip')
HL.to_csv(f'{tmp}/daily/{day}/race_horselist_am.csv.gz', index=False, compression='gzip')
print('まとまり', GN, VEN, '出馬表の日', day, '馬の行（その日より前）', n, flush=True)
os.environ['CHIHO_DATA'] = tmp; os.environ['CHIHO_ALL'] = f'{store}/data_all'; os.environ['CHIHO_EV'] = '1'
import hist_all; hist_all.FIVE = list(VEN)
src = open(f'{HERE}/pipe.py', encoding='utf-8').read()
head = src[:src.index("Y = int(today[:4])")]
g = {'__name__': 'pipe_head', '__file__': f'{HERE}/pipe.py'}
outdir = tempfile.mkdtemp(); sys.argv = ['pipe.py', outdir, day]
exec(compile(head, f'{HERE}/pipe.py', 'exec'), g)
H, KEY, log, NFIX, FEATS, NEW, EXTRA3, USE3, BW = (g[k] for k in ('H', 'KEY', 'log', 'NFIX', 'FEATS', 'NEW', 'EXTRA3', 'USE3', 'BW'))
if not g['SOFT']: raise SystemExit('LightGBM が無い')
FE3 = [c for c in FEATS + NEW + (EXTRA3 if USE3 else []) if c not in BW] + list(g['JF']) + ([c for c in g['SF'] if c in H] if NFIX.get('展開の材料') else [])
FE3 = list(dict.fromkeys(c for c in FE3 if c in H))
CAT = ['場c', '馬場c', '天候c', '性c']
H, EF = jk_elo.add_elo_rel(H, KEY, ['E馬', 'E騎'])
VF = [c for c in ['後数1', '後着率1', '後3率1', '後指数差1', '後数3', '後着率3', '後3率3', '後指数差3'] if c in H]
H = H[~H['予測'] & (H['年'] >= 2017)].copy()
H['年月日'] = H['競走年月日']; H['場'] = H['競馬場']; H['R'] = H['レース番号']
H['着'] = pd.to_numeric(H['着'], errors='coerce'); H['人気'] = pd.to_numeric(H['人気'], errors='coerce')
gk = [H[k] for k in KEY]
H = H[(H['n'] >= 5) & H['人気'].groupby(gk).transform(lambda s: s.notna().all()) & (H.groupby(KEY)['勝'].transform('sum') >= 1)].copy()
H['人c'] = H['人気'].clip(upper=11).astype(int); H['頭c'] = pd.cut(H['n'], [0, 8, 10, 12, 99], labels=False)
log('人気のそろったレースの馬', len(H), '材料', len(FE3 + EF + VF))
for y in YEARS:
    tr = H[H['年'] < y].copy(); te = H[H['年'] == y].copy()
    if not len(te) or not len(tr): continue
    T = tr.groupby(['頭c', '人c'])['勝'].agg(['sum', 'size']); T['r'] = (T['sum'] + 1) / (T['size'] + 20)
    for X in (tr, te):
        r = pd.Series(list(zip(X['頭c'], X['人c'])), index=X.index).map(T['r'].to_dict()).fillna(0.01)
        X['pm'] = r / r.groupby([X[k] for k in KEY]).transform('sum')
    F = [c for c in FE3 + EF + VF if tr[c].nunique(dropna=True) >= 2]
    ms = jz1.fit_resid(tr, F, CAT, log=log)
    o = te[KEY + ['馬番', '年', 'n', '勝', '3着内', '人気', 'pm', '単']].copy()
    o['f'] = jz1.predict(ms, te, F)
    log(y, '年', len(o), '頭・f の標準偏差', round(float(o['f'].std()), 4))
    os.makedirs(f'{store}/data/exp', exist_ok=True)
    o.to_csv(f'{store}/data/exp/nk_z2o_g{gno}_pred_{y}.csv.gz', index=False)
log('できた')
