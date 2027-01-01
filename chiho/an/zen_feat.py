"""地方の全部の場（帯広を除く14場）で学ぶ形（検証計画 LD1・LD2）の材料づくり。場のまとまりごとに、pipe.py の頭（材料の部分）をそのまま動かして H を作り、
順を学ぶモデルの材料（FE3P）・3着内と着差のモデルの材料（FE3）と、あとの直しに使う列だけを残して pickle に置く。
  build(STORE, まとまり, 出力.pkl)：別のプロセスで動かす（メモリを空けるため）。build_all(STORE, 置き場)：5つのまとまりを2つずつ並べて作り、つないで1つの表にする。
場・馬場・天候・性の番号は全部の場で同じにし、その対応（名前→番号）も返す（朝に予想する時も同じ番号を使う）。
使い方（中で呼ぶ）：python chiho/an/zen_feat.py STORE まとまり 出力.pkl [最後の日 [学ぶ最初の年 [1＝無くなった場も入れる]]]"""
import os, sys, glob, json, shutil, subprocess, tempfile, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
GROUPS = {'5': ['盛岡', '水沢', '園田', '姫路', '笠松'], '1': ['名古屋', '金沢'], '2': ['佐賀', '高知'], '3': ['門別'], '4': ['大井', '川崎', '船橋', '浦和']}
CLOSED = {'1': [], '2': ['荒尾', '福山'], '3': ['旭川', '札幌'], '4': [], '5': []}      # 2016年より前の分（枝 old。検証計画 LD3）だけにある、無くなった場
KEY = ['競馬場', '競走年月日', 'レース番号']; CAT = ['場c', '馬場c', '天候c', '性c']
AFTER = ['齢', '間隔', '距離差', '着率1', 'クラス差', '前走外', '前場', '距離', '差', '枠番', '負担重量', '五場走数', '来かた', '戦目', '前体重']      # あとの直しと、着差の答えに使う列


def build(store, gno, out, last='99999999', y0='2017', closed=''):
    VEN = GROUPS[gno] + (CLOSED[gno] if closed else []); day = None; y0 = int(y0)
    for f in sorted(glob.glob(f'{store}/data_all/race/2*/00_*racelist*.csv.gz'), reverse=True):      # 材料づくりに使う「今日」＝データの最後の開催日（この日は学ぶ行に入らない）
        R = pd.read_csv(f, dtype=str, keep_default_na=False)
        if '競馬場' not in R.columns or not len(R): continue
        R = R[R['競馬場'].isin(VEN) & (R['競走年月日'] <= last)]
        if len(R): day = R['競走年月日'].max(); break
    if day is None: raise SystemExit(f'{VEN} の出馬表が無い')
    tmp = tempfile.mkdtemp()
    for d in sorted(glob.glob(f'{store}/data_all/race/2*')):
        b = os.path.basename(d)
        if b > day[:6]: continue
        os.makedirs(f'{tmp}/race/{b}')
        for f in glob.glob(f'{d}/*.csv.gz'):
            X = pd.read_csv(f, dtype=str, keep_default_na=False)
            if '競馬場' in X.columns: X = X[X['競馬場'].isin(VEN)]
            if '競走年月日' in X.columns: X = X[X['競走年月日'] < day]
            X.to_csv(f'{tmp}/race/{b}/{os.path.basename(f)}', index=False, compression={'method': 'gzip', 'compresslevel': 1})
        if os.path.exists(f'{d}/done.json'): shutil.copy(f'{d}/done.json', f'{tmp}/race/{b}/done.json')
    os.makedirs(f'{tmp}/daily/{day}')
    for k in ('racelist', 'horselist'):
        L = pd.read_csv(glob.glob(f'{store}/data_all/race/{day[:6]}/*{k}*')[0], dtype=str, keep_default_na=False)
        L[L['競馬場'].isin(VEN) & (L['競走年月日'] == day)].to_csv(f'{tmp}/daily/{day}/race_{k}_am.csv.gz', index=False, compression='gzip')
    os.environ['CHIHO_DATA'] = tmp; os.environ['CHIHO_ALL'] = f'{store}/data_all'; os.environ['CHIHO_EV'] = '1'
    import hist_all; hist_all.FIVE = list(VEN)
    src = open(f'{HERE}/pipe.py', encoding='utf-8').read(); cut = lambda a, b: src[src.index(a):src.index(b)]
    g = {'__name__': 'pipe_head', '__file__': f'{HERE}/pipe.py'}; sys.argv = ['pipe.py', tempfile.mkdtemp(), day]
    exec(compile(src[:src.index("TRN = H[(H['年']")] + cut("FE3 = [c for c in FEATS + NEW", "BIG = dict(") + cut("H = H.sort_values(['馬', '日', 'レース番号'])\nfirst = np.select(", "TE = TE.drop(columns=[c for c in ('組'"), f'{HERE}/pipe.py', 'exec'), g)
    if not g['SOFT']: raise SystemExit('LightGBM が無い')
    import feat
    H = g['H']; FP = [c for c in dict.fromkeys(g['FE3P']) if c in H]; FH = [c for c in dict.fromkeys(g['FE3']) if c in H]
    H['前体重'] = pd.to_numeric(H['馬体重'], errors='coerce').groupby(H['馬']).shift(1)      # H は馬・日・レースの順（上の直しの部分で並べたまま）
    H = H[~H['予測'].astype(bool) & (H['年'] >= y0)]
    srcs = [c for c in feat.CATS.values() if c in H]; F = list(dict.fromkeys(FP + FH))
    keep = list(dict.fromkeys(KEY + srcs + ['馬番', '年', 'n', '勝', '3着内', '着', '人気', '良走', '良着率'] + AFTER + F))
    Z = H[[c for c in keep if c in H]].copy()
    for c in F: Z[c] = pd.to_numeric(Z[c], errors='coerce').astype('float32')
    for c in ('馬番', '枠番', '負担重量', '距離', '差', '人気', '着'): Z[c] = pd.to_numeric(Z[c], errors='coerce').astype('float32')
    Z.to_pickle(out); json.dump({'順': FP, '3着内': FH, 'CATS': feat.CATS, '日': day, '頭': len(Z)}, open(out + '.json', 'w'), ensure_ascii=False)
    print('作った', VEN, '出馬表の日', day, '頭', len(Z), '材料', len(FP), len(FH), flush=True); shutil.rmtree(tmp, ignore_errors=True)


def _blocks(store, tmp, log, pairs, args):
    """まとまりを2つずつ並べて作る（別のプロセス）。args＝build に渡す続き（最後の日・学ぶ最初の年・無くなった場を入れるか）"""
    D, meta = {}, {}
    for pr in pairs:
        ps = [(g, subprocess.Popen([sys.executable, os.path.abspath(__file__), store, g, f'{tmp}/g{g}.pkl', *args], stdout=open(f'{tmp}/g{g}.log', 'w'), stderr=subprocess.STDOUT)) for g in pr]
        for g, p in ps:
            if p.wait(): print(open(f'{tmp}/g{g}.log').read()[-4000:], flush=True); raise SystemExit(f'まとまり {g} の材料が作れなかった')
            X = pd.read_pickle(f'{tmp}/g{g}.pkl'); meta[g] = json.load(open(f'{tmp}/g{g}.pkl.json')); os.remove(f'{tmp}/g{g}.pkl'); X['まとまり'] = g; X['年'] = X['年'].astype(int); D[g] = X
            log('材料', GROUPS[g], '出馬表の日', meta[g]['日'], '頭', meta[g]['頭'], '年', int(X['年'].min()), '〜', int(X['年'].max()))
    return list(D.values()), list(meta.values())


PAIRS = (('5', '3'), ('1', '2'), ('4',))


def build_all(store, tmp, log=print, pairs=PAIRS, last='99999999', old=None, old_last='20161231', old_y0='2006'):
    """全部のまとまりの材料をつないだ表 H と、材料の名前・番号の対応を返す。old＝2016年より前のデータの置き場（枝 old を取り出した所。中は race/YYYYMM）を渡すと、
    昔の分（old の月＋2016年）も別に作って足す（列「昔」＝1）。どちらの分も「データの始まりから数えた成績」なので、それぞれ最初の1年は学ばない"""
    D, meta = _blocks(store, tmp, log, pairs, [last])
    for X in D: X['昔'] = np.int8(0)
    if old:
        os_ = f'{tmp}/oldstore/data_all/race'; os.makedirs(os_)
        for d in sorted(glob.glob(f'{old}/race/2*')) + sorted(glob.glob(f'{store}/data_all/race/2*')):
            b = os.path.basename(d)
            if b <= old_last[:6] and not os.path.exists(f'{os_}/{b}'): os.symlink(os.path.abspath(d), f'{os_}/{b}')
        D2, m2 = _blocks(f'{tmp}/oldstore', tmp, log, pairs, [old_last, old_y0, '1'])
        for X in D2: X['昔'] = np.int8(1)
        D += D2; meta += m2
    F = {k: [c for c in meta[0][k] if all(c in m[k] for m in meta)] for k in ('順', '3着内')}; CATS = meta[0]['CATS']
    H = pd.concat(D, ignore_index=True); D.clear()
    codes = {}
    for c, s in CATS.items():
        ok = H[s].notna() & (H[s] != ''); v = H[s].where(ok).astype('category'); codes[c] = {str(k): i for i, k in enumerate(v.cat.categories)}
        H[c] = v.cat.codes.where(ok).astype('float32')
    H['年月日'] = H['競走年月日'].astype(str); H['場'] = H['競馬場'].astype(str); H['R'] = H['レース番号']
    return H, F, codes, CATS


if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2], sys.argv[3], *sys.argv[4:7])
