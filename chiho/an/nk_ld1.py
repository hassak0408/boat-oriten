"""地方：LD1（検証計画「学習データを増やす・新しくする」）。本番の順を学ぶモデル（jsoft）を、学ぶレースだけ変えてくらべる。
  V0＝5場・2017年〜Y−1年（今の形）、V1＝地方の全部の場（帯広を除く）・2017年〜Y−1年、V2＝5場・2017年〜Y年6月（7〜12月だけ予想）、V3＝5場・直近3年（Y−3〜Y−1年）。
材料は本番と同じ（pipe.py の頭をそのまま動かし、場のまとまりごとに作る）。予想は馬場を良・天候を晴にした形（朝のページの形）。
出力：STORE/data/exp/nk_ld1_pred_年.csv.gz（5場の馬ごとの p1・p3 と、着・人気）。ログにはまとめた数だけ。
使い方：python chiho/an/nk_ld1.py STORE 年（chiho-exp で年ごとに並べて動かす）
  中で自分を build で呼ぶ：python nk_ld1.py STORE build まとまり 出力.pkl（まとまりごとに別のプロセスで作り、メモリを空ける）"""
import os, sys, glob, json, shutil, subprocess, tempfile, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
GROUPS = {'5': ['盛岡', '水沢', '園田', '姫路', '笠松'], '1': ['名古屋', '金沢'], '2': ['佐賀', '高知'], '3': ['門別'], '4': ['大井', '川崎', '船橋', '浦和']}
KEY = ['競馬場', '競走年月日', 'レース番号']; LASTDAY = '20261231'


def build(store, gno, out):
    VEN = GROUPS[gno]; day = None
    for f in sorted(glob.glob(f'{store}/data_all/race/2*/00_*racelist*.csv.gz'), reverse=True):
        R = pd.read_csv(f, dtype=str, keep_default_na=False, usecols=['競馬場', '競走年月日']); R = R[R['競馬場'].isin(VEN) & (R['競走年月日'] <= LASTDAY)]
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
    src = open(f'{HERE}/pipe.py', encoding='utf-8').read(); a = src.index("TRN = H[(H['年']"); b0 = src.index("FE3 = [c for c in FEATS + NEW"); b1 = src.index("BIG = dict(")
    g = {'__name__': 'pipe_head', '__file__': f'{HERE}/pipe.py'}; sys.argv = ['pipe.py', tempfile.mkdtemp(), day]
    exec(compile(src[:a] + src[b0:b1], f'{HERE}/pipe.py', 'exec'), g)
    if not g['SOFT']: raise SystemExit('LightGBM が無い')
    import feat
    H = g['H']; F = [c for c in dict.fromkeys(g['FE3P']) if c in H]; H = H[~H['予測'].astype(bool) & (H['年'] >= 2017)]
    srcs = [c for c in feat.CATS.values() if c in H]; keep = list(dict.fromkeys(KEY + srcs + ['馬番', '年', 'n', '勝', '3着内', '着', '人気', '五場走数', '良走', '良着率'] + F))
    Z = H[[c for c in keep if c in H]].copy()
    for c in F: Z[c] = pd.to_numeric(Z[c], errors='coerce').astype('float32')
    Z.to_pickle(out); json.dump({'F': F, 'CATS': feat.CATS}, open(out + '.json', 'w'), ensure_ascii=False)
    print('作った', VEN, '出馬表の日', day, '頭', len(Z), '材料', len(F), flush=True); shutil.rmtree(tmp, ignore_errors=True)


def main(store, Y):
    t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True); tmp = tempfile.mkdtemp(); D = {}
    for gno in GROUPS:
        p = f'{tmp}/g{gno}.pkl'; r = subprocess.run([sys.executable, os.path.abspath(__file__), store, 'build', gno, p], capture_output=True, text=True)
        if r.returncode: print(r.stdout[-1500:], r.stderr[-3000:], flush=True); raise SystemExit(f'まとまり {gno} の材料が作れなかった')
        log(r.stdout.strip().splitlines()[-1]); D[gno] = pd.read_pickle(p); os.remove(p)
    meta = json.load(open(f'{tmp}/g5.pkl.json')); F, CATS = meta['F'], meta['CATS']
    for gno, X in D.items(): X['まとまり'] = gno; X['年'] = X['年'].astype(int)
    H = pd.concat([X[X['年'] <= Y] for X in D.values()], ignore_index=True); del D
    for c, s in CATS.items():      # 場・馬場・天候・性などの番号を、全部の場で同じにする
        if c in F: v = H[s].astype('category').cat.codes.astype('float32'); H[c] = v.where(H[s].notna() & (H[s] != ''))
    code = lambda c, s, x: float(H.loc[H[s] == x, c].dropna().iloc[0])
    H['年月日'] = H['競走年月日'].astype(str); H['場'] = H['競馬場'].astype(str); H['R'] = H['レース番号']; H['着'] = pd.to_numeric(H['着'], errors='coerce')
    five = H['まとまり'] == '5'; log('全部の頭', len(H), '5場', int(five.sum()), '材料', len(F), '無い材料の割合（外の場）', round(float(H.loc[~five, F].isna().mean().mean()), 3), '（5場）', round(float(H.loc[five, F].isna().mean().mean()), 3))
    import jsoft
    NF = json.load(open(f'{HERE}/nar_fix.json', encoding='utf-8')); CAT = ['場c', '馬場c', '天候c', '性c']
    te = H[five & (H['年'] == Y)].copy(); td = te.copy(); td['馬場c'] = code('馬場c', '馬場', '良'); td['天候c'] = code('天候c', '天候', '晴')
    if '同馬場走' in F: td['同馬場走'] = te['良走'].astype('float32'); td['同馬場着率'] = te['良着率'].astype('float32')
    o = te[KEY + ['馬番', '年', 'n', '勝', '3着内', '着', '人気', '五場走数']].copy(); w = te['勝'].values == 1; half = (te['年月日'].str[4:6].astype(int) >= 7).values
    past = H['年'] < Y
    sets = {'V0': five & past, 'V1': past, 'V2': five & (past | ((H['年'] == Y) & (H['年月日'].str[4:6].astype(int) <= 6))), 'V3': five & past & (H['年'] >= Y - 3)}
    for nm, m in sets.items():
        tr = H[m]; FE = [c for c in F if tr[c].nunique(dropna=True) >= 2]; ms = jsoft.fit(tr, FE, CAT, wt=tuple(NF['重み']), params=NF['木'])
        p1, p3 = jsoft.predict(ms, td, FE)
        if nm == 'V2': p1 = np.where(half, p1, np.nan); p3 = np.where(half, p3, np.nan)
        o[f'p1_{nm}'] = p1; o[f'p3_{nm}'] = p3; q = p1[w & np.isfinite(p1)]
        log(Y, '年', nm, '学ぶ頭', len(tr), '材料', len(FE), '木の数', [int(b.best_iteration) for b in ms], '1着の当て分け', round(float(-np.log(np.clip(q, 1e-9, 1)).mean()), 4), '（7〜12月', round(float(-np.log(np.clip(p1[w & half], 1e-9, 1)).mean()), 4), '）')
    os.makedirs(f'{store}/data/exp', exist_ok=True); o.to_csv(f'{store}/data/exp/nk_ld1_pred_{Y}.csv.gz', index=False); log('できた', len(o))


if __name__ == '__main__':
    if sys.argv[2] == 'build': build(sys.argv[1], sys.argv[3], sys.argv[4])
    else: main(sys.argv[1], int(sys.argv[2]))
