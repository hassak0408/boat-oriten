"""地方：NN3 の下ごしらえの2回目（検証計画 NN3）。2012〜2019年（14場。2016年までは枝 old の昔の分）で学んで2020年を予想し、名前の覚えすぎを防ぐ作りを選ぶ。2021年からは使わない。
見込みを STORE/data/exp/nk_nn31_pred_組.csv.gz に置く（くらべるのは chiho/work/nn31_eval.py）。組1 には木だけ（q1・q3）と NN1 と同じ形も入れる。
使い方：python chiho/an/nk_nn31.py STORE 組の番号（chiho-exp で並べて動かす）"""
import os, sys, json, subprocess, tempfile, time
import numpy as np, pandas as pd
try: import jax      # noqa: F401
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen_feat as ZF, zen_nn as N1, zen_nn3 as N3, jsoft
B = dict(N1.BEST); N = {**B, 'ents': tuple(N3.ENT)}
SETS = {1: {'NN1と同じ': B, '名前': N, '名前・引き戻し1': {**N, 'ewd': 1.}},
        2: {'名前・引き戻し0.3': {**N, 'ewd': .3}, '名前・引き戻し3': {**N, 'ewd': 3.}, '名前・速さ0.1': {**N, 'elr': .1}, '名前・200頭から': {**N, 'lo': 200}},
        3: {'名前は最後': {**N, 'late': 1}, '名前は最後・引き戻し1': {**N, 'late': 1, 'ewd': 1.}, '名前は最後・速さ0.1': {**N, 'late': 1, 'elr': .1}, '名前・引き戻し1・8回': {**N, 'ewd': 1., 'epochs': 8}},
        4: {'名前・注意1・引き戻し1': {**N, 'attn': 1, 'ewd': 1.}, '名前は最後・注意1': {**N, 'attn': 1, 'late': 1}, '名前・注意1・8回': {**N, 'attn': 1, 'epochs': 8}}}
store, k = sys.argv[1], int(sys.argv[2]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True); old = os.environ.get('CHIHO_OLD') or '/tmp/old'
if not os.path.exists(f'{old}/race'):
    os.makedirs(old, exist_ok=True); subprocess.run(['git', '-C', store, 'fetch', '-q', '--depth', '1', 'origin', 'old'], check=True)
    a = subprocess.Popen(['git', '-C', store, 'archive', 'FETCH_HEAD'], stdout=subprocess.PIPE); subprocess.run(['tar', '-x', '-C', old], stdin=a.stdout, check=True); a.wait()
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log, last='20201231', old=old); F = F['順']; H = H[(H['年'] >= 2012) & (H['年'] <= 2020)].reset_index(drop=True); log('年', sorted(H['年'].unique().tolist()), '頭', len(H), '名前の付かない行', N3.add_names(H, [old, f'{store}/data_all']))
tr, te = H[H['年'] < 2020].reset_index(drop=True), H[H['年'] == 2020].copy(); del H; o = te[['まとまり'] + ZF.KEY + ['馬番', 'n', '勝', '3着内', '着']].copy()
te['馬場c'] = float(codes['馬場c']['良']); te['天候c'] = float(codes['天候c']['晴']); te['同馬場走'] = te['良走'].astype('float32'); te['同馬場着率'] = te['良着率'].astype('float32')
FE = [c for c in F if tr[c].nunique(dropna=True) >= 2]; w = te['勝'].values == 1; ll = lambda p: round(float(-np.log(np.clip(p[w], 1e-9, 1)).mean()), 4); os.makedirs(f'{store}/data/exp', exist_ok=True); log('学ぶ頭', len(tr), '予想する頭', len(te), '材料', len(FE))
if k == 1: NF = json.load(open(f'{HERE}/nar_fix.json', encoding='utf-8')); o['p1_木'], o['p3_木'] = jsoft.predict(jsoft.fit(tr, FE, ZF.CAT, wt=tuple(NF['重み']), params=NF['木']), te, FE); log('木だけ 1着の当て分け', ll(o['p1_木'].values))
for nm, c in SETS[k].items():
    o[f'p1_{nm}'], o[f'p3_{nm}'] = N3.predict(N3.fit(tr, FE, seeds=(0,), **c), te); log(nm, 'NNだけの1着の当て分け', ll(o[f'p1_{nm}'].values)); o.to_csv(f'{store}/data/exp/nk_nn31_pred_{k}.csv.gz', index=False, float_format='%.6g')
