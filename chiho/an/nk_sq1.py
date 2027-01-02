"""地方：SQ1 の下ごしらえ（検証計画 SQ1）。過去の走りを1つずつ読む NN（zen_nn4.py）を、2012〜2019年（14場。2016年までは枝 old の昔の分）で学んで2020年を予想し、作りを選ぶ。2021年からは使わない。
材料は本番に入れる形（順を学ぶモデルの材料＋中央での成績 CJ1）、名前も覚える、乱数は0の1つ。走りの並びは seq_runs.py（地方の全部の場と中央の平地を、馬ごとに1本につないだ物）。
  NA＝今の候補（zen_nn3.BEST）、走＝直近10走を読む（名前も覚える）、走無大＝名前を覚えず・読む部分を2倍に、走無大20＝それを20走で、走大＝名前も覚え・読む部分を2倍に、走無大地＝名前を覚えず・地方の走りだけ（中央の2020年で、名前なし・大きい形・走りが多い方が良かったので、地方の数字を見る前に替えた）
見込みを STORE/data/exp/nk_sq1_pred_組.csv.gz に置く（くらべるのは chiho/work/sq1_eval.py。木は nk_cj20 の CJ）。使い方：python chiho/an/nk_sq1.py STORE 組の番号（chiho-exp で並べて動かす）"""
import os, sys, subprocess, tempfile, time
import numpy as np, pandas as pd
try: import jax      # noqa: F401
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen, zen_feat as ZF, zen_nn3 as N3, zen_nn4 as N4, cj_feat as CJ, seq_runs as SR
B = dict(N3.BEST, K=10, rh=(96, 64), rdrop=.1); BIG = dict(rh=(192, 128), ents=(), ewd=None); SETS = {1: {'NA': None, '走': B}, 2: {'走無大': {**B, **BIG}, '走無大20': {**B, **BIG, 'K': 20}}, 3: {'走大': {**B, 'rh': (192, 128)}, '走無大地': {**B, **BIG, '地': 1}}}
store, k = sys.argv[1], int(sys.argv[2]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True); old = os.environ.get('CHIHO_OLD') or '/tmp/old'
if not os.path.exists(f'{old}/race'): zen.fetch(store, old, 'old')
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log, last='20201231', old=old); F = F['順']; H = H[(H['年'] >= 2012) & (H['年'] <= 2020)].reset_index(drop=True); roots = [old, f'{store}/data_all']; log('年', sorted(H['年'].unique().tolist()), '頭', len(H), '名前の付かない行', N3.add_names(H, roots)); CJ.add(H, f'{store}/jra/data', [f'{store}/data_all'], log=log); F = F + CJ.NAMES
N = SR.nar(roots, last='20201231', log=log); J = SR.jra(f'{store}/jra/data', f'{store}/jra/ses', years=list(range(2016, 2021)), log=log); K = max(c['K'] for c in SETS[k].values() if c); Q = {0: SR.build([N, J], K=K, log=log)}
if any(c and c.get('地') for c in SETS[k].values()): Q[1] = SR.build([N], K=K, log=log)
del N, J; tr, te = H[H['年'] < 2020].reset_index(drop=True), H[H['年'] == 2020].copy(); del H; o = te[['まとまり'] + ZF.KEY + ['馬番', 'n', '勝', '3着内', '着', '来かた', '戦目']].copy()
te['馬場c'] = float(codes['馬場c']['良']); te['天候c'] = float(codes['天候c']['晴']); te['同馬場走'] = te['良走'].astype('float32'); te['同馬場着率'] = te['良着率'].astype('float32'); FE = [c for c in F if tr[c].nunique(dropna=True) >= 2]; w = te['勝'].values == 1; os.makedirs(f'{store}/data/exp', exist_ok=True); log('学ぶ頭', len(tr), '予想する頭', len(te), '材料', len(FE))
for nm, c in SETS[k].items():
    if c is None: r = N3.predict(N3.fit(tr, FE, seeds=(0,), log=log, **N3.BEST), te)
    else:
        c = dict(c); T, sq = Q[c.pop('地', 0)]
        for X in (tr, te): X['行'] = SR.rows(T, X['競馬場'], X['競走年月日'], X['レース番号'], X['馬番'])
        sq['B']['gi'][te['行'].values] = 0; r = N4.predict(N4.fit(tr, FE, sq, seeds=(0,), log=log, **c), te, sq)      # 予想する行の今回の馬場は「良」とみなす（朝の一覧と同じ）
    o[f'p1_{nm}'], o[f'p3_{nm}'] = r; log(nm, 'NNだけの1着の当て分け', round(float(-np.log(np.clip(r[0][w], 1e-9, 1)).mean()), 4)); o.to_csv(f'{store}/data/exp/nk_sq1_pred_{k}.csv.gz', index=False, float_format='%.6g')
log('できた', len(o))
