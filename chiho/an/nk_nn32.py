"""地方：T3・NN3 の下ごしらえの3回目（検証計画 T3 の決め直し）。2012〜2019年（14場。2016年までは枝 old の昔の分）で学んで2020年を予想し、3着内の元に合う着の重みを選ぶ。2021年からは使わない。
見込みを STORE/data/exp/nk_nn32_pred_組.csv.gz に置く（くらべるのは chiho/work/nn32_eval.py）。組1＝順の木（組5＝早く止める物差しも同じ重みにした順の木）、組2＝NN（NN1 と同じ形に、3着内用の2つ目の出口）、組3・4＝名前も覚える NN に2つ目の出口
使い方：python chiho/an/nk_nn32.py STORE 組の番号（chiho-exp で並べて動かす）"""
import os, sys, json, subprocess, tempfile, time
import numpy as np, pandas as pd
try: import jax      # noqa: F401
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen, zen_feat as ZF, zen_nn as N1, zen_nn3 as N3, jsoft
B = dict(N1.BEST); X_ = {**B, **getattr(N3, 'NAME', {'ents': tuple(N3.ENT)})}; W3, W5, W1 = (1., 1., 1.), (1., 1., 1., .5, .25), (1., 1., 1., 1., 1.)
SETS = {1: {'木・3着まで同じ': W3, '木・5着まで軽く': W5, '木・5着まで同じ': W1},
        2: {'NN・3着まで同じ': {**B, 'two': W3}, 'NN・5着まで軽く': {**B, 'two': W5}, 'NN・5着まで同じ': {**B, 'two': W1}, 'NN・5着まで軽く・着差': {**B, 'two': W5, 'aux': .3}},
        3: {'名前・3着まで同じ': {**X_, 'two': W3}, '名前・5着まで軽く': {**X_, 'two': W5}},
        5: {'木・3着まで同じ・止め方も': W3, '木・5着まで軽く・止め方も': W5},
        4: {'名前・5着まで同じ': {**X_, 'two': W1}, '名前・5着まで軽く・着差': {**X_, 'two': W5, 'aux': .3}}}
store, k = sys.argv[1], int(sys.argv[2]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True); old = os.environ.get('CHIHO_OLD') or '/tmp/old'
if not os.path.exists(f'{old}/race'): zen.fetch(store, old, 'old')
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log, last='20201231', old=old); F = F['順']; H = H[(H['年'] >= 2012) & (H['年'] <= 2020)].reset_index(drop=True); log('年', sorted(H['年'].unique().tolist()), '頭', len(H), '名前の付かない行', N3.add_names(H, [old, f'{store}/data_all']))
tr, te = H[H['年'] < 2020].reset_index(drop=True), H[H['年'] == 2020].copy(); del H; o = te[['まとまり'] + ZF.KEY + ['馬番', 'n', '勝', '3着内', '着']].copy()
te['馬場c'] = float(codes['馬場c']['良']); te['天候c'] = float(codes['天候c']['晴']); te['同馬場走'] = te['良走'].astype('float32'); te['同馬場着率'] = te['良着率'].astype('float32')
FE = [c for c in F if tr[c].nunique(dropna=True) >= 2]; w = te['勝'].values == 1; ll = lambda p: round(float(-np.log(np.clip(p[w], 1e-9, 1)).mean()), 4); os.makedirs(f'{store}/data/exp', exist_ok=True); NF = json.load(open(f'{HERE}/nar_fix.json', encoding='utf-8')); log('学ぶ頭', len(tr), '予想する頭', len(te), '材料', len(FE), '名前の形', {a: b for a, b in X_.items() if B.get(a) != b})
for nm, c in SETS[k].items():
    o[f'p1_{nm}'], o[f'p3_{nm}'] = jsoft.predict(jsoft.fit(tr, FE, ZF.CAT, wt=c, params=NF['木'], own=k == 5), te, FE) if k in (1, 5) else N3.predict(N3.fit(tr, FE, seeds=(0,), **c), te, True)[::2]
    log(nm, '1着の当て分け', ll(o[f'p1_{nm}'].values)); o.to_csv(f'{store}/data/exp/nk_nn32_pred_{k}.csv.gz', index=False, float_format='%.6g')
