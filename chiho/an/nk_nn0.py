"""地方：NN1 の下ごしらえ（検証計画 NN1）。2017〜2019年（14場）で学んで2020年を予想し、ニューラルネットの作りを選ぶ。2021年からは使わない。ログに当て分けだけを書く。
使い方：python chiho/an/nk_nn0.py STORE 組の番号（chiho-exp で並べて動かす）"""
import os, sys, json, subprocess, tempfile, time
import numpy as np, pandas as pd
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen_feat as ZF, zen_nn as NN, jsoft
B = dict(epochs=12, lr=3e-3, wd=1e-2, drop=.3, hid=(256, 128, 64), batch=256)
SETS = {1: [B, {**B, 'lr': 1e-3}, {**B, 'lr': 6e-3}, {**B, 'drop': .1}, {**B, 'drop': .2}, {**B, 'drop': .5}],
        2: [{**B, 'hid': (512, 256, 64)}, {**B, 'hid': (512, 256, 64), 'drop': .5}, {**B, 'hid': (128, 64, 32), 'drop': .2}, {**B, 'hid': (1024, 256, 128), 'drop': .5}, {**B, 'epochs': 6}, {**B, 'epochs': 25}],
        3: [{**B, 'epochs': 25, 'drop': .5}, {**B, 'batch': 128}, {**B, 'batch': 512, 'lr': 6e-3}, {**B, 'wd': .1}, {**B, 'wd': .3}, {**B, 'hid': (512, 256, 64), 'drop': .5, 'epochs': 25}]}
store = sys.argv[1]; t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True)
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log, last='20201231'); F = F['順']; H = H[H['年'] <= 2020].reset_index(drop=True); tr, te = H[H['年'] < 2020], H[H['年'] == 2020].copy(); del H
te['馬場c'] = float(codes['馬場c']['良']); te['天候c'] = float(codes['天候c']['晴']); te['同馬場走'] = te['良走'].astype('float32'); te['同馬場着率'] = te['良着率'].astype('float32')
g = te.groupby(['年月日', '場', 'R']); ok = ((g['勝'].transform('sum') >= 1) & (g['3着内'].transform('sum') >= 3) & (te['n'] >= 5)).values; five = (te['まとまり'] == '5').values; rid = g.ngroup().values; w = te['勝'].values == 1; y3 = (te['3着内'].values > 0).astype(float)
NF = json.load(open(f'{HERE}/nar_fix.json', encoding='utf-8')); FE = [c for c in F if tr[c].nunique(dropna=True) >= 2]; q1, q3 = jsoft.predict(jsoft.fit(tr, FE, ZF.CAT, wt=tuple(NF['重み']), params=NF['木']), te, FE)
norm = lambda v, k: v * np.minimum(k, np.bincount(rid)[rid]) / np.bincount(rid, v)[rid]


def sc(p1, p3, m):
    a = -np.log(np.clip(p1[w & m], 1e-9, 1)).mean(); q = np.clip(norm(p3, 3), 1e-4, .98); return float(a), float(-(y3 * np.log(q) + (1 - y3) * np.log(1 - q))[m].mean())


mix = lambda a, b, r: np.exp(r * np.log(np.clip(a, 1e-9, 1)) + (1 - r) * np.log(np.clip(b, 1e-9, 1)))
log('学ぶ頭', len(tr), '予想する頭', len(te), '木だけ 1着・3着内', [round(v, 5) for v in sc(q1, q3, ok)], '5場', [round(v, 5) for v in sc(q1, q3, ok & five)])
for c in SETS[int(sys.argv[2])]:
    p1, p3 = NN.predict(NN.fit(tr, FE, seeds=(0,), **c), te); R = {r: sc(norm(mix(p1, q1, r), 1), norm(mix(p3, q3, r), 3), ok) for r in (.1, .2, .3, .4, .5, .6)}; b = min(R, key=lambda r: sum(R[r]))
    log({k: v for k, v in c.items()}, 'NNだけ', [round(v, 5) for v in sc(p1, p3, ok)], '混ぜる', b, [round(v, 5) for v in R[b]], '合計', round(sum(R[b]), 5), '木との差', [round(R[b][i] - sc(q1, q3, ok)[i], 5) for i in (0, 1)], '5場の差', [round(sc(norm(mix(p1, q1, b), 1), norm(mix(p3, q3, b), 3), ok & five)[i] - sc(q1, q3, ok & five)[i], 5) for i in (0, 1)])
