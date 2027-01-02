"""地方：NN3 の下ごしらえ（検証計画 NN3）。2012〜2019年（14場。2016年までは枝 old の昔の分）で学んで2020年を予想し、名前を覚える・注意の層の作りを選ぶ。2021年からは使わない。ログに当て分けだけを書く。
使い方：python chiho/an/nk_nn30.py STORE 組の番号（chiho-exp で並べて動かす）"""
import os, sys, json, subprocess, tempfile, time
import numpy as np, pandas as pd
try: import jax      # noqa: F401
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen_feat as ZF, zen_nn as N1, zen_nn3 as N3, ped_feat as PD, jsoft
ALL = tuple(N3.ENT); B = dict(N1.BEST)
SETS = {1: [B, {**B, 'ents': ALL}, {**B, 'attn': 1}, {**B, 'ents': ALL, 'attn': 1}],
        2: [{**B, 'ents': ALL, 'attn': 2}, {**B, 'ents': ALL, 'pe': .3}, {**B, 'ents': ('騎手', '調教師', '父', '母父')}, {**B, 'ents': ALL, 'attn': 1, 'drop': .4}],
        3: [{**B, '血統': 1}, {**B, '血統': 1, 'ents': ALL, 'attn': 1}, {**B, 'ents': ALL, 'attn': 1, 'pe': .3}, {**B, 'ents': ALL, 'attn': 1, 'epochs': 8}]}
store = sys.argv[1]; t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True); old = os.environ.get('CHIHO_OLD') or '/tmp/old'
if not os.path.exists(f'{old}/race'):
    os.makedirs(old, exist_ok=True); subprocess.run(['git', '-C', store, 'fetch', '-q', '--depth', '1', 'origin', 'old'], check=True)
    a = subprocess.Popen(['git', '-C', store, 'archive', 'FETCH_HEAD'], stdout=subprocess.PIPE); subprocess.run(['tar', '-x', '-C', old], stdin=a.stdout, check=True); a.wait()
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log, last='20201231', old=old); F = F['順']; H = H[(H['年'] >= 2012) & (H['年'] <= 2020)].reset_index(drop=True); log('年', sorted(H['年'].unique().tolist()), '頭', len(H), '名前の付かない行', N3.add_names(H, [old, f'{store}/data_all']))
if any('血統' in c for c in SETS[int(sys.argv[2])]):
    P = PD.make([old, f'{store}/data_all'], log=log); P = P[P['競走年月日'] <= '20201231']; P['馬番'] = pd.to_numeric(P['馬番']).astype('float32')
    for k in PD.KEY: H[k] = H[k].astype(str)
    n0 = len(H); H = H.merge(P, on=PD.KEY + ['馬番'], how='left'); assert len(H) == n0; log('血統などの付かない行', int(H['血_父n'].isna().sum()))
tr, te = H[H['年'] < 2020].reset_index(drop=True), H[H['年'] == 2020].copy(); del H
te['馬場c'] = float(codes['馬場c']['良']); te['天候c'] = float(codes['天候c']['晴']); te['同馬場走'] = te['良走'].astype('float32'); te['同馬場着率'] = te['良着率'].astype('float32')
g = te.groupby(['年月日', '場', 'R']); ok = ((g['勝'].transform('sum') >= 1) & (g['3着内'].transform('sum') >= 3) & (te['n'] >= 5)).values; five = (te['まとまり'] == '5').values; rid = g.ngroup().values; w = te['勝'].values == 1; y3 = (te['3着内'].values > 0).astype(float)
NF = json.load(open(f'{HERE}/nar_fix.json', encoding='utf-8')); FE = [c for c in F if tr[c].nunique(dropna=True) >= 2]; q1, q3 = jsoft.predict(jsoft.fit(tr, FE, ZF.CAT, wt=tuple(NF['重み']), params=NF['木']), te, FE)
norm = lambda v, k: v * np.minimum(k, np.bincount(rid)[rid]) / np.bincount(rid, v)[rid]


def sc(p1, p3, m):
    a = -np.log(np.clip(p1[w & m], 1e-9, 1)).mean(); q = np.clip(norm(p3, 3), 1e-4, .98); return float(a), float(-(y3 * np.log(q) + (1 - y3) * np.log(1 - q))[m].mean())


mix = lambda a, b, r: np.exp(r * np.log(np.clip(a, 1e-9, 1)) + (1 - r) * np.log(np.clip(b, 1e-9, 1))); b0 = sc(q1, q3, ok); b5 = sc(q1, q3, ok & five)
log('学ぶ頭', len(tr), '予想する頭', len(te), '木だけ 1着・3着内', [round(v, 5) for v in b0], '合計', round(sum(b0), 5), '5場', [round(v, 5) for v in b5])
for c in SETS[int(sys.argv[2])]:
    c = dict(c); X = FE + ([k for k in PD.NAMES if tr[k].nunique(dropna=True) >= 2] if c.pop('血統', 0) else []); t = time.time(); p1, p3 = N3.predict(N3.fit(tr, X, seeds=(0,), **c), te); R = {r: sc(norm(mix(p1, q1, r), 1), norm(mix(p3, q3, r), 3), ok) for r in (.2, .3, .4, .5, .6, .7)}; b = min(R, key=lambda r: sum(R[r])); m5 = sc(norm(mix(p1, q1, b), 1), norm(mix(p3, q3, b), 3), ok & five)
    log({k: v for k, v in c.items() if B.get(k) != v}, '血統' if len(X) > len(FE) else '', 'NNだけ', [round(v, 5) for v in sc(p1, p3, ok)], '混ぜる', b, [round(v, 5) for v in R[b]], '合計', round(sum(R[b]), 5), '木との差', [round(R[b][i] - b0[i], 5) for i in (0, 1)], '5場の差', [round(m5[i] - b5[i], 5) for i in (0, 1)], f'{time.time() - t:.0f}秒')
