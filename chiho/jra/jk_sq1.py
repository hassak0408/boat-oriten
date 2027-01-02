"""中央：SQ1 の6年分（検証計画 SQ1 の中央版）。過去の走りを1つずつ読む NN（an/zen_nn4.py）を、中央の毎朝の材料と同じ材料・名前入りで学ぶ。Y年はY−1年まで（2017年から）、乱数3つ。走りの並びは an/seq_runs.py（過去の人気は入れない）。
作りは jra_fix.json の「走りを読むNN」（2020年だけで選んだ物：K・回数・rh・名前を覚えるか）。SQ＝中央の走りだけの並び、SQM＝地方の走り（交流戦など）も入れた並び。くらべる形（木・HGB・着差・3着内用の木・NN・名前の NN）は cr1_pred・nt1_pred を手元で合わせる。
使い方：python chiho/jra/jk_sq1.py STORE 年（2021〜2026。jra-exp で並べて動かす）→ STORE/jra/exp/sq1_pred_年.csv.gz（p1_SQ・p3_SQ・p1_SQM・p3_SQM）"""
import os, sys, time, json, subprocess, numpy as np, pandas as pd
try: import jax      # noqa: F401
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'an')); sys.path.insert(0, HERE)
import jfeat, jk_rel, jk_elo, jnn, zen_nn as N1, zen_nn3 as N3, zen_nn4 as N4, seq_runs as SR
from jfeat import FEATS, CATF, KEY, EXTRA, PACE, MKT, TROUBLE, LAPF, UPF, PEDF
N1.CAT = list(CATF); N3.ENT = jnn.ENT; store, Y = sys.argv[1], int(sys.argv[2]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True); C = json.load(open(f'{HERE}/jra_fix.json', encoding='utf-8'))['走りを読むNN']; root = f'{store}/jra'
H = jfeat.build(f'{root}/data', verbose=False, ped=True); H, EF = jk_elo.add_elo(H, KEY); H, VF = jk_elo.add_after(H, KEY); H = H[~H['予測'] & (H['合わない'] == 0) & (H['年'] >= 2017) & (H['年'] <= Y)].copy(); FE = [c for c in FEATS + EXTRA + PACE + TROUBLE + LAPF + UPF + PEDF if c not in MKT and c in H and H[c].notna().any()]; H, RELF = jk_rel.add_rel(H, KEY); H = jnn.names(H, root)
O = ['n', '勝', '3着内', '着', '新馬', '走数']; H = H[[c for c in H.columns if c in set(FE + RELF + EF + VF + KEY + ['年', '馬番', '差', '距離'] + jnn.COLS + O)]].reset_index(drop=True); tr = H[H['年'] < Y].reset_index(drop=True); te = H[H['年'] == Y].copy(); del H; FF = [c for c in FE + RELF if tr[c].notna().any()] + EF + VF; w = te['勝'].values == 1; log('学ぶ頭', len(tr), 'レース', tr.groupby(KEY).ngroups, '予想する頭', len(te), '材料', len(FF), C)
JT = SR.jra(f'{root}/data', f'{root}/ses', years=list(range(2016, Y + 1)), log=log); NT = SR.nar([f'{store}/data_all'], last=f'{Y}1231', log=log); o = te[KEY + ['馬番', '年'] + O].copy(); os.makedirs(f'{root}/exp', exist_ok=True)
B = {**N1.BEST, 'two': N3.BEST['two'], **(dict(ents=tuple(N3.ENT), ewd=N3.BEST['ewd']) if C['名前'] else {}), 'epochs': C['回数'], 'K': C['K'], 'rh': tuple(C['rh'])}
for nm, tb in (('SQ', [JT]), ('SQM', [NT, JT])):
    T, sq = SR.build(tb, K=C['K'], pop=False, log=log)
    for X in (tr, te): X['行'] = SR.rows(T, '中央' + X['場'].astype(str), X['年月日'], X['R'], X['馬番'])
    sq['B']['gi'][te['行'].values] = 0      # 予想する行の今回の馬場は「良」とみなす
    p = N4.predict(N4.fit(tr, FF, sq, seeds=(0, 1, 2), log=log, **B), te, sq); o[f'p1_{nm}'], o[f'p3_{nm}'] = p; log(Y, '年', nm, '1着の当て分け（そのまま）', round(float(-np.log(np.clip(p[0][w], 1e-9, 1)).mean()), 5)); o.to_csv(f'{root}/exp/sq1_pred_{Y}.csv.gz', index=False, float_format='%.6g')
log('できた', len(o))
