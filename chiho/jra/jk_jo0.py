"""中央：昔の成績（2011〜2015年、非公開の置き場の枝 jra_old）を学ぶ行に足す下ごしらえ（検証計画 JO1）。2020年だけで、昔の分（2016年まで）の重みと NN の回数を選ぶ。2021年からは使わない。
番号：0＝今の形（昔の分なし。2017〜2019年で学ぶ）、1＝昔の分は前の成績としてだけ使う（学ぶ行は2017年から）、2・3・4＝昔の分も 重み 0.25・0.5・1 で学ぶ。
出す物（乱数3つ）：木（1・0.5・0.25）、W（3着内用の重みの木）、NN◯・NA◯（◯＝回数。名前なし・あり）、SQM◯（過去の走りを読む NN。地方の走りも入れた並び。作りは jra_fix.json の「走りを読むNN」）。STORE/jra/exp/jo0_pred_番号.csv.gz。使い方：python chiho/jra/jk_jo0.py STORE 番号（jra-exp で動かす）"""
import os, sys, time, json, glob, subprocess, numpy as np, pandas as pd
try: import jax      # noqa: F401
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'an')); sys.path.insert(0, HERE)
import jfeat, jsoft, jk_rel, jk_elo, jnn, zen, zen_nn as N1, zen_nn3 as N3, zen_nn4 as N4, seq_runs as SR
from jfeat import FEATS, CATF, KEY, EXTRA, PACE, MKT, TROUBLE, LAPF, UPF, PEDF
OLDW = {0: None, 1: 0., 2: .25, 3: .5, 4: 1.}


def merged(store, out='/tmp/jall', old='/tmp/jold'):
    """今の成績（main）と昔の成績（枝 jra_old）を、1つの置き場に見えるように並べる"""
    if not os.path.exists(f'{old}/jra/data'): zen.fetch(store, old, 'jra_old')
    os.makedirs(f'{out}/jra/data', exist_ok=True)
    for r in (old, os.path.abspath(store)):
        for d in sorted(glob.glob(f'{r}/jra/data/20*')):
            if not os.path.exists(f'{out}/jra/data/{os.path.basename(d)}'): os.symlink(d, f'{out}/jra/data/{os.path.basename(d)}')
    for x in ('ses', 'horse'):
        if not os.path.exists(f'{out}/jra/{x}'): os.symlink(os.path.abspath(f'{store}/jra/{x}'), f'{out}/jra/{x}')
    return out


def load(store, k, last, log):
    """材料の表（2017年から、k≥2 なら昔の分も）と、材料の名前"""
    root = merged(store) if k else os.path.abspath(store); H = jfeat.build(f'{root}/jra/data', verbose=False, ped=True); yr = H.groupby('年').size().to_dict(); log('年ごとの頭', yr)
    if k and (min(yr) > 2011 or any(yr.get(y, 0) < 40000 for y in range(2011, 2017))): raise SystemExit('昔の成績がそろっていない')
    H, EF = jk_elo.add_elo(H, KEY); H, VF = jk_elo.add_after(H, KEY); H = H[~H['予測'] & (H['合わない'] == 0) & (H['年'] >= (2011 if k >= 2 else 2017)) & (H['年'] <= last)].copy(); FE = [c for c in FEATS + EXTRA + PACE + TROUBLE + LAPF + UPF + PEDF if c not in MKT and c in H and H[c].notna().any()]; H, RELF = jk_rel.add_rel(H, KEY); H = jnn.names(H, f'{root}/jra')
    O = ['n', '勝', '3着内', '着', '新馬', '走数']; H = H[[c for c in H.columns if c in set(FE + RELF + EF + VF + KEY + ['年', '馬番', '差', '距離'] + jnn.COLS + O)]].reset_index(drop=True); log('材料', len(H), len(FE), len(RELF), len(EF), len(VF)); return H, FE, RELF, EF + VF, O


if __name__ == '__main__':
    store, k = sys.argv[1], int(sys.argv[2]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True); F = json.load(open(f'{HERE}/jra_fix.json', encoding='utf-8')); C = F['ニューラルネット']; tree = F['1着の付け直し']['木']; N1.CAT = list(CATF); N3.ENT = jnn.ENT
    H, FE, RELF, AD, OUT = load(store, k, 2020, log); tr = H[H['年'] < 2020].reset_index(drop=True); te = H[H['年'] == 2020].copy(); del H; FF = [c for c in FE + RELF if tr[c].notna().any()] + AD; rw = np.where(tr['年'] <= 2016, OLDW[k], 1.) if k >= 2 else None; o = te[KEY + ['馬番', '年'] + OUT].copy(); w = te['勝'].values == 1; log('学ぶ頭', len(tr), 'うち昔', int((tr['年'] <= 2016).sum()), 'レース', tr.groupby(KEY).ngroups, '材料', len(FF)); os.makedirs(f'{store}/jra/exp', exist_ok=True)
    def put(nm, p): o[f'p1_{nm}'], o[f'p3_{nm}'] = p[0], p[1]; log(nm, '1着の当て分け（そのまま）', round(float(-np.log(np.clip(p[0][w], 1e-9, 1)).mean()), 5)); o.to_csv(f'{store}/jra/exp/jo0_pred_{k}.csv.gz', index=False, float_format='%.6g')
    put('木', jsoft.predict(jsoft.fit(tr, FF, CATF, wt=(1., .5, .25), params=tree, rw=rw), te, FF)); put('W', jsoft.predict(jsoft.fit(tr, FF, CATF, wt=tuple(C['重み']), own=bool(C['止め方も']), params=tree, rw=rw), te, FF)); B = {**N1.BEST, 'two': N3.BEST['two']}; NM = dict(ents=tuple(N3.ENT), ewd=N3.BEST['ewd'])
    for ep in ((8,) if k < 2 else (8, 12)):
        for nm, c in (('NN', {}), ('NA', NM)): put(f'{nm}{ep}', N3.predict(N3.fit(tr, FF, seeds=(0, 1, 2), rw=rw, **{**B, **c, 'epochs': ep}), te))
    q = F['走りを読むNN']; root = merged(store) if k else os.path.abspath(store); T, sq = SR.build([SR.nar([f'{store}/data_all'], last='20201231', log=log), SR.jra(f'{root}/jra/data', f'{root}/jra/ses', years=list(range(2011, 2021)), log=log)], K=q['K'], pop=False, log=log)
    for X in (tr, te): X['行'] = SR.rows(T, '中央' + X['場'].astype(str), X['年月日'], X['R'], X['馬番'])
    sq['B']['gi'][te['行'].values] = 0
    for ep in ((q['回数'],) if k < 2 else (q['回数'], 12)): put(f'SQM{ep}', N4.predict(N4.fit(tr, FF, sq, seeds=(0, 1, 2), rw=rw, **{**B, 'K': q['K'], 'rh': tuple(q['rh']), **(NM if q['名前'] else {}), 'epochs': ep}), te, sq))
    log('できた', len(o))
