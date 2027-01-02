"""中央競馬：JN1（検証計画「中央にも、ニューラルネットと3着内用の重み」）。地方で良くなった物（NN1・T3・NN3）を、中央の今の材料（毎朝の順を学ぶモデルと同じ全部の材料）で作る。
  p3_W＝順を学ぶ木を3着内用の着の重みで学んだ物の3着内、p1_NN・p3_NN＝ニューラルネット（1着と、そこから作った3着内。地方で選んだ作り zen_nn3.BEST の、名前を覚えない形）、p1_NA・p3_NA＝騎手・調教師・父・母父・馬主・生産者の名前も覚える NN。乱数3つ。
  今の形の見込み（h_new・mg_new・p1_new・p3_new）は jk_cr1.py の cr1_pred を手元で合わせる。Y年はY−1年まで（2017年から）。
使い方：python chiho/jra/jk_nt1.py STORE 0（2020年だけで回数を選ぶ。2017〜2019年で学ぶ）／ STORE 年（2021〜2026）→ STORE/jra/exp/nt0_pred.csv.gz・nt1_pred_年.csv.gz"""
import os, sys, time, json, glob, subprocess, numpy as np, pandas as pd
try: import jax      # noqa: F401
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'an')); sys.path.insert(0, HERE)
import jfeat, jsoft, jk_rel, jk_elo, zen_nn as N1, zen_nn3 as N3
from jfeat import FEATS, CATF, KEY, EXTRA, PACE, MKT, TROUBLE, LAPF, UPF, PEDF
N1.CAT = list(CATF); N3.ENT = {'騎手': ['騎手'], '調教師': ['調教師'], '父': ['父'], '母父': ['母父'], '馬主': ['馬主'], '牧場': ['生産']}
store, Y = sys.argv[1], int(sys.argv[2]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True)
FX = json.load(open(f'{HERE}/jra_fix.json', encoding='utf-8'))['1着の付け直し']['木']; W = json.load(open(f'{HERE}/../an/nar_fix.json', encoding='utf-8'))['重み（3着内）']; EP = json.load(open(f'{HERE}/jra_fix.json', encoding='utf-8')).get('NNの回数', 25)
H = jfeat.build(f'{store}/jra/data', verbose=False, ped=True); H, EF = jk_elo.add_elo(H, KEY); H, VF = jk_elo.add_after(H, KEY); H = H[~H['予測'] & (H['合わない'] == 0) & (H['年'] >= 2017) & (H['年'] <= max(Y, 2020))].copy()
FE = [c for c in FEATS + EXTRA + PACE + TROUBLE + LAPF + UPF + PEDF if c not in MKT and c in H and H[c].notna().any()]; H, RELF = jk_rel.add_rel(H, KEY); log('材料', len(H), len(FE), len(RELF), len(EF), len(VF))
# 父・母父の名前（jfeat.add_ped と同じつなぎ方。馬ID は結果のページから）
T = jfeat.horse_table(f'{store}/jra/horse'); I = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=['年月日', '場', 'R', '馬番', '馬ID']) for f in sorted(glob.glob(f'{store}/jra/ses/*/*.csv.gz'))], ignore_index=True); I = I[I['馬ID'] != '']; I.index = jfeat.ukey(I); I = I[~I.index.duplicated()]; hid = I['馬ID'].reindex(jfeat.ukey(H)).values
for c in ('父', '母父'): H[c] = pd.Series(T[c].reindex(hid).values, index=H.index).fillna('')
for c in ('騎手', '調教師', '馬主', '生産'): H[c] = H[c].fillna('').astype(str)
log('父の分かる馬', round(float((H['父'] != '').mean()), 3)); OUT = ['n', '勝', '3着内', '着', '新馬', '走数']; H = H[[c for c in H.columns if c in set(FE + RELF + EF + VF + KEY + ['年', '馬番', '差', '距離', '騎手', '調教師', '馬主', '生産', '父', '母父'] + OUT)]].reset_index(drop=True)
y = Y or 2020; tr = H[H['年'] < y].reset_index(drop=True); te = H[H['年'] == y].copy(); FF = [c for c in FE + RELF if tr[c].notna().any()] + EF + VF; o = te[KEY + ['馬番', '年'] + OUT].copy(); w = te['勝'].values == 1; ll = lambda p: round(float(-np.log(np.clip(p[w], 1e-9, 1)).mean()), 5)
B = {**N1.BEST, 'two': N3.BEST['two']}; NM = dict(ents=tuple(N3.ENT), ewd=N3.BEST['ewd']); log('学ぶ頭', len(tr), 'レース', tr.groupby(KEY).ngroups, '予想する頭', len(te), '材料', len(FF), B)


def put(nm, p): o[f'p1_{nm}'], o[f'p3_{nm}'] = p[0], p[1]; log(y, '年', nm, '1着の当て分け（そのまま）', ll(o[f'p1_{nm}'].values))


if not Y: put('木', jsoft.predict(jsoft.fit(tr, FF, CATF, wt=(1., .5, .25), params=FX), te, FF))
put('W', jsoft.predict(jsoft.fit(tr, FF, CATF, wt=tuple(W['値']), own=bool(W['止め方も']), params=FX), te, FF))
for ep in ((12, 25, 50) if not Y else (EP,)):
    for nm, c in (('NN', {}), ('NA', NM)): put(nm + (f'{ep}' if not Y else ''), N3.predict(N3.fit(tr, FF, seeds=(0, 1, 2), **{**B, **c, 'epochs': ep}), te))
os.makedirs(f'{store}/jra/exp', exist_ok=True); o.to_csv(f'{store}/jra/exp/' + (f'nt1_pred_{Y}.csv.gz' if Y else 'nt0_pred.csv.gz'), index=False, float_format='%.6g'); log('できた', len(o))
