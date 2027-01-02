"""中央競馬：ニューラルネットと、3着内用の重みの木（検証計画 JN1）。jpipe.py（毎朝の一覧）が使う。試し（jk_nt1.py）と同じ作りで、今日の馬の見込みだけを返す。
names(H, root)：父・母父の名前の列を足す（前のレースは jra/ses の馬ID、今日の馬は出馬表の馬ID。馬のページが無ければ出馬表の値）。
fit_predict(TR, TE, F, CAT, tree, C, log)：{'W': (1着, 3着内), 'NN': …, 'NA': …}。C は jra_fix.json の「ニューラルネット」（種類・回数・重み・止め方も）"""
import os, sys, glob, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'an')); sys.path.insert(0, HERE)
ENT = {'騎手': ['騎手'], '調教師': ['調教師'], '父': ['名父'], '母父': ['名母父'], '馬主': ['馬主'], '牧場': ['生産']}; COLS = ['騎手', '調教師', '名父', '名母父', '馬主', '生産']


def names(H, root):
    import jfeat
    T = jfeat.horse_table(f'{root}/horse'); I = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=['年月日', '場', 'R', '馬番', '馬ID']) for f in sorted(glob.glob(f'{root}/ses/*/*.csv.gz'))], ignore_index=True)
    I = I[I['馬ID'] != '']; I.index = jfeat.ukey(I); I = I[~I.index.duplicated()]; hid = pd.Series(I['馬ID'].reindex(jfeat.ukey(H)).values, index=H.index)
    if '馬ID' in H: c = H['馬ID'].astype(str); hid = hid.where(~c.str.fullmatch(r'\d{10}'), c)
    for a, b in (('父', '名父'), ('母父', '名母父')):
        v = pd.Series(T[a].reindex(hid.values).values, index=H.index)
        if a in H: v = v.where(v.notna() & (v != ''), H[a])
        H[b] = v.fillna('').astype(str)
    for c in ('騎手', '調教師', '馬主', '生産'): H[c] = H[c].fillna('').astype(str)
    return H


def fit_predict(TR, TE, F, CAT, tree, C, log=None):
    import jsoft, zen_nn as N1, zen_nn3 as N3
    N1.CAT = list(CAT); N3.ENT = ENT; TR = TR.reset_index(drop=True); B = {**N1.BEST, 'two': N3.BEST['two'], 'epochs': int(C['回数'])}; NM = dict(ents=tuple(ENT), ewd=N3.BEST['ewd']); out = {}
    out['W'] = jsoft.predict(jsoft.fit(TR, F, CAT, wt=tuple(C['重み']), own=bool(C['止め方も']), params=tree), TE, F)
    for k in C['種類']: out[k] = N3.predict(N3.fit(TR, F, seeds=(0, 1, 2), log=log, **{**B, **(NM if k == 'NA' else {})}), TE)[:2]
    return out
