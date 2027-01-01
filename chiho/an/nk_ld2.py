"""地方：LD2（検証計画「全部の場で学ぶ形を、本番の作りにする」）。Y年の14場の全部の馬の見込みを、全部の場で学んだモデルで出す。
  V1＝全部の場・2017年〜Y−1年（順を学ぶモデル p1・p3、3着内を直接学ぶモデル h、着差のモデル mg）、V4＝順を学ぶモデルだけ3か月ごとに学び直す、
  V5＝全部の場・直近5年だけ（2024年から。数字だけ）、own＝外の場のまとまりごとに学ぶ今の形（順を学ぶモデル）。
見込みは馬場を良・天候を晴にした形（朝のページの形）。出力：STORE/data/exp/nk_ld2_pred_年.csv.gz（あとの直しに使う列も入れる）
使い方：python chiho/an/nk_ld2.py STORE 年（chiho-exp で年ごとに並べて動かす）"""
import os, sys, json, tempfile, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen_feat as ZF, zen_model as ZM, jsoft
store, Y = sys.argv[1], int(sys.argv[2]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True)
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log); H = H[H['年'] <= Y].reset_index(drop=True)
NF = json.load(open(f'{HERE}/nar_fix.json', encoding='utf-8')); CAT = ZF.CAT; mon = H['年月日'].str[4:6].astype(int); te = H[H['年'] == Y].copy(); past = H['年'] < Y
log('全部の頭', len(H), '予想する頭', len(te), '材料', {k: len(v) for k, v in F.items()})
td = te.copy(); td['馬場c'] = float(codes['馬場c']['良']); td['天候c'] = float(codes['天候c']['晴']); td['同馬場走'] = te['良走'].astype('float32'); td['同馬場着率'] = te['良着率'].astype('float32')
o = te[[c for c in ['まとまり'] + ZF.KEY + ['馬番', '年', 'n', '勝', '3着内', '着', '人気'] + ZF.AFTER if c in te]].copy(); w = te['勝'].values == 1; tm = te['年月日'].str[4:6].astype(int).values; five = (te['まとまり'] == '5').values
ll = lambda p, m: round(float(-np.log(np.clip(p[w & m & np.isfinite(p)], 1e-9, 1)).mean()), 4) if (w & m & np.isfinite(p)).any() else None


def soft(tr, X):
    FE = [c for c in F['順'] if tr[c].nunique(dropna=True) >= 2]; ms = jsoft.fit(tr, FE, CAT, wt=tuple(NF['重み']), params=NF['木']); return jsoft.predict(ms, X, FE), [int(b.best_iteration) for b in ms]


(p1, p3), it = soft(H[past], td); o['p1_V1'] = p1; o['p3_V1'] = p3; log('V1 順', '学ぶ頭', int(past.sum()), '木の数', it, '1着の当て分け 5場', ll(p1, five), '外の場', ll(p1, ~five))
for k, nm in (('3着内', 'h'), ('着差', 'mg')):
    FE = [c for c in F['3着内'] if H.loc[past, c].nunique(dropna=True) >= 2]; ms = ZM.fit(H[past], FE, CAT, k, log=log); o[f'{nm}_V1'] = ZM.predict(ms, td, FE)
q1 = np.where(tm <= 3, p1, np.nan); q3 = np.where(tm <= 3, p3, np.nan)
for a in (3, 6, 9):
    m = (tm > a) & (tm <= a + 3)
    if not m.any(): continue
    (r1, r3), it = soft(H[past | ((H['年'] == Y) & (mon <= a))], td[m]); q1[m] = r1; q3[m] = r3; log(f'V4 {a}月まで', '木の数', it, '1着の当て分け 5場', ll(q1, five & m), '（V1', ll(p1, five & m), '）')
o['p1_V4'] = q1; o['p3_V4'] = q3
if Y >= 2024:
    (r1, r3), it = soft(H[past & (H['年'] >= Y - 5)], td); o['p1_V5'] = r1; o['p3_V5'] = r3; log('V5 直近5年', '木の数', it, '1着の当て分け 5場', ll(r1, five), '外の場', ll(r1, ~five))
s1 = np.full(len(te), np.nan); s3 = np.full(len(te), np.nan)
for g in ('1', '2', '3', '4'):
    m = (te['まとまり'] == g).values
    if not m.any(): continue
    (r1, r3), it = soft(H[past & (H['まとまり'] == g)], td[m]); s1[m] = r1; s3[m] = r3; log('own', ZF.GROUPS[g], '木の数', it, '1着の当て分け', ll(s1, m), '（V1', ll(p1, m), '）')
o['p1_own'] = s1; o['p3_own'] = s3
os.makedirs(f'{store}/data/exp', exist_ok=True); o.to_csv(f'{store}/data/exp/nk_ld2_pred_{Y}.csv.gz', index=False, float_format='%.6g'); log('できた', len(o), list(o.columns))
