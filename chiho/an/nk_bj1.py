"""地方：BJ1（検証計画「当日の本当の馬場・天候を入れると、AIの当たり方は良くなるか」）。
nk_m6.py の EV（今の一覧と同じ材料・同じ木）で、Y年をY−1年までで学び、Y年の馬を2通りで見込む：
(i) 本当の馬場・天候（記録の値）、(ii) 馬場を良・天候を晴にした物（朝のページの条件）。
出力：STORE/data/exp/nk_bj1_pred_年.csv.gz（pl_1_act・pl_3_act・pl_1_def・pl_3_def と、馬場・天候）。
使い方：python chiho/an/nk_bj1.py STORE 日付YYYYMMDD 年…（日付は出馬表のある日。材料づくりに使うだけ）"""
import os, sys, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import jsoft, jk_elo
store, day = sys.argv[1], sys.argv[2]
YEARS = [int(v) for v in sys.argv[3:]] or list(range(2021, 2027))
os.environ['CHIHO_EV'] = '1'
src = open(f'{HERE}/pipe.py', encoding='utf-8').read()
head = src[:src.index("Y = int(today[:4])")]
g = {'__name__': 'pipe_head', '__file__': f'{HERE}/pipe.py'}
sys.argv = ['pipe.py', store, day]
exec(compile(head, f'{HERE}/pipe.py', 'exec'), g)
H, KEY, log, NFIX, FEATS, NEW, EXTRA3, USE3, BW = (g[k] for k in ('H', 'KEY', 'log', 'NFIX', 'FEATS', 'NEW', 'EXTRA3', 'USE3', 'BW'))
if not g['SOFT']: raise SystemExit('LightGBM が無い')
FE3 = [c for c in FEATS + NEW + (EXTRA3 if USE3 else []) if c not in BW] + list(g['JF']) + ([c for c in g['SF'] if c in H] if NFIX.get('展開の材料') else [])
FE3 = list(dict.fromkeys(c for c in FE3 if c in H))
CAT = ['場c', '馬場c', '天候c', '性c']
W3 = NFIX['木']
H, EF = jk_elo.add_elo_rel(H, KEY, ['E馬', 'E騎'])
VF = ['後数1', '後着率1', '後3率1', '後指数差1', '後数3', '後着率3', '後3率3', '後指数差3']
# 朝の条件の値（良・晴）の番号。材料づくりと同じ番号を使う
c_ryo = H.loc[H['馬場'] == '良', '馬場c'].dropna().iloc[0]; c_hare = H.loc[H['天候'] == '晴', '天候c'].dropna().iloc[0]
log('良の番号', c_ryo, '晴の番号', c_hare)
H = H[~H['予測'] & (H['年'] >= 2017)].copy()
H['年月日'] = H['競走年月日']; H['場'] = H['競馬場']; H['R'] = H['レース番号']
H['着'] = pd.to_numeric(H['着'], errors='coerce')
for y in YEARS:
    tr = H[H['年'] < y]; te = H[H['年'] == y]
    if not len(te): continue
    o = te[KEY + ['馬番', '年', 'n', '勝', '3着内', '人気', '五場走数', '馬場', '天候']].copy()
    F = [c for c in FE3 if tr[c].nunique(dropna=True) >= 2] + EF + VF
    m = jsoft.fit(tr, F, CAT, wt=tuple(NFIX['重み']), params=W3)
    o['pl_1_act'], o['pl_3_act'] = jsoft.predict(m, te, F)
    td = te.copy(); td['馬場c'] = c_ryo; td['天候c'] = c_hare
    o['pl_1_def'], o['pl_3_def'] = jsoft.predict(m, td, F)
    w = te['勝'].values == 1
    for vn in ('act', 'def'):
        log(y, '年', vn, '1着の当て分け', round(float(-np.log(np.clip(o['pl_1_' + vn].values[w], 1e-9, 1)).mean()), 4))
    os.makedirs(f'{store}/data/exp', exist_ok=True)
    o.to_csv(f'{store}/data/exp/nk_bj1_pred_{y}.csv.gz', index=False)
log('できた')
