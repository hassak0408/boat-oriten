"""中央競馬：ZR2 型の理由ごとの当たり方（検証計画 ZR2）のための見込み。jk_z2.py の Z2 と同じ材料・同じ年の分け方（Y年は 2017〜Y−1年で学ぶ、乱数0・1・2の平均）で、
学び方は今の一覧と同じ jz1.fit_resid。f と、f の材料ごとの寄与（pred_contrib、乱数3つの平均）を、ページの理由と同じまとまり（jk_reason.py）ごとに足したもの
（g_まとまり。レースの条件は g_条件、出発点は g_基）を置く。出力：STORE/jra/exp/z2r_pred_年.csv.gz。ログに出すのはまとめの数字だけ。
使い方：python chiho/jra/jk_z2r.py STORE [年…（空なら2021〜2026）]"""
import os, sys, time, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jfeat, jsoft, jz1, jk_reason
import jk_rel, jk_elo
from jfeat import FEATS, CATF, KEY, EXTRA, PACE, MKT, TROUBLE, LAPF, UPF, PEDF

t0 = time.time()
store = sys.argv[1]
YEARS = [int(v) for v in sys.argv[2:]] or list(range(2021, 2027))
PRM = dict(learning_rate=0.02, num_leaves=15, min_data_in_leaf=1000, lambda_l2=50.0, feature_fraction=0.7)


def log(*a):
    print(f'[{time.time() - t0:6.0f}秒]', *a, flush=True)


H = jfeat.build(f'{store}/jra/data', verbose=False, ped=True); log('材料', len(H))
H, EF = jk_elo.add_elo(H, KEY); H, VF = jk_elo.add_after(H, KEY)
H = H[~H['予測'] & (H['合わない'] == 0) & (H['年'] >= 2017)].copy()
FE = [c for c in FEATS + EXTRA + PACE + TROUBLE + LAPF + UPF + PEDF if c not in MKT and c in H and H[c].notna().any()]
H, RELF = jk_rel.add_rel(H, KEY)
o_ = pd.to_numeric(H['単勝オッズ'], errors='coerce'); gk = [H[k] for k in KEY]
H = H[o_.groupby(gk).transform(lambda s: s.notna().all()) & (H['n'] >= 5)].copy()
q = 1 / pd.to_numeric(H['単勝オッズ'], errors='coerce'); H['pm'] = q / q.groupby([H[k] for k in KEY]).transform('sum')
H['市場対数'] = np.log(H['pm']); H['市場順'] = H.groupby(KEY)['pm'].rank(ascending=False, method='first')
OUT = ['n', '勝', '3着内', '単勝オッズ', '人気', 'pm', '新馬', '走数']
ALL = FE + RELF + EF + VF
H = H[[c for c in H.columns if c in set(ALL + ['市場対数', '市場順'] + KEY + ['年', '着', '馬番'] + OUT)]].copy()
log('オッズのそろったレースの馬', len(H), '材料', len(ALL))
for y in YEARS:
    tr = H[H['年'] < y]; te = H[H['年'] == y]
    if not len(te): continue
    o = te[KEY + ['馬番', '年'] + [c for c in OUT if c in te]].copy()
    F = [c for c in ALL if tr[c].notna().any()]
    ms = jz1.fit_resid(tr, F, CATF, log=log)
    o['f'] = jz1.predict(ms, te, F)
    C = jz1.contrib(ms, te, F); names = [jk_reason.group_of(c) for c in F]
    for lab in sorted(set(n for n in names if n)):
        o['g_' + lab] = C[:, [j for j, n in enumerate(names) if n == lab]].sum(axis=1).round(5)
    cj = [j for j, n in enumerate(names) if n is None]
    o['g_条件'] = (C[:, cj].sum(axis=1) if cj else np.zeros(len(o))).round(5); o['g_基'] = C[:, -1].round(5)
    gs = o[[c for c in o.columns if c.startswith('g_')]].sum(axis=1)
    log(y, '年 f の散らばり（標準偏差）', round(float(o['f'].std()), 4), '寄与の和と f のずれ（最大）', round(float((gs - o['f']).abs().max()), 5), 'まとまり', sum(1 for c in o.columns if c.startswith('g_')))
    os.makedirs(f'{store}/jra/exp', exist_ok=True)
    o.to_csv(f'{store}/jra/exp/z2r_pred_{y}.csv.gz', index=False)
log('できた')
