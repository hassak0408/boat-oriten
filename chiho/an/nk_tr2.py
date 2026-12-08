"""地方：TR2（検証計画「隊列の見込みを良くする：騎手の前に行く癖を足す」）。
今のページの「先頭」「先行」の見込み（pipe.py の p先頭・p先行。HGB の SMALL、材料 FES）を base とし、
騎手の前に行く癖（その日より前の騎乗で、最初のコーナーで先頭・3番手以内だった率。数が少ない騎手は全体の率に寄せる）を足した物を plus とする。
Y年をY−1年まで（2017年から）で学び、Y年の馬（最初のコーナーの記録がある馬）を見込む。
出力：STORE/data/exp/nk_tr2_pred_年.csv.gz（p先頭_base・p先頭_plus・p先行_base・p先行_plus と、初角・先頭・先行）。
使い方：python chiho/an/nk_tr2.py STORE 日付YYYYMMDD 年…"""
import os, sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
HERE = os.path.dirname(os.path.abspath(__file__))
store, day = sys.argv[1], sys.argv[2]
YEARS = [int(v) for v in sys.argv[3:]] or list(range(2021, 2027))
os.environ['CHIHO_EV'] = '1'
src = open(f'{HERE}/pipe.py', encoding='utf-8').read()
head = src[:src.index("Y = int(today[:4])")]
g = {'__name__': 'pipe_head', '__file__': f'{HERE}/pipe.py'}
sys.argv = ['pipe.py', store, day]
exec(compile(head, f'{HERE}/pipe.py', 'exec'), g)
H, KEY, log, FEATS, BW, SF = (g[k] for k in ('H', 'KEY', 'log', 'FEATS', 'BW', 'SF'))
FES = [c for c in FEATS + SF if c not in BW]
SMALL = dict(max_leaf_nodes=15, min_samples_leaf=1500, learning_rate=0.05, max_iter=500)

# 騎手の前に行く癖（その日より前の騎乗だけを数える）
D = H.loc[H['初角'].notna() & ~H['予測'], ['騎', '日', '先頭', '先行']]
G = D.groupby(['騎', '日']).agg(n=('先頭', 'size'), s1=('先頭', 'sum'), s3=('先行', 'sum')).reset_index().sort_values('日')
G[['cn', 'c1', 'c3']] = G.groupby('騎')[['n', 's1', 's3']].cumsum()
mu1, mu3, M = float(D['先頭'].mean()), float(D['先行'].mean()), 50.0
L = H[['騎', '日']].reset_index().sort_values('日')
L = pd.merge_asof(L, G[['騎', '日', 'cn', 'c1', 'c3']], on='日', by='騎', allow_exact_matches=False).set_index('index').sort_index()
H['騎先頭率'] = ((L['c1'].fillna(0) + M * mu1) / (L['cn'].fillna(0) + M)).to_numpy()
H['騎先行率'] = ((L['c3'].fillna(0) + M * mu3) / (L['cn'].fillna(0) + M)).to_numpy()
H['騎乗数'] = L['cn'].fillna(0).to_numpy()
H['騎先頭率順'] = H.groupby(KEY)['騎先頭率'].rank(ascending=False, method='min')
H['騎先頭率差'] = H['騎先頭率'] - H.groupby(KEY)['騎先頭率'].transform('mean')
NEWF = ['騎先頭率', '騎先行率', '騎乗数', '騎先頭率順', '騎先頭率差']
log('騎手の癖', '全体の先頭の率', round(mu1, 3), '先行の率', round(mu3, 3), '騎先頭率の平均', round(float(H['騎先頭率'].mean()), 3))

H = H[~H['予測'] & (H['年'] >= 2017)].copy()
for y in YEARS:
    tr = H[(H['年'] < y) & H['初角'].notna()]; te = H[(H['年'] == y) & H['初角'].notna()]
    if not len(te): continue
    o = te[KEY + ['馬番', '年', 'n', '初角', '先頭', '先行']].copy()
    for vn, FE0 in (('base', FES), ('plus', FES + NEWF)):
        FE = [c for c in FE0 if c in tr and tr[c].nunique(dropna=True) >= 2]
        cat = [FE.index(c) for c in ['場c', '馬場c', '天候c', '性c'] if c in FE]
        for tgt in ('先頭', '先行'):
            m = HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.1, random_state=0, categorical_features=cat, **SMALL)
            m.fit(tr[FE], tr[tgt]); p = np.clip(m.predict_proba(te[FE])[:, 1], 1e-6, 1 - 1e-6); o[f'p{tgt}_{vn}'] = p
            yv = te[tgt].to_numpy()
            log(y, '年', vn, tgt, '材料', len(FE), '当て分け', round(float(-(yv * np.log(p) + (1 - yv) * np.log(1 - p)).mean()), 5))
    os.makedirs(f'{store}/data/exp', exist_ok=True)
    o.to_csv(f'{store}/data/exp/nk_tr2_pred_{y}.csv.gz', index=False)
log('できた')
