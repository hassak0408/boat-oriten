# KS1〜KS3：騎手のその日の乗り鞍・同じ厩舎の2頭出し・冬の場（検証計画 KS1〜KS3。決めごとは数える前に書いた：5c8cc13・3488055）
import numpy as np, pandas as pd
from nqbase import build, Fit
D, HL = build(card_cols=('騎手名', '騎手所属', '調教師'))
F = Fit(D); print(f'{D["g"].nunique():,}レース・{len(D):,}頭')
# KS1：その日・その場の騎手の乗り鞍（出馬表の全部の行で数える）と、よその騎手
rides = HL.groupby(['競馬場', '競走年月日', '騎手名']).size().rename('鞍').reset_index()
D = D.merge(rides, on=['競馬場', '競走年月日', '騎手名'], how='left'); assert len(D) == len(F.p)
LOCAL = {'盛岡': {'岩手'}, '水沢': {'岩手'}, '園田': {'兵庫'}, '姫路': {'兵庫'}, '笠松': {'笠松', '愛知'}}
away = np.array([a not in LOCAL.get(v, set()) for v, a in zip(D['競馬場'], D['騎手所属'].fillna(''))])
k = D['鞍'].fillna(99).to_numpy()
lab1 = np.where(k <= 1, '1鞍', np.where(k <= 2, '2鞍', np.where(k <= 5, '3〜5鞍', '6鞍〜')))
X1 = np.column_stack([(lab1 == c).astype(float) for c in ('1鞍', '2鞍', '3〜5鞍')] + [away.astype(float)])
F.test(X1, 'KS1 騎手のその日の乗り鞍＋よその騎手', cols=['1鞍', '2鞍', '3〜5鞍', 'よその騎手'])
F.ratio(lab1, 'KS1 乗り鞍'); F.ratio(np.where(away, 'よその騎手', '地元の騎手'), 'KS1 騎手の所属')
# KS2：同じ厩舎の2頭出し
D['_t'] = D['調教師'].fillna('') + '|' + D['g'].astype(str)
cnt = HL.groupby(['競馬場', '競走年月日', 'レース番号', '調教師']).size().rename('厩数').reset_index()
D = D.merge(cnt, on=['競馬場', '競走年月日', 'レース番号', '調教師'], how='left'); assert len(D) == len(F.p)
top = D.groupby('_t')['p1'].transform('max') == D['p1']
multi = (D['厩数'].fillna(1) >= 2).to_numpy() & (D['調教師'].fillna('') != '').to_numpy()
lab2 = np.where(~multi, '1頭だけ', np.where(top, '2頭以上の上', '2頭以上の下'))
X2 = np.column_stack([(lab2 == c).astype(float) for c in ('2頭以上の上', '2頭以上の下')])
F.test(X2, 'KS2 同じ厩舎の2頭出し', cols=['上', '下']); F.ratio(lab2, 'KS2')
# KS3：場×季節ごとの、見込みの強さ（log p の傾き）と枠の群
mo = D['競走年月日'].astype(str).str[4:6].astype(int).to_numpy()
sea = np.select([np.isin(mo, [12, 1, 2, 3]), np.isin(mo, [4, 5, 6]), np.isin(mo, [7, 8, 9])], ['冬', '春', '夏'], '秋')
cell = D['競馬場'].to_numpy() + '・' + sea; cells = sorted(set(cell))
lp = np.log(F.p) - pd.Series(np.log(F.p)).groupby(F.G).transform('mean').to_numpy()
cols3, Xs = [], []
for c in cells:
    m = (cell == c).astype(float)
    Xs.append(m * lp); cols3.append(c + '・強さ')
    for w in ('内', '外'): Xs.append(m * (D['枠群'].to_numpy() == w)); cols3.append(c + '・' + w)
X3 = np.column_stack(Xs).astype(float)
F.test(X3, 'KS3 場×季節（見込みの強さ・枠）', cols=cols3)
c1 = np.where(F.p >= 0.3, '見込み30%以上', '30%未満'); F.ratio(np.char.add(np.char.add(cell.astype(str), '・'), c1.astype(str)), 'KS3 場×季節×見込みの帯')
