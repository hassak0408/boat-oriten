# HC2：中央のページに「荒れやすさ」を出す（検証計画 HC2。決めごとは数える前に書いた：421dfbf）
import numpy as np, pandas as pd
src = open('hc1.py', encoding='utf-8').read(); exec(src[:src.index('def tab(')])
rk = pd.Series(P3).groupby(G).rank(ascending=False, method='first').values
R2 = pd.DataFrame({'g': G, 'per': per, 'e': np.where(rk <= 3, P3, 0.0), 'a': ((rk <= 3) & (y3 == 1)).astype(int), 'w': ((rk <= 2) & (y3 == 1)).astype(int)}).groupby(['g', 'per']).agg(E=('e', 'sum'), 来=('a', 'sum'), w2=('w', 'sum')).reset_index()
lo, hi = [round(np.percentile(R2['E'], q) * 20) / 20 for q in (20, 80)]
print('Eの20%点・80%点（0.05に丸め）', lo, hi, '／ Eの分布', R2['E'].describe().round(3).to_dict())
R2['印'] = np.where(R2['E'] < lo, '荒れやすい', np.where(R2['E'] >= hi, 'かたい', 'ふつう'))
T = R2.groupby(['印', 'per']).agg(レース=('g', 'size'), E平均=('E', 'mean'), 実際=('来', 'mean'), 一頭も来ない=('来', lambda v: (v == 0).mean()), ワイド上位2頭=('w2', lambda v: (v == 2).mean())).round(3)
print(T.to_string())
ok = ((T['実際'] - T['E平均']).abs() <= 0.05).all(); print('判断：', 'ページに出す' if ok else '出さない（外れた印の分け方を見直す）')
print('中日新聞杯の E', round(0.57 + 0.40 + 0.31, 2), '→', '荒れやすい' if 1.28 < lo else 'かたい' if 1.28 >= hi else 'ふつう')
