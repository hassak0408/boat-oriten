# KS4：前走の馬体重（体の大きさ）と、斤量÷前走の馬体重（検証計画 KS4。決めごとは数える前に書いた）
import glob, numpy as np, pandas as pd
from nqbase import build, Fit, ST, K
D, _ = build()
H = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬番', '馬名', '生年月日', '馬体重', '負担重量']) for f in sorted(glob.glob(f'{ST}/data/race/20*/*horselist*.csv.gz'))], ignore_index=True)
H['馬番'] = pd.to_numeric(H['馬番'], errors='coerce'); H = H.drop_duplicates(K + ['馬番'], keep='last')
H['w'] = pd.to_numeric(H['馬体重'], errors='coerce'); H['斤'] = pd.to_numeric(H['負担重量'], errors='coerce')
H['馬'] = H['馬名'] + '|' + H['生年月日']; H = H.sort_values(['馬', '競走年月日', 'レース番号'])
H['前体重'] = H.groupby('馬')['w'].shift(1)
D = D.merge(H[K + ['馬番', '前体重', '斤']], on=K + ['馬番'], how='left'); F = Fit(D)
w = D['前体重'].to_numpy(); r = D['斤'].to_numpy() / w
lw = np.select([np.isnan(w), w < 420, w < 450, w < 480, w < 510], ['無い', '〜420', '420〜450', '450〜480', '480〜510'], '510〜')
lr = np.select([np.isnan(r), r < 0.11, r < 0.12, r < 0.13], ['無い', '〜0.11', '0.11〜0.12', '0.12〜0.13'], '0.13〜')
print('前走の馬体重がある馬', f'{(~np.isnan(w)).mean() * 100:.1f}%')
cw = ['〜420', '420〜450', '480〜510', '510〜', '無い']; cr = ['〜0.11', '0.12〜0.13', '0.13〜']
X = np.column_stack([(lw == c).astype(float) for c in cw] + [(lr == c).astype(float) for c in cr])
F.test(X, 'KS4 前走の馬体重＋斤量÷体重', cols=['体重' + c for c in cw] + ['斤量比' + c for c in cr])
F.ratio(lw, 'KS4 前走の馬体重'); F.ratio(lr, 'KS4 斤量÷前走の馬体重')
