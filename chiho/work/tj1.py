# TJ1：当日の馬体重の増減は、朝の AI（KS5 込み）の外に残っているか（検証計画 TJ1。決めごとは数える前に書いた）
import glob, json, numpy as np, pandas as pd
from nqbase import build, Fit, ST, K
AN = '/home/claude/boat-oriten/chiho/an'; V = json.load(open(f'{AN}/nar_fix.json', encoding='utf-8'))['体の大きさの直し']['値']
D, _ = build()
H = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬番', '馬名', '生年月日', '馬体重', '負担重量']) for f in sorted(glob.glob(f'{ST}/data/race/20*/*horselist*.csv.gz'))], ignore_index=True)
H['馬番'] = pd.to_numeric(H['馬番'], errors='coerce'); H = H.drop_duplicates(K + ['馬番'], keep='last')
H['w'] = pd.to_numeric(H['馬体重'], errors='coerce'); H['斤'] = pd.to_numeric(H['負担重量'], errors='coerce')
H['馬'] = H['馬名'] + '|' + H['生年月日']; H = H.sort_values(['馬', '競走年月日', 'レース番号']); H['前体重'] = H.groupby('馬')['w'].shift(1)
D = D.merge(H[K + ['馬番', 'w', '前体重', '斤']], on=K + ['馬番'], how='left')
w0 = D['前体重'].to_numpy(); r = D['斤'].to_numpy() / w0
lw = np.select([np.isnan(w0), w0 < 420, w0 < 450, w0 < 480, w0 < 510], ['無い', '〜420', '420〜450', '450〜480', '480〜510'], '510〜')
lr = np.select([np.isnan(r), r < 0.11, r < 0.12, r < 0.13], ['無い', '〜0.11', '0.11〜0.12', '0.12〜0.13'], '0.13〜')
k = np.array([V.get('体重・' + a, 0.0) + V.get('斤量比・' + b, 0.0) for a, b in zip(lw, lr)])
G = D['g'].to_numpy(); p = D['p1'].to_numpy() * np.exp(k); D['p1'] = p / np.bincount(G, p, G.max() + 1)[G]      # 本番と同じく KS5 を掛ける
F = Fit(D)
d = D['w'].to_numpy() - w0
lab = np.select([np.isnan(d), d <= -10, d <= -4, d <= 3, d <= 9], ['無い', '〜−10', '−9〜−4', '−3〜+3', '+4〜+9'], '+10〜')
cols = ['〜−10', '−9〜−4', '+4〜+9', '+10〜', '無い']
X = np.column_stack([(lab == c).astype(float) for c in cols])
print(f'{D["g"].nunique():,}レース・{len(D):,}頭・帯', pd.Series(lab).value_counts().to_dict())
F.test(X, 'TJ1 当日の馬体重の増減', cols=cols)
F.ratio(lab, 'TJ1 当日の増減')
