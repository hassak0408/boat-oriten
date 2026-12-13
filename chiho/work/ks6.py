# KS6：体の大きさ×距離・性（検証計画 KS6。決めごとは数える前に書いた）
import glob, json, numpy as np, pandas as pd
from nqbase import build, Fit, ST, K
NF = json.load(open('/home/claude/boat-oriten/chiho/an/nar_fix.json', encoding='utf-8')); V = NF['体の大きさの直し']['値']
D, _ = build()
H = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬番', '馬名', '生年月日', '馬体重', '負担重量', '性']) for f in sorted(glob.glob(f'{ST}/data/race/20*/*horselist*.csv.gz'))], ignore_index=True)
H['馬番'] = pd.to_numeric(H['馬番'], errors='coerce'); H = H.drop_duplicates(K + ['馬番'], keep='last')
H['w'] = pd.to_numeric(H['馬体重'], errors='coerce'); H['斤'] = pd.to_numeric(H['負担重量'], errors='coerce')
H['馬'] = H['馬名'] + '|' + H['生年月日']; H = H.sort_values(['馬', '競走年月日', 'レース番号']); H['前体重'] = H.groupby('馬')['w'].shift(1)
RL = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['距離']) for f in sorted(glob.glob(f'{ST}/data/race/20*/*racelist*.csv.gz'))], ignore_index=True).drop_duplicates(K)
D = D.merge(H[K + ['馬番', '前体重', '斤', '性']], on=K + ['馬番'], how='left').merge(RL, on=K, how='left')
w = D['前体重'].to_numpy(); r = D['斤'].to_numpy() / w
lw = np.select([np.isnan(w), w < 420, w < 450, w < 480, w < 510], ['無い', '〜420', '420〜450', '450〜480', '480〜510'], '510〜')
lr = np.select([np.isnan(r), r < 0.11, r < 0.12, r < 0.13], ['無い', '〜0.11', '0.11〜0.12', '0.12〜0.13'], '0.13〜')
k = np.array([V.get('体重・' + a, 0.0) + V.get('斤量比・' + b, 0.0) for a, b in zip(lw, lr)])
p = D['p1'].to_numpy() * np.exp(k); p = p / pd.Series(p).groupby(D['g'].to_numpy()).transform('sum').to_numpy(); D['p1'] = p   # KS5 を掛けた後
F = Fit(D)
dist = pd.to_numeric(D['距離'], errors='coerce').to_numpy(); ld = np.where(dist <= 1400, '〜1400', '1401〜')
ls = np.where(D['性'].fillna('').str.contains('牝'), '牝', 'ほか')
WB = ['〜420', '420〜450', '480〜510', '510〜', '無い']
Xa = np.column_stack([((lw == b) & (ld == d)).astype(float) for b in WB for d in ('〜1400', '1401〜')] + [(ld == '〜1400').astype(float) * 0])
Xa = Xa[:, :-1]; ca = [f'{b}×{d}' for b in WB for d in ('〜1400', '1401〜')]
Xb = np.column_stack([((lw == b) & (ls == s)).astype(float) for b in WB for s in ('牝', 'ほか')]); cb = [f'{b}×{s}' for b in WB for s in ('牝', 'ほか')]
print('KS5 を掛けたあとの1着の当て分け A', round(float(-np.log(F.p[(F.y == 1) & (F.per == 'A')]).mean()), 5), 'B', round(float(-np.log(F.p[(F.y == 1) & (F.per == 'B')]).mean()), 5))
F.test(Xa, 'KS6(a) 体重帯×距離帯', cols=ca)
F.test(Xb, 'KS6(b) 体重帯×性', cols=cb)
F.ratio(np.char.add(np.char.add(lw.astype(str), '×'), ld.astype(str)), 'KS6(a)')
F.ratio(np.char.add(np.char.add(lw.astype(str), '×'), ls.astype(str)), 'KS6(b)')
