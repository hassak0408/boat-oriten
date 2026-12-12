# SG1：地方の出遅れ癖を、コーナー通過順の最初のコーナーの位置から見分ける（検証計画 SG1。決めごとは数える前に書いた：39cbf80）
import glob, re, numpy as np, pandas as pd
from nqbase import build, Fit, ST, K
RL = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + [f'コーナー通過順{i}' for i in range(1, 9)]) for f in sorted(glob.glob(f'{ST}/data/race/20*/*racelist*.csv.gz'))], ignore_index=True).drop_duplicates(K)
def first_pos(row):
    for i in range(1, 9):
        s = row[f'コーナー通過順{i}'].strip()
        if s: break
    else: return None
    pos, out = 0, {}
    for g, n in re.findall(r'\(([^)]*)\)|(\d+)', s.replace('（', '(').replace('）', ')')):
        nums = [int(v) for v in re.findall(r'\d+', g)] if g else [int(n)]
        for v in nums: out[v] = pos
        pos += len(nums)
    return out, pos
rows = []
for _, r in RL.iterrows():
    fp = first_pos(r)
    if not fp: continue
    out, n = fp
    if n < 5: continue
    for v, p in out.items(): rows.append((r['競馬場'], r['競走年月日'], r['レース番号'], v, p / (n - 1)))
C = pd.DataFrame(rows, columns=K + ['馬番', '初角率']); print('最初のコーナーの位置がある行', len(C))
HL = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬番', '馬名', '生年月日']) for f in sorted(glob.glob(f'{ST}/data/race/20*/*horselist*.csv.gz'))], ignore_index=True).drop_duplicates(K + ['馬番'], keep='last')
HL['馬番'] = pd.to_numeric(HL['馬番'], errors='coerce'); C = C.merge(HL, on=K + ['馬番'], how='inner')
C['馬'] = C['馬名'] + '|' + C['生年月日']; C = C.sort_values(['馬', '競走年月日', 'レース番号']).reset_index(drop=True)
g = C.groupby('馬', sort=False)['初角率']
C['前中'] = g.transform(lambda v: v.shift(1).rolling(5, min_periods=2).median())   # その走りの前の5走の真ん中（2走以上）
C['出遅れ'] = ((C['初角率'] >= 0.75) & (C['前中'] <= 0.5)).astype(float)
ge = C.groupby('馬', sort=False)['出遅れ']
C['前5回'] = ge.transform(lambda v: v.shift(1).rolling(5, min_periods=1).sum()); C['前1'] = ge.shift(1)
C['今の前中'] = g.transform(lambda v: v.shift(1).rolling(5, min_periods=2).median())
lab = np.select([C['前5回'] >= 2, (C['前1'] == 1) & (C['前5回'] == 1), C['今の前中'] >= 0.75], ['出遅れ癖', '前走だけ出遅れ', '後ろから'], 'ふつう')
C['区分'] = lab
print('出遅れの回数（全部の走り）', int(C['出遅れ'].sum()), f'（{C["出遅れ"].mean() * 100:.1f}%）')
# 癖の馬が次にまた出遅れる割合（その走りで「ふだん前」の条件を満たす馬だけ）
okp = C['前中'] <= 0.5
print('次にまた出遅れる割合：', {k: round(float(C.loc[(C['区分'] == k) & okp, '出遅れ'].mean() * 100), 1) for k in ('出遅れ癖', '前走だけ出遅れ', 'ふつう')})
D, _ = build(); C['馬番'] = pd.to_numeric(C['馬番'])
D = D.merge(C[K + ['馬番', '区分']], on=K + ['馬番'], how='left'); D['区分'] = D['区分'].fillna('ふつう'); F = Fit(D)
L = ['出遅れ癖', '前走だけ出遅れ', '後ろから']; X = np.column_stack([(D['区分'] == c).astype(float) for c in L])
F.test(X, 'SG1 出遅れの区分', cols=L); F.ratio(D['区分'].to_numpy(), 'SG1 1着')
p3 = D['p3'].to_numpy(); y3 = D['3着内'].to_numpy().astype(float)
T = pd.DataFrame({'c': D['区分'], 'per': F.per, 'y': y3, 'p': p3}).groupby(['c', 'per']).agg(頭=('y', 'size'), 来=('y', 'sum'), 見=('p', 'sum'))
T['実÷見'] = (T['来'] / T['見']).round(3); print('数だけ（SG1 3着内）'); print(T.reset_index().pivot(index='c', columns='per', values=['頭', '実÷見']).to_string())
C[K + ['馬番', '馬', '初角率', '出遅れ', '区分']].to_csv(f'{ST}/data/exp/sg1_start.csv.gz', index=False, compression='gzip')
