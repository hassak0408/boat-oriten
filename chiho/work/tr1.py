# TR1：地方の隊列（最初のコーナーの並び）の見込みの当たり方（検証計画 TR1。数だけ）
import glob, json, os, re, numpy as np, pandas as pd
from scipy.stats import spearmanr
ST = '/home/claude/chiho-keiba'

def parse(s):
    """コーナー通過順の文字を {馬番: 順} にする。かっこの組は同じ順（組の先頭の順）。"""
    pos, k = {}, 0
    for grp in re.findall(r'\(([^)]*)\)|(\d+)', s):
        nums = [int(x) for x in (grp[0].split(',') if grp[0] else [grp[1]]) if x.strip().isdigit()]
        for n in nums: pos[n] = k + 1
        k += len(nums)
    return pos

R = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in glob.glob(f'{ST}/data_all/race/20261[12]/00_*_racelist.csv.gz')], ignore_index=True)
C = {(a, b, int(c)): parse(s) for a, b, c, s in zip(R['競馬場'], R['競走年月日'], R['レース番号'], R['コーナー通過順1']) if s and c.isdigit()}
rows, rho = [], []
for f in sorted(glob.glob(f'{ST}/data/picks/2026????.json')):
    d = os.path.basename(f)[:8]
    if d < '20261117' or d > '20261207': continue
    for r in json.load(open(f, encoding='utf-8'))['レース']:
        pos = C.get((r['場'], d, int(r['R'])))
        if not pos: continue
        hs = [h for h in r['馬'] if int(h['馬番']) in pos]
        if len(hs) < 5: continue
        for h in hs: rows.append((d, r['場'], r['R'], h.get('脚質', ''), float(h.get('逃げ見込み') or 0), float(h.get('先行見込み') or 0), pos[int(h['馬番'])]))
        sc = [-(float(h.get('逃げ見込み') or 0) + float(h.get('先行見込み') or 0)) for h in hs]; ac = [pos[int(h['馬番'])] for h in hs]
        rr = spearmanr(sc, ac).correlation
        if rr == rr: rho.append(rr)
T = pd.DataFrame(rows, columns=['日', '場', 'R', '脚質', 'p先頭', 'p先行', '順'])
print(f'{T["日"].nunique()}日・{len(rho)}レース・{len(T)}頭')
for lab in ('逃げ', '先行'):
    Q = T[T['脚質'] == lab]; print(f' 「{lab}」の印 {len(Q)}頭：最初のコーナーで先頭 {(Q["順"] == 1).mean() * 100:.0f}%・3番手以内 {(Q["順"] <= 3).mean() * 100:.0f}%')
Q = T[~T['脚質'].isin(['逃げ', '先行'])]; print(f' 印なし {len(Q)}頭：先頭 {(Q["順"] == 1).mean() * 100:.0f}%・3番手以内 {(Q["順"] <= 3).mean() * 100:.0f}%')
print(f' 見込みの順と実際の並びの順位の相関（レースごとの平均）：{np.mean(rho):.2f}')
top = T.loc[T.groupby(['日', '場', 'R'])['p先頭'].idxmax()]
print(f' 各レースで逃げ見込みがいちばん高い馬：先頭 {(top["順"] == 1).mean() * 100:.0f}%・3番手以内 {(top["順"] <= 3).mean() * 100:.0f}%（{len(top)}レース）')
