# KY1：型の「来やすさ」はどれぐらいか（検証計画 KY1。数えるだけ・判断なし。決め方は数える前に書いた）
import os, glob, json, numpy as np, pandas as pd
rng = np.random.default_rng(1210)
ST = '/home/claude/chiho-keiba'
ORD = ['かなり', '来やすい', 'ふつう', '来にくい']
BANDS = [(1, 1, '1番人気'), (2, 3, '2〜3番人気'), (4, 6, '4〜6番人気'), (7, 9, '7〜9番人気'), (10, 99, '10番人気〜')]
PER = [('O', '2018〜20'), ('A', '2021〜23'), ('B', '2024〜26')]


def prep(Z, th, popcap, hbins):
    Z = Z.dropna(subset=['人気', 'f']).copy()
    Z['人c'] = Z['人気'].clip(upper=popcap).astype(int); Z['頭c'] = pd.cut(Z['n'], hbins, labels=False)
    Z['型'] = np.select([Z['f'] >= th[1], Z['f'] >= th[0], Z['f'] <= th[2]], ['かなり', '来やすい', '来にくい'], 'ふつう')
    Z['期'] = np.select([Z['年'] <= 2020, Z['年'] <= 2023], ['O', 'A'], 'B')
    for c, b in (('勝', 'bw'), ('3着内', 'b3')):      # 同じ期間の「同じ人気の順×頭数の区分」の平均
        Z[b] = Z.groupby(['期', '頭c', '人c'])[c].transform('mean')
    return Z


def ratio(D, a, b):
    du, ix = np.unique(D['day'].to_numpy(), return_inverse=True)
    x = np.bincount(ix, D[a].to_numpy(float), len(du)); y = np.bincount(ix, D[b].to_numpy(float), len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ x) / (W @ y)
    return x.sum() / y.sum(), np.percentile(r, 2.5), np.percentile(r, 97.5)


def report(Z, name, extra_pm=False):
    print(f'\n==== {name}：{len(Z):,}頭・{Z["day"].nunique():,}日 ====')
    print('型の付く割合：' + '・'.join(f"{t} {(Z['型'] == t).mean()*100:.1f}%" for t in ORD))
    for t in ORD:
        Q = Z[Z['型'] == t]; s = []
        for g, nm in PER:
            R = Q[Q['期'] == g]; s.append(f"{nm} 1着×{R['勝'].sum() / R['bw'].sum():.2f}・3着内×{R['3着内'].sum() / R['b3'].sum():.2f}")
        w = ratio(Q, '勝', 'bw'); p3 = ratio(Q, '3着内', 'b3')
        pmx = f"／市場の見込み(pm)とくらべ 1着×{Q['勝'].sum() / Q['pm'].sum():.2f}" if extra_pm else ''
        print(f" {t}（{len(Q):,}頭）：" + '／'.join(s) + f"／9年 1着×{w[0]:.2f}（{w[1]:.2f}〜{w[2]:.2f}）・3着内×{p3[0]:.2f}（{p3[1]:.2f}〜{p3[2]:.2f}）{pmx}")
    print(' 人気の帯ごと（9年。実際の率 ／ 同じ人気の平均の率）')
    for lo, hi, bn in BANDS:
        B = Z[Z['人気'].between(lo, hi)]; s = []
        for t in ORD:
            Q = B[B['型'] == t]
            if len(Q) < 30: s.append(f"{t} {len(Q)}頭"); continue
            s.append(f"{t} {len(Q):,}頭 1着 {Q['勝'].mean()*100:.1f}/{Q['bw'].mean()*100:.1f}% 3着内 {Q['3着内'].mean()*100:.1f}/{Q['b3'].mean()*100:.1f}%")
        print(f'  {bn}：' + '｜'.join(s))
    print(' 型の馬の人気の散らばり：')
    for t in ORD:
        Q = Z[Z['型'] == t]
        print(f'  {t}：' + '・'.join(f"{bn} {Q['人気'].between(lo, hi).mean()*100:.0f}%" for lo, hi, bn in BANDS))
    return Z


K = ['競馬場', '競走年月日', 'レース番号']
N = pd.concat([pd.read_csv(f'{ST}/data/exp/nk_z2r_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '年', 'n', '勝', '3着内', '人気', 'pm', 'f']) for y in range(2018, 2027)], ignore_index=True)
N['day'] = N['競走年月日']
N = report(prep(N, (0.2964, 0.4217, -0.8271), 11, [0, 8, 10, 12, 99]), '地方5場', extra_pm=True)

J = pd.concat([pd.read_csv(f'{ST}/jra/exp/z2r_pred_{y}.csv.gz', usecols=['年月日', '場', 'R', '馬番', '年', 'n', '勝', '3着内', '人気', 'pm', 'f']) for y in range(2018, 2027)], ignore_index=True)
J['day'] = J['年月日'].astype(str)
report(prep(J, (0.165, 0.2269, -0.2528), 13, [0, 10, 14, 16, 99]), '中央', extra_pm=True)

# 前向き（地方）：11/18〜の一覧の型 × 確定の人気・着順。平均は 2024〜26年の「同じ人気の順×頭数の区分」
base = N[N['期'] == 'B'].groupby(['頭c', '人c'])[['勝', '3着内']].mean()
TAGS = {'市場よりかなり来やすい型': 'かなり', '市場より来やすい型': '来やすい', '市場より来にくい型': '来にくい'}
rows = []
for f in sorted(glob.glob(f'{ST}/data/picks/2???????.json')):
    day = os.path.basename(f)[:8]
    hp = f'{ST}/data/daily/{day}/race_horselist.csv.gz'
    if day < '20261118' or not os.path.exists(hp): continue
    H = pd.read_csv(hp, dtype=str, keep_default_na=False)
    res = {}
    for k, g in H.groupby(['競馬場', 'レース番号']):
        fin = pd.to_numeric(g['着順'], errors='coerce'); pop = pd.to_numeric(g['人気'], errors='coerce'); ban = pd.to_numeric(g['馬番'], errors='coerce')
        ok = fin.notna() & pop.notna()
        if ok.sum() < 5: continue
        res[(k[0], int(k[1]))] = (dict(zip(ban[ok], fin[ok])), dict(zip(ban[ok], pop[ok])), int(ok.sum()))
    for r in json.load(open(f, encoding='utf-8')).get('レース', []):
        k = (r['場'], int(r['R']))
        if k not in res: continue
        fin, pop, n = res[k]
        for h in r['馬']:
            b = h['馬番']
            if b not in fin: continue
            rows.append((day, TAGS.get(h.get('型') or '', 'ふつう'), int(fin[b] == 1), int(fin[b] <= 3), pop[b], n))
F = pd.DataFrame(rows, columns=['day', '型', '勝', '3着内', '人気', 'n'])
F['人c'] = F['人気'].clip(upper=11).astype(int); F['頭c'] = pd.cut(F['n'], [0, 8, 10, 12, 99], labels=False)
F = F.join(base.rename(columns={'勝': 'bw', '3着内': 'b3'}), on=['頭c', '人c'])
print(f"\n==== 地方5場 前向き（一覧に出した型。{F['day'].min()}〜{F['day'].max()}・{F['day'].nunique()}日・{len(F):,}頭） ====")
for t in ORD:
    Q = F[F['型'] == t]
    print(f" {t}（{len(Q)}頭）：1着 {int(Q['勝'].sum())}（平均どおりなら {Q['bw'].sum():.1f}、×{Q['勝'].sum() / Q['bw'].sum():.2f}）・3着内 {int(Q['3着内'].sum())}（{Q['b3'].sum():.1f}、×{Q['3着内'].sum() / Q['b3'].sum():.2f}）")

# 数だけ（数える前には書いていない）：地方5場の、型×人気の帯の単勝の戻りと、勝ったときの払戻の平均（同じ人気でも、型の馬はオッズが低めか）
T = pd.concat([pd.read_csv(f'{ST}/data/exp/nk_z2r_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '単']) for y in range(2018, 2027)], ignore_index=True)
N = N.merge(T, on=K + ['馬番'], how='left'); N['単払'] = np.where(N['勝'] == 1, N['単'].fillna(0), 0.0)
print('\n==== 地方5場 数だけ：単勝の戻り／勝ったときの払戻の平均（9年） ====')
for lo, hi, bn in BANDS:
    B = N[N['人気'].between(lo, hi)]
    print(f'  {bn}：' + '｜'.join(f"{t} 戻り {B.loc[B['型'] == t, '単払'].sum() / (100 * max((B['型'] == t).sum(), 1)) * 100:.0f}%・勝ち {B.loc[(B['型'] == t) & (B['勝'] == 1), '単'].mean():.0f}円" for t in ORD))
