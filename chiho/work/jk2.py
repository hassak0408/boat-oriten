# JK2：騎手の腕（オッズとくらべた3着内の倍）の印は、次の年も当たるか（検証計画 JK2。決めごとは数える前に書いた：9efc213）
import glob, numpy as np, pandas as pd
rng = np.random.default_rng(1211)
ST = '/home/claude/chiho-keiba/jra/data'
num = lambda s: pd.to_numeric(s, errors='coerce')
H = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=['年月日', '場', 'R', '馬番', '騎手', '単勝オッズ', '人気', '着順'])
               for f in sorted(glob.glob(f'{ST}/20*/*_horses.csv.gz'))], ignore_index=True)
H = H[~H['騎手'].str.contains(',|円') & (H['騎手'].str.len() <= 10) & (H['騎手'] != '')].copy()
for c in ('単勝オッズ', '人気'): H[c] = num(H[c])
H = H[H['単勝オッズ'].notna()].drop_duplicates(['年月日', '場', 'R', '馬番']).copy()
H['着'] = num(H['着順']); H['勝'] = (H['着'] == 1).astype(int); H['3着内'] = (H['着'] <= 3).astype(int)
H['年'] = H['年月日'].str[:4].astype(int); H['n'] = H.groupby(['年月日', '場', 'R'])['馬番'].transform('size')
OB = [0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0, 1e9]
H['帯'] = pd.cut(H['単勝オッズ'], OB, right=False, labels=False); H['頭c'] = pd.cut(H['n'], [0, 10, 14, 16, 99], labels=False)


def base(X):
    X = X.copy()
    for c, b in (('勝', 'bw'), ('3着内', 'b3')): X[b] = X.groupby(['帯', '頭c'])[c].transform('mean')
    return X


def ci(Q, y, b):
    du, ix = np.unique(Q['年月日'].to_numpy(), return_inverse=True)
    a = np.bincount(ix, Q[y].to_numpy(float), len(du)); bb = np.bincount(ix, Q[b].to_numpy(float), len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ bb)
    return a.sum() / bb.sum(), np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)


res = {'来る': [], '来ない': []}; allT = []
for T in (2023, 2024, 2025, 2026):
    Wd = base(H[H['年'].isin([T - 2, T - 1])]); lab = {}
    for j, Q in Wd.groupby('騎手'):
        if len(Q) < 200: continue
        r, lo, hi = ci(Q, '3着内', 'b3')
        if r >= 1.10 and lo > 1: lab[j] = '来る'
        elif r <= 0.90 and hi < 1: lab[j] = '来ない'
    Te = base(H[H['年'] == T]); Te['印'] = Te['騎手'].map(lab).fillna(''); Te['T'] = T; allT.append(Te)
    s = f'{T}年（印は {T - 2}〜{T - 1}年で。来る {sum(v == "来る" for v in lab.values())}人・来ない {sum(v == "来ない" for v in lab.values())}人）：'
    for g in ('来る', '来ない', ''):
        Q = Te[Te['印'] == g]; r3 = ci(Q, '3着内', 'b3'); r1 = ci(Q, '勝', 'bw')
        if g: res[g].append(r3[0])
        s += f"{g or '印なし'} {len(Q):,}回 3着内 ×{r3[0]:.3f}（{r3[1]:.3f}〜{r3[2]:.3f}）・1着 ×{r1[0]:.3f}／"
    print(s)
    print('   来る：' + '・'.join(sorted(j for j, v in lab.items() if v == '来る')))
    print('   来ない：' + '・'.join(sorted(j for j, v in lab.items() if v == '来ない')))
A = pd.concat(allT, ignore_index=True)
for g, sg in (('来る', 1), ('来ない', -1)):
    Q = A[A['印'] == g]; r3 = ci(Q, '3着内', 'b3'); r1 = ci(Q, '勝', 'bw')
    years_ok = sum((x - 1) * sg > 0 for x in res[g])
    passed = (r3[1] > 1 if sg > 0 else r3[2] < 1) and years_ok >= 3
    print(f'4年合わせ {g}：{len(Q):,}回 3着内 ×{r3[0]:.3f}（{r3[1]:.3f}〜{r3[2]:.3f}）・1着 ×{r1[0]:.3f}（{r1[1]:.3f}〜{r1[2]:.3f}）・向きの合った年 {years_ok}/4 → {"出す" if passed else "出さない"}')
