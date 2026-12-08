# BJ1 のくらべ：本当の馬場・天候（act）と、良・晴にした物（def）で、地方のAIの当たり方がどれだけ違うか（検証計画 BJ1）
import glob, numpy as np, pandas as pd
rng = np.random.default_rng(1208)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']
fs = sorted(glob.glob(f'{ST}/data/exp/nk_bj1_pred_*.csv.gz'))
print('年のファイル', [f[-11:-7] for f in fs])
X = pd.concat([pd.read_csv(f, dtype={k: str for k in K}) for f in fs], ignore_index=True)
X['馬番'] = pd.to_numeric(X['馬番'], errors='coerce')
Hd = pd.concat([pd.read_csv(f, dtype={k: str for k in K}, usecols=K + ['馬番', '逃げ型']) for f in sorted(glob.glob(f'{ST}/data/exp/nk_hdump_*.csv.gz'))], ignore_index=True)
Hd['馬番'] = pd.to_numeric(Hd['馬番'], errors='coerce'); X = X.merge(Hd.drop_duplicates(K + ['馬番']), on=K + ['馬番'], how='left')
X['期'] = np.where(X['年'] <= 2023, 'A', 'B'); X['重'] = X['馬場'].isin(['重', '不良'])
X['race'] = X['競馬場'] + X['競走年月日'] + X['レース番号']
eps = 1e-9
W = X[X['勝'] == 1].copy()
W['ll_act'] = -np.log(np.clip(W['pl_1_act'], eps, 1)); W['ll_def'] = -np.log(np.clip(W['pl_1_def'], eps, 1)); W['差'] = W['ll_def'] - W['ll_act']
for v in ('act', 'def'):
    p = np.clip(X['pl_3_' + v], eps, 1 - eps); X['l3_' + v] = -(X['3着内'] * np.log(p) + (1 - X['3着内']) * np.log(1 - p))
    X['順_' + v] = X.groupby('race')['pl_1_' + v].rank(ascending=False, method='first')

def dci(D, col):
    du, ix = np.unique(D['競走年月日'].to_numpy(), return_inverse=True)
    a = np.bincount(ix, D[col].to_numpy(float), len(du)); b = np.bincount(ix, None, len(du))
    Wt = rng.poisson(1.0, (2000, len(du))).astype(float); r = (Wt @ a) / (Wt @ b)
    return a.sum() / b.sum(), np.percentile(r, 2.5), np.percentile(r, 97.5)

for lab, m in (('全部のレース', W['競走年月日'].notna()), ('重・不良のレースだけ（数だけ）', W['重'])):
    print(f'\n■ {lab}')
    for g in ('A', 'B', 'AB'):
        Q = W[m & W['期'].isin(list(g))]; r, l, u = dci(Q, '差')
        XX = X[X['期'].isin(list(g)) & (X['重'] if lab.startswith('重') else True)]
        s = (f' {g if g != "AB" else "合わせ"}：{Q["race"].nunique():,}レース・1着の当て分け 本当 {Q["ll_act"].mean():.4f}／良・晴 {Q["ll_def"].mean():.4f}・差 {r:+.4f}（{l:+.4f}〜{u:+.4f}）'
             f'・3着内の当て分け {XX["l3_act"].mean():.4f}／{XX["l3_def"].mean():.4f}'
             f'・AIの1番手の1着 {XX.loc[XX["順_act"] == 1, "勝"].mean() * 100:.1f}%／{XX.loc[XX["順_def"] == 1, "勝"].mean() * 100:.1f}%'
             f'・上位3頭の3着内 {XX.loc[XX["順_act"] <= 3, "3着内"].mean() * 100:.1f}%／{XX.loc[XX["順_def"] <= 3, "3着内"].mean() * 100:.1f}%')
        print(s)
E = X[X['重'] & X['逃げ型'].astype(str).isin(['1', '1.0', 'True'])]
print(f'\n数だけ：重・不良の逃げ型 {len(E):,}頭・3着内 {E["3着内"].mean() * 100:.1f}%・見込み 本当 {E["pl_3_act"].mean() * 100:.1f}%／良・晴 {E["pl_3_def"].mean() * 100:.1f}%')
ok = all((W[W['期'] == g]['差'].mean() > 0) for g in 'AB') and dci(W, '差')[1] > 0
print('判断：', '当日の馬場で当たり方が良くなる（昼の見直しを入れる方へ）' if ok else '満たさない（朝のまま良・晴でよい）')
