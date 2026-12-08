# TR2 のくらべ：隊列の見込みに騎手の前に行く癖を足すと良くなるか（検証計画 TR2）
import glob, numpy as np, pandas as pd
rng = np.random.default_rng(1208)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']
X = pd.concat([pd.read_csv(f, dtype={k: str for k in K}) for f in sorted(glob.glob(f'{ST}/data/exp/nk_tr2_pred_*.csv.gz'))], ignore_index=True)
X['期'] = np.where(X['年'] <= 2023, 'A', 'B'); X['race'] = X['競馬場'] + X['競走年月日'] + X['レース番号']
for t in ('先頭', '先行'):
    for v in ('base', 'plus'):
        p = X[f'p{t}_{v}'].clip(1e-6, 1 - 1e-6); X[f'l{t}_{v}'] = -(X[t] * np.log(p) + (1 - X[t]) * np.log(1 - p))
    X[f'd{t}'] = X[f'l{t}_base'] - X[f'l{t}_plus']      # 正なら plus が良い

def dci(D, col):
    du, ix = np.unique(D['競走年月日'].to_numpy(), return_inverse=True)
    a = np.bincount(ix, D[col].to_numpy(float), len(du)); b = np.bincount(ix, None, len(du))
    Wt = rng.poisson(1.0, (2000, len(du))).astype(float); r = (Wt @ a) / (Wt @ b)
    return a.sum() / b.sum(), np.percentile(r, 2.5), np.percentile(r, 97.5)

res = {}
for g in ('A', 'B', 'AB'):
    Q = X[X['期'].isin(list(g))]; s = f' {g if g != "AB" else "合わせ"}：{Q["race"].nunique():,}レース・{len(Q):,}頭'
    for t in ('先頭', '先行'):
        r, l, u = dci(Q, f'd{t}'); res[(g, t)] = (r, l, u)
        s += f'／{t}の当て分け base {Q[f"l{t}_base"].mean():.5f}・plus {Q[f"l{t}_plus"].mean():.5f}・良くなった分 {r:+.5f}（{l:+.5f}〜{u:+.5f}）'
    for v in ('base', 'plus'):
        top = Q.loc[Q.groupby('race')[f'p先頭_{v}'].idxmax()]; res[(g, 'top', v)] = (top['初角'] == 1).mean() * 100
        s += f'／いちばん高い馬が先頭 {v} {res[(g, "top", v)]:.1f}%・3番手以内 {(top["初角"] <= 3).mean() * 100:.1f}%'
    print(s)
ok = all(res[(g, '先頭')][0] > 0 for g in 'AB') and res[('AB', '先頭')][1] > 0 and all(res[(g, 'top', 'plus')] >= res[(g, 'top', 'base')] - 0.5 for g in 'AB')
print('判断：', '採る（ページの逃げ見込み・先行見込みを plus に替える方へ）' if ok else '満たさない（今のまま）')
