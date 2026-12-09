# SC2：地方の3連複の見込みの直しの表（検証計画 SC2）。2021〜23年で作り、2024〜26年で確かめる
import glob, json, numpy as np, pandas as pd
rng = np.random.default_rng(1209)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']
CAL = json.load(open('/home/claude/boat-oriten/chiho/an/wide_calib.json', encoding='utf-8')); l2, l3 = CAL['λ2'], CAL['λ3']
H = pd.concat([pd.read_csv(f, dtype={k: str for k in K}, usecols=K + ['馬番', '年', '3着内', 'pl_1_EV']) for f in sorted(glob.glob(f'{ST}/data/exp/nk_m6_pred_*.csv.gz'))], ignore_index=True)
H = H.dropna(subset=['pl_1_EV', '3着内'])
P, Y, D, TOP = [], [], [], []
for k, g in H.groupby(K, sort=False):
    n = len(g)
    if n < 4: continue
    y3 = g['3着内'].to_numpy() > 0
    if y3.sum() != 3: continue
    p = np.clip(g['pl_1_EV'].to_numpy(float), 1e-5, None); p = p / p.sum(); q = p ** l2; r = p ** l3; Q = q.sum(); R = r.sum()
    A = p[:, None] * q[None, :] / (Q - q[:, None]); np.fill_diagonal(A, 0)
    den = R - r[:, None, None] - r[None, :, None]
    T = A[:, :, None] * r[None, None, :] / np.where(den > 0, den, 1)
    ii = np.arange(n); T[ii, :, ii] = 0; T[:, ii, ii] = 0; T[ii, ii, :] = 0
    S = T + T.transpose(0, 2, 1) + T.transpose(1, 0, 2) + T.transpose(1, 2, 0) + T.transpose(2, 0, 1) + T.transpose(2, 1, 0)
    a, b, c = np.where((ii[:, None, None] < ii[None, :, None]) & (ii[None, :, None] < ii[None, None, :]))
    pr = S[a, b, c]; hit = y3[a] & y3[b] & y3[c]
    P.append(pr); Y.append(hit); D.append(np.full(len(pr), k[1])); TOP.append((k[1], int(g['年'].iloc[0]), float(pr.max()), bool(hit[np.argmax(pr)])))
P = np.concatenate(P); Y = np.concatenate(Y).astype(float); D = np.concatenate(D)
yr = pd.Series(D).str[:4].astype(int).to_numpy(); per = np.where(yr <= 2023, 'A', 'B')
print(f'{len(TOP):,}レース・{len(P):,}組。見込みの和 {P.sum():.0f}・当たり {Y.sum():.0f}')
from sklearn.isotonic import IsotonicRegression
A = per == 'A'; o = np.argsort(P[A], kind='stable'); pa = P[A][o]; ya = Y[A][o]
edges = np.linspace(0, len(pa), 41).astype(int)
xm = np.array([pa[edges[i]:edges[i + 1]].mean() for i in range(40)]); ym = np.array([ya[edges[i]:edges[i + 1]].mean() for i in range(40)]); wn = np.diff(edges)
iso = IsotonicRegression(increasing=True, out_of_bounds='clip').fit(xm, ym, sample_weight=wn); yf = iso.predict(xm)
xs = [0.0] + list(map(float, xm)) + [1.0]; ys = [0.0] + list(map(float, yf)) + [1.0]   # 上の端は (1, 1)。最初は最後の帯の値で止めていて、20%以上が無くなった（検証計画 SC2 の結果に書いた）
for i in range(1, len(ys)): ys[i] = max(ys[i], ys[i - 1])
C = np.interp(P, xs, ys)
print('表の点（直す前→直した後、5つおき）', [(round(a * 100, 2), round(b * 100, 2)) for a, b in list(zip(xs, ys))[::5]])
bands = [(0, .01), (.01, .02), (.02, .05), (.05, .10), (.10, .20), (.20, 1.01)]; ok = True
for lo, hi in bands:
    m = (C >= lo) & (C < hi) & (per == 'B')
    du, ix = np.unique(D[m], return_inverse=True)
    a_ = np.bincount(ix, Y[m], len(du)); b_ = np.bincount(ix, C[m], len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); rr = (W @ a_) / (W @ b_)
    l, u = np.percentile(rr, 2.5), np.percentile(rr, 97.5); ok = ok and (l <= 1 <= u)
    print(f' B（2024〜26）直した見込み {lo*100:.0f}〜{min(hi, 1)*100:.0f}%：{m.sum():,}組・当たり {a_.sum():.0f}・見込み {C[m].mean()*100:.2f}%・実際 {Y[m].mean()*100:.2f}%・実際÷見込み {a_.sum()/b_.sum():.2f}（{l:.2f}〜{u:.2f}）')
print('判断：', '合格（an/trio_calib.json に置く）' if ok else '不合格（表は使わない）')
if ok:
    json.dump({'λ2': l2, 'λ3': l3, '見込み': xs, '直した見込み': ys, '作り方': 'SC2：2021〜23年の5場の全部の3連複の組を40帯に分け、単調な当てはめ。2024〜26年で合い方を確かめた（chiho/work/sc2.py）'},
              open('/home/claude/boat-oriten/chiho/an/trio_calib.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
