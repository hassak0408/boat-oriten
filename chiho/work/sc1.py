# SC1：地方の3連複の見込み（ハービル型、λ2・λ3 はワイドと同じ）が実際と合っているか（検証計画 SC1）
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
bands = [(0, .01), (.01, .02), (.02, .05), (.05, .10), (.10, .20), (.20, 1.01)]
bad = []
for lo, hi in bands:
    s = f' {lo*100:.0f}〜{hi*100:.0f}%：' if hi < 1 else f' {lo*100:.0f}%以上：'; side = {}
    for g in 'AB':
        m = (P >= lo) & (P < hi) & (per == g)
        du, ix = np.unique(D[m], return_inverse=True)
        a_ = np.bincount(ix, Y[m], len(du)); b_ = np.bincount(ix, P[m], len(du))
        W = rng.poisson(1.0, (2000, len(du))).astype(float); rr = (W @ a_) / (W @ b_)
        l, u = np.percentile(rr, 2.5), np.percentile(rr, 97.5)
        side[g] = ('上' if l > 1 else '下' if u < 1 else '') if a_.sum() >= 100 else 'x'
        s += f' {g} {m.sum():,}組・当たり {a_.sum():.0f}・見込み {P[m].mean()*100:.2f}%・実際 {Y[m].mean()*100:.2f}%・実際÷見込み {a_.sum()/b_.sum():.2f}（{l:.2f}〜{u:.2f}）／'
    print(s.rstrip('／'))
    if side['A'] in ('上', '下') and side['A'] == side['B']: bad.append(f'{lo*100:.0f}〜{hi*100:.0f}%（{side["A"]}）')
TP = pd.DataFrame(TOP, columns=['日', '年', '見込み', '当たり']); TP['期'] = np.where(TP['年'] <= 2023, 'A', 'B')
for g in 'AB':
    Q = TP[TP['期'] == g]; print(f' 数だけ：各レースで見込みがいちばん高い3連複 {g}：見込み {Q["見込み"].mean()*100:.1f}%・的中 {Q["当たり"].mean()*100:.1f}%')
print('判断：', '合っていない帯 ' + '、'.join(bad) if bad else 'どの帯も外れない（見込みどおり）')
