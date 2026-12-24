# WN4：ワイド2点の軸を、指数の1位から1番人気に替えると当たりが増えるか（検証計画 WN4。決めごとは数える前に書いた）。読み込みは wn1.py と同じ
import os, re, numpy as np, pandas as pd
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wn1.py'), encoding='utf-8').read()
exec(compile(src[:src.index('RULES = [')], 'wn1_head', 'exec'))
rows = []
for k, g in H.groupby(K, sort=False):
    w = W.get(k)
    if w is None or len(g) < 5: continue
    num = g['馬番'].to_numpy(); p1 = g['pl_1_EV'].to_numpy(); p3 = g['pl_3_EV'].to_numpy(); pop = g['人気'].to_numpy()
    if np.isnan(pop).any(): continue
    o = list(np.lexsort((-p3,))); a0 = int(np.argmax(p1)); a1 = int(np.argmin(pop))
    n = len(num); q = p1 / p1.sum(); s = np.sort(q)[::-1]; gap = 10 / np.log(2) * np.log(s[0] / s[1])
    def two(ax):
        pk = [j for j in o if j != ax][:2]; ys = [w.get(frozenset((int(num[ax]), int(num[j]))), 0.0) for j in pk]
        return sum(ys), int(any(y > 0 for y in ys))
    (y0, h0), (y1, h1) = two(a0), two(a1)
    in3 = {x for c in w for x in c}        # ワイドの払戻がある組の馬＝3着内
    rows.append((k[1], int(g['年'].iloc[0]), y0, h0, y1, h1, int(a0 != a1), gap, int(int(num[a0]) in in3), int(int(num[a1]) in in3)))
R = pd.DataFrame(rows, columns=['日', '年', 'y0', 'h0', 'y1', 'h1', '替わる', '差', 'a0_3', 'a1_3']); R['期'] = np.where(R['年'] <= 2023, 'A', 'B')
def ci(D):
    du, ix = np.unique(D['日'].to_numpy(), return_inverse=True); f = lambda v: np.bincount(ix, v.astype(float), len(du))
    dh, dy, m = f((D['h1'] - D['h0']).to_numpy()), f((D['y1'] - D['y0']).to_numpy()), f(np.ones(len(D)))
    Wt = np.random.default_rng(1224).poisson(1.0, (2000, len(du))).astype(float); H_, Y_ = (Wt @ dh) / (Wt @ m) * 100, (Wt @ dy) / (Wt @ m) / 2
    pc = lambda v: f'（{np.percentile(v, 2.5):+.1f}〜{np.percentile(v, 97.5):+.1f}）'
    return f'当たりの差 {dh.sum() / m.sum() * 100:+.2f}{pc(H_)}・戻りの差 {dy.sum() / m.sum() / 2:+.2f}{pc(Y_)}'
def show(nm, D):
    print(f'■ {nm}')
    for g in ('A', 'B', 'AB'):
        Q = D[D['期'].isin(list(g))]
        print(f'  {g:>2} {len(Q):,}レース・軸が替わる {Q["替わる"].mean() * 100:.0f}% ／ 今 当たり {Q["h0"].mean() * 100:.1f}%・戻り {Q["y0"].mean() / 2:.1f}%・軸の3着内 {Q["a0_3"].mean() * 100:.1f}% ／ 1番人気の軸 当たり {Q["h1"].mean() * 100:.1f}%・戻り {Q["y1"].mean() / 2:.1f}%・軸の3着内 {Q["a1_3"].mean() * 100:.1f}% ／ {ci(Q)}')
show('全部', R); show('① 軸が替わるレースだけ', R[R['替わる'] == 1])
show('② 1頭抜け（差10以上）', R[R['差'] >= 10]); show('② それ以外', R[R['差'] < 10])
show('② 1頭抜けで軸が替わる', R[(R['差'] >= 10) & (R['替わる'] == 1)]); show('② それ以外で軸が替わる', R[(R['差'] < 10) & (R['替わる'] == 1)])
# ④ ページの「拮抗」（1位と2位の差が10未満で、指数の3位が50以上）だけ。指数は SH1・NK1 と同じ作り方（ページの式で作り、1を引いて丸める）
rows = []
for k, g in H.groupby(K, sort=False):
    w = W.get(k)
    if w is None or len(g) < 5: continue
    pop = g['人気'].to_numpy()
    if np.isnan(pop).any(): continue
    q = g['pl_1_EV'].to_numpy(); q = q / q.sum(); ix = np.sort(np.round(np.clip(50 + 10 / np.log(2) * np.log(np.clip(q, 1e-4, 1) * len(q)) - 1, 0, 100)))[::-1]
    rows.append(0 if ix[0] - ix[1] >= 10 else (2 if ix[2] < 50 else 1))
R['形'] = rows
show('④ 拮抗', R[R['形'] == 1]); show('④ 拮抗で軸が替わる', R[(R['形'] == 1) & (R['替わる'] == 1)]); show('④ 2頭抜け', R[R['形'] == 2])
