"""JO1 の下ごしらえのくらべ（検証計画 JO1。結果を見る前に置いた）。2020年だけ。1着 ∝ 木^a×NN^g×NA^g×SQM^g、3着内 ∝ W^c×NN^k×NA^k×SQM^k。回数（8・12）は NN・NA・SQM でそろえる。重みは奇数の日と偶数の日で互いに決めて当てる。1着＋3着内の合計がいちばん小さい番号・回数を選ぶ（差が 0.0005 に届かなければ、番号の小さい方）。
使い方：cd /tmp/scr && python3 -I -W ignore jk_jo0cmp.py"""
import glob, os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/boat-oriten/chiho/jra'); import jk_nt1cmp as J
R = {}
for k in range(5):
    if not glob.glob(f'{J.ST}/jo0_pred_{k}.csv.gz'): continue
    s = J.setup(J.rd(f'jo0_pred_{k}.csv.gz')); odd = pd.factorize(s.D['競走年月日'], sort=True)[0] % 2 == 1; tr = ((odd, ~odd), (~odd, odd)); g = lambda c: s.D[c].to_numpy(float); w = s.y1 > 0; L = lambda o: (float(-np.log(np.clip(o[0][w], 1e-9, 1)).mean()), float(-(s.y3 * np.log(o[1]) + (1 - s.y3) * np.log(1 - o[1])).mean()))
    a = L(J.cross(s, J.X1(s, g('p1_木'), None), J.X3(s, g('p3_木'), None, None), tr)); print(f'番号{k}：レース {s.N} 木だけ 1着 {a[0]:.5f} 3着内 {a[1]:.5f}')
    for ep in (8, 12):
        if f'p1_NA{ep}' not in s.D: continue
        ns = [f'NN{ep}', f'NA{ep}'] + [f'SQM{ep}'] * (f'p1_SQM{ep}' in s.D); b = L(J.cross(s, J.X1(s, g('p1_木'), None, *[g('p1_' + n) for n in ns]), J.X3(s, g('p3_W'), None, None, *[g('p3_' + n) for n in ns]), tr, f'番号{k}・{ep}回')); R[(k, ep)] = (sum(b), *b); print(f'   番号{k}・{ep}回：1着 {b[0]:.5f} 3着内 {b[1]:.5f} 合計 {sum(b):.5f}')
if (0, 8) in R:
    z = R[(0, 8)]; print('今の形（番号0）との差'); [print('  ', k, f'1着 {v[1] - z[1]:+.5f} 3着内 {v[2] - z[2]:+.5f} 合計 {v[0] - z[0]:+.5f}') for k, v in R.items()]; m = min(v[0] for v in R.values()); print('選ぶ', next(k for k in sorted(R) if R[k][0] <= m + .0005))
