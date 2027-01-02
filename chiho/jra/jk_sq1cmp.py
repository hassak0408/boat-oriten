"""SQ1 の中央版のくらべ（検証計画。結果を見る前に置いた）。今の形＝JN1 で決めた形（木・HGB・着差・3着内用の木・NN・名前の NN）。新しい形＝それに、過去の走りを読む NN を足す（前からの2つの NN は残す）：(イ) 中央の走りだけの並び SQ、(ロ) 地方の走りも入れた並び SQM。重みは片方の期間で決めてもう片方に当てる。枠・偏り・帯の直しは掛けない（どの形にも同じように掛かる物）。
決めごと：3着内の差の95%幅の上の端が A・B とも0より下、かつ候補5つのうち両方の期間で下がった物が無い → 入れる（両方通ったら、悪い方の期間の3着内の差がいちばん大きい物）。NN・名前の NN を抜いた形、SQ と SQM を両方足した形は数字だけ。使い方：cd /tmp/scr && python3 -I -W ignore jk_sq1cmp.py"""
import sys, numpy as np
sys.path.insert(0, '/home/claude/boat-oriten/chiho/jra'); import jk_nt1cmp as J
C = J.rd('cr1_pred_20*.csv.gz'); N = J.rd('nt1_pred_20*.csv.gz'); Q = J.rd('sq1_pred_20*.csv.gz'); K = J.K0 + ['馬番']; D = C.merge(N[K + ['着', 'p3_W', 'p1_NN', 'p3_NN', 'p1_NA', 'p3_NA']], on=K, how='inner').merge(Q[K + ['p1_SQ', 'p3_SQ', 'p1_SQM', 'p3_SQM']], on=K, how='inner'); print('頭', len(C), len(Q), len(D)); s = J.setup(D); tr = ((s.per == 'A', s.per == 'B'), (s.per == 'B', s.per == 'A')); g = lambda c: s.D[c].to_numpy(float); print('年ごとの頭', s.D.groupby('年').size().to_dict()); h, mg = g('h_new'), g('mg_new')
f = lambda ns, t='': J.cross(s, J.X1(s, g('p1_new'), h, *[g(f'p1_{n}') for n in ns]), J.X3(s, g('p3_W'), h, mg, *[g(f'p3_{n}') for n in ns]), tr, t); now = f(['NN', 'NA'], '今'); y = s.D['年'].to_numpy()[np.r_[0, np.flatnonzero(np.diff(s.G)) + 1]]
for q, t in (('SQ', '(イ) 中央の走りを読む NN'), ('SQM', '(ロ) 地方の走りも入れて読む NN')):
    new = f(['NN', 'NA', q], q); s.cmp(f'【決めごと】中央：{t} を足した形 と JN1 の形', new, now); d = s.L3(new[1]) - s.L3(now[1]); print('  年ごとの3着内の差', {int(v): round(float(d[y == v].mean()), 5) for v in np.unique(y)})
for ns in (['NN', 'NA', 'SQ', 'SQM'], ['SQ'], ['NA', 'SQ'], ['NN', 'SQ']): s.cmp(f'中央：NN を {"・".join(ns)} にした形 と JN1 の形（数字だけ）', f(ns), now)
