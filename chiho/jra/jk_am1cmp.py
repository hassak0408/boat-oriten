"""AM1 のくらべ（検証計画「中央：朝の条件で数え直す」。結果を見る前に置いた）。見込みは jk_am1.py の am1_pred。
今の本番の形＝順の木・HGB・着差。新しい形＝それに 3着内用の木・NN・名前の NN・地方の走りも入れて読む NN（SQM）。r＝本当の馬場・天候、a＝良・晴に替える（朝と同じ）、x＝木と HGB は a、NN 3つは馬場・天候の材料なしで学ぶ。
重みは片方の期間で決めてもう片方に当てる（同じ条件どうしで決める）。枠・偏り・帯の直しは掛けない。
決めごと：(1) a の新しい形と a の今の形、(2) x の新しい形と a の今の形：3着内の差の95%幅の上の端が A・B とも0より下、かつ候補5つのうち両方の期間で下がった物が無い → 入れてよい。(3) 両方よければ、1着＋3着内の合計が A・B とも良い方。分かれたら a（今の作りのまま）。
使い方：cd /tmp/scr && python3 -I -W ignore jk_am1cmp.py"""
import sys, numpy as np
sys.path.insert(0, '/home/claude/boat-oriten/chiho/jra'); import jk_nt1cmp as J
D = J.rd('am1_pred_20*.csv.gz'); s = J.setup(D); tr = ((s.per == 'A', s.per == 'B'), (s.per == 'B', s.per == 'A')); g = lambda c: s.D[c].to_numpy(float); print('頭', len(D), len(s.D), '年ごと', s.D.groupby('年').size().to_dict()); NNS = ('NN', 'NA', 'SQM')
old = lambda t: J.cross(s, J.X1(s, g(f'p1_木{t}'), g(f'h_{t}')), J.X3(s, g(f'p3_木{t}'), g(f'h_{t}'), g(f'mg_{t}')), tr, f'今 {t}'); new = lambda t, u: J.cross(s, J.X1(s, g(f'p1_木{t}'), g(f'h_{t}'), *[g(f'p1_{n}{u}') for n in NNS]), J.X3(s, g(f'p3_W{t}'), g(f'h_{t}'), g(f'mg_{t}'), *[g(f'p3_{n}{u}') for n in NNS]), tr, f'新 {u}')
R = {'今r': old('r'), '今a': old('a'), '新r': new('r', 'r'), '新a': new('a', 'a'), '新x': new('a', 'x')}; fr = s.y1 > 0; y = s.D['年'].to_numpy()[np.r_[0, np.flatnonzero(np.diff(s.G)) + 1]]


def L(o, m): return float(-np.log(np.clip(o[0][fr & m], 1e-9, 1)).mean()), float(-(s.y3 * np.log(o[1]) + (1 - s.y3) * np.log(1 - o[1]))[m].mean())


print('==== 1着・3着内の当て分け（小さいほど良い）')
for k, o in R.items(): print('  ', k, {p: [round(v, 5) for v in L(o, s.per == p)] for p in 'AB'})
s.cmp('【決めごと1】中央：朝の条件（良・晴）の 新しい形 と 今の形', R['新a'], R['今a']); s.cmp('【決めごと2】中央：NN を馬場・天候なしで学んだ 新しい形 と 今の形（良・晴）', R['新x'], R['今a']); s.cmp('【決めごと3】中央：馬場・天候なしで学んだ形 と 良・晴に替える形（新しい形どうし）', R['新x'], R['新a'])
s.cmp('数字だけ：これまでの数え方（本当の馬場・天候）の 新しい形 と 今の形', R['新r'], R['今r']); s.cmp('数字だけ：新しい形で、本当の馬場・天候が分かる時 と 良・晴とみなす時', R['新r'], R['新a']); s.cmp('数字だけ：今の形で、本当の馬場・天候が分かる時 と 良・晴とみなす時', R['今r'], R['今a'])
for a, b in (('新a', '今a'), ('新x', '今a'), ('新x', '新a')): d = s.L3(R[a][1]) - s.L3(R[b][1]); print(a, 'と', b, '年ごとの3着内の差', {int(v): round(float(d[y == v].mean()), 5) for v in np.unique(y)})
