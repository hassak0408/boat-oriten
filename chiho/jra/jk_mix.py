"""中央：オッズ（確定の単勝）にAIの1着の見込みを足すと、勝ち馬の当て分けが良くなるか（数字だけ。はっさくさんの狙い「オッズと来る見込みをくらべて、歪みのある所を狙う」に、AIがどれだけ役に立つかの目安）。
合わせた見込み ∝ オッズの見込み^a × AIの1着^b。重みは片方の期間（2021〜23／2024〜26）で決めてもう片方に当てる。AIの側も、あとの直しまで期間の外で決めた値（jra_refit2.whole）。
使い方：cd /tmp/scr && python3 -I -W ignore jk_mix.py [走]（走＝過去の走りを読む NN の形もくらべる。sq1_pred がある時）"""
import sys, numpy as np
sys.path.insert(0, '/home/claude/boat-oriten/chiho/jra'); import jra_refit2 as R, jk_nt1cmp as J
if __name__ == '__main__':
    R.kata = '走' if '走' in sys.argv else '両'; s = R.load(); od = s.D['単勝オッズ'].to_numpy(float); m = s.n1(1 / od); A, B = s.per == 'A', s.per == 'B'; w = s.y1; F = [('木だけ（1/2 まで）', [], 'p3_new'), ('JN1', ['NN', 'NA'], 'p3_W')] + ([('走りを読む', ['NN', 'NA', 'SQ'], 'p3_W'), ('地方の走りも読む', ['NN', 'NA', 'SQM'], 'p3_W')] if R.kata == '走' else [])
    def mix(ps):
        X = np.column_stack([np.log(m)] + [np.log(np.clip(p, 1e-9, 1)) for p in ps]); p = np.empty(len(m)); W = []; st = np.r_[0, np.flatnonzero(np.diff(s.G)) + 1]
        for t, u in ((A, B), (B, A)): c = J.fit1(s, X, t); z = X @ c; x = s.n1(np.exp(z - np.maximum.reduceat(z, st)[s.G])); p[u] = x[u]; W.append(np.round(c, 3).tolist())
        return p, W
    b, W = mix([]); print('オッズだけ 重み', W, '1着の当て分け', round(s.L1(b).mean(), 5))
    for nm, k, t in F:
        p, W = mix([R.whole(s, k, t)[0]]); d = s.L1(p) - s.L1(b); ev = p * od; print(f'オッズ＋{nm} 重み', W, '差（A・B。95%幅）', [tuple(round(float(v), 5) for v in s.ci(d, x)) for x in 'AB'], '見込み×オッズが1以上', ' ｜ '.join(f'{((s.per == x) & (ev >= 1)).sum()}点 戻り{(w * od)[(s.per == x) & (ev >= 1)].mean() * 100 if ((s.per == x) & (ev >= 1)).any() else 0:.0f}%' for x in 'AB'))
