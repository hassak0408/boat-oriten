# RT1 の切り替えの前の確かめ：12/11 の出馬表で、今の形（data/exp/picks）と足した形（data/exp/picks_rt1）の一覧をくらべる（検証計画 RT1 の手順 (2)）
import json, sys, numpy as np
ST = '/home/claude/chiho-keiba'; day = sys.argv[1] if len(sys.argv) > 1 else '20261211'
A = json.load(open(f'{ST}/data/exp/picks/{day}.json', encoding='utf-8')); B = json.load(open(f'{ST}/data/exp/picks_rt1/{day}.json', encoding='utf-8'))
ra = {(r['場'], int(r['R'])): r for r in A['レース']}; rb = {(r['場'], int(r['R'])): r for r in B['レース']}
print('レース', len(ra), len(rb), '同じ組' if set(ra) == set(rb) else '違う')


def lab(r):
    hs = sorted(r['馬'], key=lambda h: (-h['指数'], -h.get('p1', 0)))
    if len(hs) < 3: return '-', None
    if hs[0]['指数'] - hs[1]['指数'] >= 10: return '1頭抜け', hs[0]['馬番']
    if hs[2]['指数'] < 50: return '2頭抜け', hs[0]['馬番']
    return '拮抗', hs[0]['馬番']


d1 = []; di = []; top_ch = 0; lab_ch = []; typ_diff = 0; f_diff = 0; bad = 0
for k in sorted(ra):
    a, b = ra[k], rb[k]; ha = {h['馬番']: h for h in a['馬']}; hb = {h['馬番']: h for h in b['馬']}
    if set(ha) != set(hb): print('馬が違う', k); continue
    for n in ha:
        x, y = ha[n], hb[n]
        for c in ('一着', '三着内', '指数', 'p1'):
            if y.get(c) is None or (isinstance(y.get(c), float) and np.isnan(y[c])): bad += 1
        d1.append(abs(x['一着'] - y['一着'])); di.append(abs(x['指数'] - y['指数']))
        typ_diff += int((x.get('型') or '') != (y.get('型') or '')); f_diff += int(abs((x.get('f') or 0) - (y.get('f') or 0)) > 1e-6)
    sa, sb = sum(h['p1'] for h in b['馬']), sum(h['三着内'] for h in b['馬'])
    if abs(sa - 1) > 0.01: print('p1 の和', k, round(sa, 3))
    la, lb = lab(a), lab(b); top_ch += int(la[1] != lb[1])
    if la[0] != lb[0]: lab_ch.append((k, la[0], lb[0]))
print(f'馬 {len(d1)}頭：1着の％の動き 平均 {np.mean(d1):.2f}・最大 {max(d1)}ポイント／指数の動き 平均 {np.mean(di):.2f}・最大 {max(di)}／抜けた数字 {bad}')
print(f'型が変わった馬 {typ_diff}・f が変わった馬 {f_diff}（どちらも0のはず）')
print(f'指数1位が変わったレース {top_ch}／{len(ra)}・札が変わったレース {len(lab_ch)}：{lab_ch}')
