# WN3：はっさくさんの2点の形（SH1・SH3）を、締切前のワイドのオッズで見る（検証計画 WN3。数だけ）
import glob, json, os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/boat-oriten/chiho/jra')
import jk_wide
ST = '/home/claude/chiho-keiba'
CAL = json.load(open('/home/claude/boat-oriten/chiho/an/wide_calib.json', encoding='utf-8'))
WD8 = dict(c=0.3397, a=0.5826, b=0.5940)
L = lambda p: np.log(p / (1 - p))
rows = []
for d in sorted(glob.glob(f'{ST}/data/daily/2026*')):
    day = os.path.basename(d); op = f'{d}/odds_snap.csv.gz'; pk = f'{ST}/data/picks/{day}.json'; pb = f'{d}/race_payback.csv.gz'
    if day < '20261112' or day > '20261208' or not (os.path.exists(op) and os.path.exists(pk) and os.path.exists(pb)): continue
    O = pd.read_csv(op, dtype=str, keep_default_na=False); O = O[O['賭式'] == 'ワイド'].copy()
    for c in ('発走まで分', '番号1', '番号2', 'オッズ', 'レース番号'): O[c] = pd.to_numeric(O[c], errors='coerce')
    O = O[O['発走まで分'] >= 1]; O = O[O['発走まで分'] == O.groupby(['競馬場', 'レース番号'])['発走まで分'].transform('min')]
    OD = {(pl, int(r), frozenset((int(a), int(b)))): o for pl, r, a, b, o in zip(O['競馬場'], O['レース番号'], O['番号1'], O['番号2'], O['オッズ']) if a == a and b == b and o == o}
    P = pd.read_csv(pb, dtype=str, keep_default_na=False); W = {}
    for i in (1, 2, 3):
        for pl, r, a, b, v in zip(P['競馬場'], P['レース番号'], P.get(f'ワイド組番{i}馬番1', ''), P.get(f'ワイド組番{i}馬番2', ''), P.get(f'ワイド払戻金{i}（円）', '')):
            a, b, v = pd.to_numeric(a, errors='coerce'), pd.to_numeric(b, errors='coerce'), pd.to_numeric(str(v).replace(',', ''), errors='coerce')
            if a == a and b == b and v == v: W.setdefault((pl, int(r)), {})[frozenset((int(a), int(b)))] = float(v)
    for r in json.load(open(pk, encoding='utf-8'))['レース']:
        k = (r['場'], int(r['R'])); w = W.get(k)
        if not w or len(w) != 3: continue
        hs = r['馬']; nums = [int(h['馬番']) for h in hs]; pos = {x: i for i, x in enumerate(nums)}
        p1 = np.array([h.get('p1', max(h['一着'], 0.5) / 100) for h in hs], float); p1 = p1 / p1.sum(); M = jk_wide.pairprob(p1, CAL['λ2'], CAL['λ3'])
        idx = {int(h['馬番']): (h['指数'] if h.get('指数') is not None else round(50 + 10 / np.log(2) * np.log(max(p1[i], 1e-4) * len(hs)))) for i, h in enumerate(hs)}; good = {int(h['馬番']): ('来やすい' in (h.get('型') or '')) for h in hs}
        order = sorted(nums, key=lambda x: -idx[x])
        bets = []
        if idx[order[0]] - idx[order[1]] >= 10 and good[order[0]]:
            for x in [x for x in order[1:] if idx[x] >= 55][:2]: bets.append(('SH1', order[0], x))
        if len(order) >= 3 and idx[order[2]] < 50 and (good[order[0]] or good[order[1]]):
            bets.append(('SH3', order[0], order[1]))
        for form, a, b in bets:
            o = OD.get((k[0], k[1], frozenset((a, b))))
            if o is None or o <= 0: continue
            q = float(np.interp(M[pos[a], pos[b]], CAL['見込み'], CAL['直した見込み']))
            bb = 1 / (1 + np.exp(-(WD8['c'] + WD8['a'] * L(q) + WD8['b'] * L(min(0.75 / o, 0.99)))))
            rows.append((day, form, f'{day}{k[0]}{k[1]}', q, bb, o, bb * o, w.get(frozenset((a, b)), 0.0)))
T = pd.DataFrame(rows, columns=['日', '形', 'レース', 'AI', '合わせ', 'オッズ', '値打ち', '払戻'])
print(f'{T["日"].nunique()}日')
for form in ('SH1', 'SH3'):
    S = T[T['形'] == form]
    def line(Q, lab): return f'  {lab}：{Q["レース"].nunique()}レース・{len(Q)}点・オッズの中ほど {Q["オッズ"].median():.1f}倍・AIの見込み {Q["AI"].mean()*100:.0f}%・合わせた見込み {Q["合わせ"].mean()*100:.0f}%・的中 {(Q["払戻"] > 0).mean()*100:.0f}%・戻り {Q["払戻"].sum() / (100 * len(Q)) * 100:.0f}%'
    print(f'■ {form}'); print(line(S, '全部'))
    if len(S): print(line(S[S['値打ち'] >= 0.9], '値打ち0.9以上')); print(line(S[S['値打ち'] < 0.9], '値打ち0.9未満'))
