"""中央のページの「見方」に書いてある数字を、新しいAI（検証計画 JN1・SQ1・AM1）の見込みで数え直す。見込みは jra_refit2.py と同じ（値は片方の期間で決めてもう片方に当てる）。
  抜けて強い（1着40%以上・2位の2倍以上）／太い線（3着内の見込みが次の馬と20ポイント以上離れている所）／おすすめ（ワイド1組目50%以上・馬連1組目30%以上）／荒れやすい・かたい（上位3頭の3着内の和）／
  1位から相手へ流すワイド／AIとオッズの比／1番手の1着率・1番人気・新馬／市場の型は別。使い方：cd /tmp/scr && python3 -I -W ignore jra_page_stats.py 走地 [朝a|朝x]（今のAIは 今 を付ける）"""
import glob, json, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/boat-oriten/chiho/jra'); import jra_refit2 as R, jk_wide
s = R.load(); new = '今' not in sys.argv; p, q = R.whole(s, R.KI[R.kata], 'p3_W') if new else R.whole(s, [], 'p3_new'); num = R.num; D = s.D; S = '/home/claude/chiho-keiba/jra'; Z = R.Z
PAY = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=['年月日', '場', 'R', '払戻']) for f in sorted(glob.glob(f'{S}/data/202[1-9]/*_races.csv.gz'))], ignore_index=True); PAY = {(a, b, str(int(c))): json.loads(d) if d else {} for a, b, c, d in PAY.itertuples(index=False) if c.isdigit()}
lam = json.load(open(f'{R.JR}/jra_wide_calib.json', encoding='utf-8')); CAL = {}
for t, u in (('A', 'B'), ('B', 'A')): _, pair, wide, *_ = Z.calibs(s, p, q, s.per == t, lam['λ2'], lam['λ3']); CAL[u] = (pair, wide)
st = np.r_[0, np.flatnonzero(np.diff(s.G)) + 1]; en = np.r_[st[1:], len(s.G)]; ba = D['競走年月日'].to_numpy(); pl = D['競馬場'].to_numpy(); rn = D['レース番号'].astype(str).to_numpy(); ch = s.ch; od = num(D['単勝オッズ']).to_numpy(); sinba = D['新馬'].to_numpy(); pop = s.pp; T = []; HL = []; LN = []
for a, b in zip(st, en):
    x = p[a:b] / p[a:b].sum(); z = q[a:b]; o = np.lexsort((-x, -z)); c = ch[a:b]; y3 = s.y3[a:b] > 0; per = s.per[a]; pair, wide = CAL[per]; P = PAY.get((ba[a], pl[a], rn[a]), {}); i1 = np.argsort(-x); ace = x[i1[0]] >= .4 and x[i1[0]] >= 2 * x[i1[1]]
    M = jk_wide.pairprob(x, lam['λ2'], lam['λ3']); iu = np.triu_indices(b - a, 1); w = np.interp(M[iu], wide['見込み'], wide['直した見込み']); k = int(np.argmax(M[iu])); i, j = iu[0][k], iu[1][k]; zz = z / z.sum(); Q = x[:, None] * zz[None, :] / (1 - zz[:, None]); Q = (Q + Q.T)[iu]; Q = Q / Q.sum(); kk = int(np.argmax(Q)); u, v = iu[0][kk], iu[1][kk]; qv = float(np.interp(Q[kk], pair['見込み'], pair['直した見込み']))
    wh = y3[i] and y3[j]; t3 = np.flatnonzero(y3); wp = 0.; L = P.get('ワイド') or []
    if wh and len(L) == 3 and len(t3) == 3:      # ワイドの払戻は 1-2着・1-3着・2-3着 の順
        r = np.argsort(c[t3]); m = {frozenset((t3[r[0]], t3[r[1]])): L[0], frozenset((t3[r[0]], t3[r[2]])): L[1], frozenset((t3[r[1]], t3[r[2]])): L[2]}; wp = m.get(frozenset((i, j)), 0)
    qh = c[u] <= 2 and c[v] <= 2; qp = (P.get('馬連') or [0])[0] if qh else 0; ln = [n for n in range(min(6, b - a - 1)) if z[o[n]] - z[o[n + 1]] >= .20]
    for n in ln: LN.append((per, n + 1, y3[o[n]], y3[o[n + 1]], set(o[:n + 1]) == set(t3) if n == 2 else np.nan))
    T.append(dict(per=per, 新馬=sinba[a], ace=ace, a1=c[i1[0]] == 1, a3=y3[i1[0]], w=w[k], wh=wh, wp=wp, qv=qv, qh=qh, qp=qp, sum3=z[o[:3]].sum(), in3=y3[o[:3]].sum(), w12=y3[o[0]] and y3[o[1]], top1=c[o[0]] == 1, top3=y3[o[0]], fav1=(c[pop[a:b] == 1] == 1).any(), fav3=y3[pop[a:b] == 1].any(), z1=z[o[0]], **{f'w{n}': y3[o[0]] and y3[o[1:n + 1]].any() for n in (1, 2, 3, 4)}))
T = pd.DataFrame(T); LN = pd.DataFrame(LN, columns=['per', 'n', '上', '下', '決']); pc = lambda v: f'{v * 100:.1f}'
for pr in ('A', 'B'):
    t = T[T['per'] == pr]; l = LN[LN['per'] == pr]; print('====', pr, len(t), 'レース'); e = t[t['ace']]; print('1番手（3着内の順）1着', pc(t['top1'].mean()), '3着内', pc(t['top3'].mean()), '｜1番人気', pc(t['fav1'].mean()), pc(t['fav3'].mean())); print('抜けて強い', f'{len(t) / max(len(e), 1):.1f}レースに1回', '1着', pc(e['a1'].mean()), '3着内', pc(e['a3'].mean()))
    print('太い線：すぐ上', pc(l['上'].mean()), 'すぐ下', pc(l['下'].mean()), '｜3位の下の線で上3頭が1〜3着', pc(l.loc[l['n'] == 3, '決'].mean()), int((l['n'] == 3).sum())); e = t[t['w'] >= .5]; f = t[t['qv'] >= .3]; print('おすすめ：ワイド', len(e), '的中', pc(e['wh'].mean()), '回収', round(e['wp'].mean(), 1), '｜馬連', len(f), '的中', pc(f['qh'].mean()), '回収', round(f['qp'].mean(), 1))
    for nm, e in (('1.25未満', t[t['sum3'] < 1.25]), ('ふつう', t[(t['sum3'] >= 1.25) & (t['sum3'] < 1.75)]), ('1.75以上', t[t['sum3'] >= 1.75])): print('  上位3頭の和', nm, '割合', pc(len(e) / len(t)), '見込み', round(e['sum3'].mean(), 2), '実際', round(e['in3'].mean(), 2), '0頭', pc((e['in3'] == 0).mean()), '上位2頭のワイド', pc(e['w12'].mean()))
    print('1位から流すワイド 1〜4点', [pc(t[f'w{n}'].mean()) for n in (1, 2, 3, 4)], '1位の3着内70%以上', [pc(t.loc[t['z1'] >= .7, f'w{n}'].mean()) for n in (1, 2, 3, 4)], int((t['z1'] >= .7).sum())); e = t[t['新馬'] == 1]; print('新馬 1番手の3着内', pc(e['top3'].mean()), '1番人気', pc(e['fav3'].mean()), len(e))
m = (1 / od); m = m / np.bincount(s.G, np.nan_to_num(m), s.N)[s.G]; r = p / m
for pr in ('A', 'B'):
    for nm, k in (('AIが人気の1.5倍以上', r >= 1.5), ('AIが人気の3分の2以下', r <= 2 / 3)): k = k & (s.per == pr) & np.isfinite(r); print(pr, nm, int(k.sum()), '実際÷AI', round(s.y1[k].sum() / p[k].sum(), 2), '実際÷人気', round(s.y1[k].sum() / m[k].sum(), 2))
