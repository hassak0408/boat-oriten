# NK1：レースの形の札「1頭抜け・2頭抜け・拮抗」の当たり方（検証計画 NK1。数だけ。決め方は数える前に書いた：b6c3ab7）
import os, glob, json, numpy as np, pandas as pd
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']; UP = 0.2964


def label(idx, p1):
    """idx・p1：レースの馬の指数と1着の見込み（配列）。返す：(札, 並び, 相手)"""
    order = list(np.lexsort((-p1, -idx)))
    if len(order) < 3: return None, order, []
    if idx[order[0]] - idx[order[1]] >= 10: return '1頭抜け', order, [j for j in order[1:] if idx[j] >= 55][:2]
    if idx[order[2]] < 50: return '2頭抜け', order, [order[1]]
    return '拮抗', order, [order[1]]


def wide_map(P):
    W = {}
    for i in (1, 2, 3):
        col = lambda c: P[c] if c in P.columns else pd.Series('', index=P.index)
        a = pd.to_numeric(col(f'ワイド組番{i}馬番1'), errors='coerce'); b = pd.to_numeric(col(f'ワイド組番{i}馬番2'), errors='coerce')
        v = pd.to_numeric(col(f'ワイド払戻金{i}（円）').astype(str).str.replace(',', ''), errors='coerce'); ok = a.notna() & b.notna() & v.notna()
        for k1, k2, k3, aa, bb, vv in zip(P.loc[ok, '競馬場'], P.loc[ok, '競走年月日'], P.loc[ok, 'レース番号'], a[ok], b[ok], v[ok]):
            W.setdefault((k1, k2, str(int(float(k3)))), {})[frozenset((int(aa), int(bb)))] = float(vv)
    return W


def count(rows, name, ndays):
    R = pd.DataFrame(rows, columns=['期', '札', '1着', '3着内', 'ワイド', '点', '型', '払戻'])
    print(f'\n==== {name} ====')
    for lab in ('1頭抜け', '2頭抜け', '拮抗'):
        s = f' {lab}：'
        for g in sorted(R['期'].unique()):
            Q = R[(R['期'] == g) & (R['札'] == lab)]; T = R[R['期'] == g]
            if not len(Q): s += f'{g} 0／'; continue
            q = Q[Q['点'] > 0]; qy = q[q['型'] == 1]
            s += (f"{g} {len(Q) / len(T) * 100:.0f}%（1日 {len(Q) / ndays[g]:.1f}）・1位の1着 {Q['1着'].mean() * 100:.1f}%・3着内 {Q['3着内'].mean() * 100:.1f}%・"
                  f"ワイド {q['ワイド'].mean() * 100:.1f}%（{len(q)}レース・{q['点'].mean():.1f}点）・型あり {qy['ワイド'].mean() * 100:.1f}%（{len(qy)}）／")
        print(s)
        for g in sorted(R['期'].unique()):
            Q = R[(R['期'] == g) & (R['札'] == lab)]; q = Q[Q['点'] > 0]
            if len(Q): print(f"   数だけ {g}：相手のいるレース {len(q) / len(Q) * 100:.0f}%・ワイドの戻り {q['払戻'].sum() / (100 * q['点'].sum()) * 100:.1f}%")


# 昔（2021〜26年、N6 の見込みから SH1 と同じ作り方の指数）
H = []
for y in range(2021, 2027):
    M = pd.read_csv(f'{ST}/data/exp/nk_m6_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '年', '勝', '3着内', 'pl_1_EV'])
    Z = pd.read_csv(f'{ST}/data/exp/nk_z2r_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', 'f'])
    for D in (M, Z): D['馬番'] = pd.to_numeric(D['馬番'], errors='coerce')
    H.append(M.merge(Z.drop_duplicates(K + ['馬番']), on=K + ['馬番'], how='left'))
H = pd.concat(H, ignore_index=True).dropna(subset=['馬番', 'pl_1_EV']); H['馬番'] = H['馬番'].astype(int)
W = wide_map(pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(glob.glob(f'{ST}/data/race/202[1-6]*/*payback*.csv.gz'))], ignore_index=True))
rows = []
for k, g in H.groupby(K, sort=False):
    w = W.get((k[0], k[1], str(int(float(k[2])))))
    if w is None or len(g) < 5: continue
    num = g['馬番'].to_numpy(); p1 = g['pl_1_EV'].to_numpy(); n = len(g); f = np.nan_to_num(g['f'].to_numpy(), nan=0.0)
    idx = np.clip(np.round(50 + 10 / np.log(2) * np.log(np.maximum(p1, 1e-4) * n) - 1), 0, 100)
    lab, order, mates = label(idx, p1)
    if lab is None: continue
    t = order[0]; pays = [w.get(frozenset((int(num[t]), int(num[j]))), 0.0) for j in mates]
    typ = int(f[t] >= UP) if lab == '1頭抜け' else int(f[t] >= UP or f[order[1]] >= UP)
    rows.append(('A' if int(g['年'].iloc[0]) <= 2023 else 'B', lab, int(g['勝'].iloc[t] == 1), int(g['3着内'].iloc[t] == 1), int(any(x > 0 for x in pays)), len(mates), typ, sum(pays)))
nd = {g: H.loc[H['年'].le(2023) if g == 'A' else H['年'].ge(2024), '競走年月日'].nunique() for g in 'AB'}
count(rows, '昔：5場 2021〜23（A）／2024〜26（B）', nd)

# 前向き（ページの指数、11/17〜）
rows = []; days = set()
for fj in sorted(glob.glob(f'{ST}/data/picks/2???????.json')):
    d = os.path.basename(fj)[:8]; hp, pp = f'{ST}/data/daily/{d}/race_horselist.csv.gz', f'{ST}/data/daily/{d}/race_payback.csv.gz'
    if d < '20261117' or not (os.path.exists(hp) and os.path.exists(pp)): continue
    Hd = pd.read_csv(hp, dtype=str, keep_default_na=False); Wd = wide_map(pd.read_csv(pp, dtype=str, keep_default_na=False))
    fin = {(k[0], str(int(k[1]))): dict(zip(pd.to_numeric(g['馬番'], errors='coerce'), pd.to_numeric(g['着順'], errors='coerce'))) for k, g in Hd.groupby(['競馬場', 'レース番号'])}
    for r in json.load(open(fj, encoding='utf-8')).get('レース', []):
        key = (r['場'], str(int(r['R']))); fr = fin.get(key); w = Wd.get((r['場'], d, str(int(r['R']))))
        if not fr or w is None: continue
        hs = [h for h in r['馬'] if fr.get(h['馬番']) == fr.get(h['馬番']) and fr.get(h['馬番']) is not None]
        if len(hs) < 5: continue
        idx = np.array([h['指数'] for h in hs], float); p1 = np.array([h.get('p1', h['一着'] / 100) for h in hs], float)
        lab, order, mates = label(idx, p1)
        if lab is None: continue
        t = order[0]; num = [h['馬番'] for h in hs]; pays = [w.get(frozenset((num[t], num[j])), 0.0) for j in mates]
        isup = lambda h: '来やすい' in (h.get('型') or '')
        typ = int(isup(hs[t])) if lab == '1頭抜け' else int(isup(hs[t]) or isup(hs[order[1]]))
        rows.append(('F', lab, int(fr[num[t]] == 1), int(fr[num[t]] <= 3), int(any(x > 0 for x in pays)), len(mates), typ, sum(pays))); days.add(d)
count(rows, f'前向き：ページの指数（11/17〜、{len(days)}日・{len(rows)}レース）', {'F': len(days)})
