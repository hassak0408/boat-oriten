"""地方：その日の★（かなり来やすい型×窓口で4〜9番人気。12/21までは4〜6番人気）の単勝の結果（検証計画 SN7・SN9）。使い方：python3 star_day.py STORE YYYYMMDD
窓口の人気＝odds_snap の、発走1分以上前のいちばんあとの回の単勝のオッズの順。払戻はオッズ×100（確定の払戻があればそちら）。"""
import json, os, sys, pandas as pd
store, D = sys.argv[1], sys.argv[2]
pk = f'{store}/data/picks/{D}.json'; op = f'{store}/data/daily/{D}/odds_snap.csv.gz'; hl = f'{store}/data/daily/{D}/race_horselist.csv.gz'; pb = f'{store}/data/daily/{D}/race_payback.csv.gz'
if not (os.path.exists(pk) and os.path.exists(op) and os.path.exists(hl)): print('★：この日の記録が無い'); sys.exit()
num = lambda s: pd.to_numeric(s, errors='coerce')
O = pd.read_csv(op, dtype=str, keep_default_na=False); O = O[O['賭式'] == '単勝'].copy()
for c in ('発走まで分', '番号1', 'オッズ', 'レース番号'): O[c] = num(O[c])
O = O[(O['発走まで分'] >= 1) & (O['オッズ'] > 0)]
H = pd.read_csv(hl, dtype=str, keep_default_na=False)
TAN = {}
if os.path.exists(pb):
    P = pd.read_csv(pb, dtype=str, keep_default_na=False)
    for c, v in [('単勝組番', '単勝払戻金（円）')] + [(f'単勝組番{i}', f'単勝払戻金{i}（円）') for i in (1, 2, 3)]:
        if c in P and v in P:
            for a, b, n, y in zip(P['競馬場'], P['レース番号'], num(P[c]), num(P[v].astype(str).str.replace(',', ''))):
                if n == n and y == y: TAN[(a, int(b), int(n))] = float(y)
rows = []
for r in json.load(open(pk, encoding='utf-8'))['レース']:
    R = int(r['R']); q = O[(O['競馬場'] == r['場']) & (O['レース番号'] == R)]
    if not len(q): continue
    q = q[q['発走まで分'] == q['発走まで分'].min()].drop_duplicates('番号1'); rk = dict(zip(q['番号1'].astype(int), q['オッズ'].rank(method='min').astype(int))); od = dict(zip(q['番号1'].astype(int), q['オッズ']))
    T = H[(H['競馬場'] == r['場']) & (H['レース番号'] == str(R))]; fin = dict(zip(num(T['馬番']).fillna(0).astype(int), num(T['着順'])))
    top = sorted(r['馬'], key=lambda h: (-h['指数'], -(h.get('p1') or h.get('一着', 0) / 100)))[0]['馬番'] if D >= '20261212' else None      # 12/12 から指数1位には★を出さない（検証計画 ST1）
    for h in r['馬']:
        n = int(h['馬番'])
        if 'かなり来やすい' in (h.get('型') or '') and 4 <= rk.get(n, 0) <= (9 if D >= '20261222' else 6) and h['馬番'] != top:
            f_ = fin.get(n); pay = TAN.get((r['場'], R, n), od[n] * 100 if f_ == 1 else 0.0) if f_ == f_ and f_ is not None else None
            rows.append((r['場'], R, n, h['馬名'], rk[n], od[n], f_, pay))
if not rows: print('★：対象の馬はいなかった'); sys.exit()
done = [x for x in rows if x[7] is not None]
s = '★：' + '、'.join(f"{a}{b}R{n}番{nm}（{k}番人気・{o:.1f}倍）{'1着' if f == 1 else (str(int(f)) + '着' if f == f and f is not None else '結果まだ')}" for a, b, n, nm, k, o, f, p in rows)
if done: s += f"／{len(done)}頭・{sum(1 for x in done if x[6] == 1)}勝・払戻 {sum(x[7] for x in done):,.0f}円（賭け {100 * len(done):,}円）"
print(s)
