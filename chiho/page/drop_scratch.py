"""取消の馬をページの一覧から外して、ほかの馬の数字を直す（2026-11-29 の「高知とか馬違うくね?」から。
朝の一覧のあとで出走取消になった馬（高知10Rの4番ベイビーボス）が、AIの1番手のまま残っていた）。
取消の見つけ方（どれか1つで外す）：
  ・STORE/data/daily/日付/ の race_horselist.csv.gz（5場）・race_horselist_other.csv.gz（外の場）・race_horselist_now.csv.gz（chiho-hlo で読んだ今の分）で、
    着差の列が「出走取消」「競走除外」の馬（取消が決まると、発走の何時間も前から出る。水沢 11/29 3R は 9:01 に出た、発走は 12:50）、
    または馬体重が「－」か「計不」で人気が無い馬（馬体重が出るとき＝発走の50分前ごろ）
  ・odds_snap.csv.gz・odds_snap_other.csv.gz の、そのレースのいちばんあとの単勝オッズに番号が無い馬（ほかの馬にはある）
  ・引数で足した 場:R:馬番（公式のお知らせで分かった分）
直し方：1着は残りの馬で割り直す（p1/Σp1）。3着内は残りの馬の和が min(3, 頭数) になるように同じ割合で直す（0.97 で止めた馬のあまりはほかの馬に回す）。
  連対・指数・順位・馬連・ワイド・3組のどれかは mid.py・pipe.py と同じ式で出し直す。直したレースには「取消」（外した馬番）を残す。
使い方：python drop_scratch.py TMP STORE 日付 [場:R:馬番 ...]   （TMP/data/picks/日付.json を上書き。merge_extra.py のあと、nar_page.py の前）"""
import json, os, sys
from itertools import combinations
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); AN = os.path.join(HERE, '..', 'an'); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import jk_wide
tmp, store, day = sys.argv[1:4]
fo = f'{tmp}/data/picks/{day}.json'; O = json.load(open(fo, encoding='utf-8')); cal = lambda k: next(f for f in (f"{AN}/{k}{O.get('表') or ''}.json", f'{AN}/{k}.json') if os.path.exists(f))      # 直しの表は、一覧を作った時と同じ物（pipe.py の「表」）
RC = json.load(open(cal('rentai_calib'), encoding='utf-8')); PC = json.load(open(cal('pair_calib'), encoding='utf-8')); WC = json.load(open(cal('wide_calib'), encoding='utf-8'))
dd = f'{store}/data/daily/{day}'
scr = {}                                   # (場, R) → {馬番: どこで分かったか}
def add(p, r, u, why): scr.setdefault((p, int(r)), {}).setdefault(int(u), why)
for f in ('race_horselist.csv.gz', 'race_horselist_other.csv.gz', 'race_horselist_now.csv.gz'):
    if not os.path.exists(f'{dd}/{f}'): continue
    H = pd.read_csv(f'{dd}/{f}', dtype=str)
    x = H[H['馬体重'].isin(['－', '計不']) & H['人気'].isna()]
    for p, r, u in zip(x['競馬場'], x['レース番号'], x['馬番']): add(p, r, u, '出馬表')
    if '着差' in H.columns:                # 着差の列に「出走取消」「競走除外」と出る（発走の何時間も前から。競走中止は走った馬なので外さない）
        x = H[H['着差'].fillna('').str.contains('出走取消|競走除外')]
        for p, r, u in zip(x['競馬場'], x['レース番号'], x['馬番']): add(p, r, u, '出馬表')
for f in ('odds_snap.csv.gz', 'odds_snap_other.csv.gz'):
    if not os.path.exists(f'{dd}/{f}'): continue
    S = pd.read_csv(f'{dd}/{f}', dtype=str)
    S = S[(S['賭式'] == '単勝') & (S['競走年月日'] == day)].copy(); S['m'] = pd.to_numeric(S['発走まで分'], errors='coerce')
    S = S[S['m'] >= 0]                                          # 発走前の分だけ
    for (p, r), g in S.groupby(['競馬場', 'レース番号']):
        last = g[g['取得'] == g['取得'].max()]
        have = set(pd.to_numeric(last['番号1'], errors='coerce').dropna().astype(int))
        if len(have) < 2: continue
        rc = [x for x in O['レース'] if x['場'] == p and int(x['R']) == int(r)]
        for h in (rc[0]['馬'] if rc else []):
            if h['馬番'] not in have: add(p, r, h['馬番'], 'オッズ')
for a in sys.argv[4:]:
    p, r, u = a.split(':'); add(p, r, u, 'お知らせ')
log = []
for r in O['レース']:
    s = scr.get((r['場'], int(r['R'])), {})
    out = [h for h in r['馬'] if h['馬番'] in s]
    if not out: continue
    hs = [h for h in r['馬'] if h['馬番'] not in s]; n = len(hs)
    if n < 2: continue
    p1 = np.array([h.get('p1', h['一着'] / 100) for h in hs], float); p1 = np.clip(p1, 1e-6, None); p1 = p1 / p1.sum()
    q = np.clip(np.array([h['三着内'] for h in hs], float) / 100, 1e-4, 0.97); T = min(3, n)
    for _ in range(50):                    # 和を min(3, 頭数) に。0.97 で止めた馬のあまりは、ほかの馬に同じ割合で回す
        q = np.clip(q, 1e-4, 0.97); free = q < 0.97
        if abs(q.sum() - T) < 1e-6 or not free.any(): break
        q[free] *= (T - q[~free].sum()) / q[free].sum()
    rr = p1 / np.clip(1 - p1, 1e-9, None); p2 = np.clip(p1 + p1 * (rr.sum() - rr), 1e-4, 0.999); p2 = np.interp(p2, RC['見込み'], RC['直した見込み'])
    for i, h in enumerate(hs):
        h['p1'] = round(float(p1[i]), 5); h['一着'] = round(float(p1[i]) * 100); h['三着内'] = round(float(q[i]) * 100); h['連対'] = round(float(p2[i]) * 100)
        h['指数'] = int(round(min(100.0, max(0.0, 50 + 10 / np.log(2) * np.log(max(float(p1[i]), 1e-4) * n)))))
    order = np.argsort(-q, kind='stable')
    for rk, i in enumerate(order, start=1): hs[i]['順位'] = rk
    r['馬'] = [hs[i] for i in order]; r['頭数'] = n
    nums = np.array([h['馬番'] for h in r['馬']]); a1 = np.array([h['p1'] for h in r['馬']]); a1 = a1 / a1.sum(); a3 = np.array([h['三着内'] for h in r['馬']], float); a3 = a3 / a3.sum()
    P = {(i, j): a1[i] * a3[j] / (1 - a3[i]) + a1[j] * a3[i] / (1 - a3[j]) for i, j in combinations(range(n), 2)}; z = sum(P.values())
    top = sorted(P, key=P.get, reverse=True)[:3]; b = [float(np.interp(P[k] / z, PC['見込み'], PC['直した見込み'])) for k in top]
    r['馬連'] = [dict(組='-'.join(str(v) for v in sorted((nums[i], nums[j]))), 見込み=round(bb * 100)) for (i, j), bb in zip(top, b)]
    r['三組'] = round(float(np.interp(sum(b), PC['3組の和'], PC['3組の和の直した見込み'])) * 100)
    if WC: r['ワイド'] = [dict(組=a, 見込み=round(bb * 100)) for a, bb in jk_wide.top_wide(nums.astype(int), a1, WC)]
    r['取消'] = '・'.join(str(h['馬番']) for h in sorted(out, key=lambda h: h['馬番']))
    log.append(f"{r['場']}{r['R']}R 取消 " + '・'.join(f"{h['馬番']}{h['馬名']}（{s[h['馬番']]}）" for h in out) + f" → 1番手 {r['馬'][0]['馬番']}{r['馬'][0]['馬名']}")
try: import jra_form; print('中央での走りを足した馬', jra_form.add(O, store, day))      # 中央から初戦の馬だけ（1/3 の一覧から）
except Exception as e: print('中央での走りは足せなかった', repr(e)[:300])
json.dump(O, open(fo, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('取消を外したレース', len(log)); print('\n'.join(log))
