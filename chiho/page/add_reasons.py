"""朝の一覧（TMP/data/picks/日付.json）に、型の「理由」だけを足す（2026-12-02。理由の仕組みを入れる前に作った朝の一覧に、
同じ日に計算し直した一覧（STORE/data/picks_reason/日付.json）から写す）。場・R・馬番が同じで、型も同じ馬だけに写す。
使い方：python add_reasons.py TMP STORE 日付"""
import json, sys
tmp, store, day = sys.argv[1:4]
fo = f'{tmp}/data/picks/{day}.json'; O = json.load(open(fo, encoding='utf-8'))
R = json.load(open(f'{store}/data/picks_reason/{day}.json', encoding='utf-8'))
src = {(r['場'], int(r['R']), int(h['馬番'])): h for r in R['レース'] for h in r['馬']}
n = same = 0
for r in O['レース']:
    for h in r['馬']:
        if not h.get('型'): continue
        n += 1; s = src.get((r['場'], int(r['R']), int(h['馬番'])))
        if s and s.get('型') == h['型'] and s.get('理由'): h['理由'] = s['理由']; same += 1
json.dump(O, open(fo, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('型のある馬', n, '理由を写した', same)
