"""5場の外の場の一覧（STORE/data/picks_extra/日付_名前.json・.txt。chiho-extra が置く）を1つにまとめ、merge_extra.py に渡せる形で OUT/data/picks/日付.json・.txt に置く。
使い方：python combine_extra.py STORE 日付 OUT [名前…]（名前を書かなければ、その日の全部）"""
import os, sys, glob, json
store, day, out = sys.argv[1:4]; names = sys.argv[4:]
fs = sorted(glob.glob(f'{store}/data/picks_extra/{day}_*.json'))
if names: fs = [f for f in fs if os.path.basename(f)[len(day) + 1:-5] in names]
if not fs: raise SystemExit(f'{day} の外の場の一覧が無い')
A = None; txt = []
for f in fs:
    d = json.load(open(f, encoding='utf-8'))
    if A is None: A = d; A['レース'] = list(d['レース'])
    else: A['レース'] += d['レース']
    t = f[:-5] + '.txt'
    if os.path.exists(t): txt.append(open(t, encoding='utf-8').read())
os.makedirs(f'{out}/data/picks', exist_ok=True)
json.dump(A, open(f'{out}/data/picks/{day}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
open(f'{out}/data/picks/{day}.txt', 'w', encoding='utf-8').write('\n'.join(txt))
print('まとめた', [os.path.basename(f) for f in fs], 'レース', len(A['レース']))
