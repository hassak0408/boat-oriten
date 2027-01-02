"""確かめ：年が替わった後の日付で、毎日の一覧（jpipe.py）が動くか。過ぎた日の出馬表の日付だけを書きかえて使う（置き場は STORE/jra/exp/picks。本物の一覧と出馬表は替えない：保存されるのは jra/exp だけ）。
使い方：python jk_yeartest.py STORE 元の日付YYYYMMDD 新しい日付YYYYMMDD [1]（jra-exp で動かす）"""
import os, sys, runpy
import pandas as pd
store, a, b = sys.argv[1:4]; C = pd.read_csv(f'{store}/jra/card/{a}.csv.gz', dtype=str, keep_default_na=False)
for c in C: C[c] = C[c].where(C[c] != a, b)
if '年' in C: C['年'] = b[:4]
print('書きかえた列', [c for c in C if (C[c] == b).any()]); C.to_csv(f'{store}/jra/card/{b}.csv.gz', index=False, compression='gzip')
if len(sys.argv) > 4:      # 1 を付けると、元の日からあとの成績を外す（同じ馬を同じ手がかりで見て、学ぶ年が1年増えたことだけの動きを見る）
    import glob
    n = 0
    for f in glob.glob(f'{store}/jra/data/{a[:4]}/*_races.csv.gz'):
        if pd.read_csv(f, dtype=str, keep_default_na=False)['年月日'].min() >= a: os.remove(f); os.remove(f.replace('_races', '_horses')); n += 1
    print('外した開催日', n)
os.environ['PICKS_DIR'] = 'jra/exp/picks'; sys.argv = ['jpipe.py', store, b]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'jpipe.py'), run_name='__main__')
