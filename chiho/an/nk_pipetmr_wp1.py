"""試し（WP1）：nk_pipetmr.py と同じく、月ごとのデータに入っている日の出馬表から一覧を作るが、置き場を STORE/data/exp/picks_wp1 にする。
ワイドの組の見込みに3着内の見込みを足す形（検証計画 WP1）を CHIHO_WP1=1 で動かし、今の形（同じ日の本物の一覧）とワイドの組と見込みがどう変わるかを見るため。
本物の一覧と、ほかの試しの出力は上書きしない。使い方：python nk_pipetmr_wp1.py STORE 日付YYYYMMDD（chiho-exp で動かす）"""
import os
os.environ['CHIHO_WP1'] = '1'
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py'), encoding='utf-8').read().replace("'data/exp/picks'", "'data/exp/picks_wp1'")
exec(compile(src, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py'), 'exec'), {'__name__': '__main__', '__file__': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py')})
