"""試し（PM1）：nk_pipetmr.py と同じく、月ごとのデータに入っている日の出馬表から一覧を作るが、置き場を STORE/data/exp/picks_pm1 にする。
1着 ≤ 連対 ≤ 3着内 にそろえる直し（検証計画 PM1、pipe.py に入っている）が本物の流れで動くか、本物の一覧とどこが変わるかを見るため。
本物の一覧と、ほかの試しの出力は上書きしない。使い方：python nk_pipetmr_pm1.py STORE 日付YYYYMMDD（chiho-exp で動かす）"""
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py'), encoding='utf-8').read().replace("'data/exp/picks'", "'data/exp/picks_pm1'")
exec(compile(src, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py'), 'exec'), {'__name__': '__main__', '__file__': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py')})
