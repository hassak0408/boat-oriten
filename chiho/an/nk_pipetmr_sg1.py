"""試し（SG1）：nk_pipetmr.py と同じく、月ごとのデータに入っている日の出馬表から一覧を作るが、置き場を STORE/data/exp/picks_sg1 にする。
出遅れ癖の印（検証計画 SG1、pipe.py に入っている）が本物の流れで動くかを見るため。
本物の一覧と、ほかの試しの出力は上書きしない。使い方：python nk_pipetmr_pm1.py STORE 日付YYYYMMDD（chiho-exp で動かす）"""
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py'), encoding='utf-8').read().replace("'data/exp/picks'", "'data/exp/picks_sg1'")
exec(compile(src, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py'), 'exec'), {'__name__': '__main__', '__file__': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py')})
