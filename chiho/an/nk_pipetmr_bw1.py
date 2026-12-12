"""試し（KS5）：nk_pipetmr.py と同じく、月ごとのデータに入っている日の出馬表から一覧を作るが、体の大きさの直し（検証計画 KS4・KS5）を掛けた形で、置き場を STORE/data/exp/picks_bw1 にする。
本物の一覧と、ほかの試しの出力は上書きしない。使い方：python nk_pipetmr_bw1.py STORE 日付YYYYMMDD（chiho-exp で動かす）"""
import os
os.environ['CHIHO_BW1'] = '1'
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py'), encoding='utf-8').read().replace("'data/exp/picks'", "'data/exp/picks_bw1'")
exec(compile(src, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py'), 'exec'), {'__name__': '__main__', '__file__': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py')})
