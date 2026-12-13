"""試し（KN2）：nk_pipetmr.py と同じく、月ごとのデータに入っている日の出馬表から一覧を作るが、置き場を STORE/data/exp/picks_kn2 にする。
3着内の帯の直し（検証計画 KN2）を CHIHO_KN2=1 で掛けた形が本物の流れで動くか、出遅れ癖の試し（picks_sg1）とどこが変わるかを見るため。
本物の一覧と、ほかの試しの出力は上書きしない。使い方：python nk_pipetmr_pm1.py STORE 日付YYYYMMDD（chiho-exp で動かす）"""
import os
os.environ['CHIHO_KN2'] = '1'
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py'), encoding='utf-8').read().replace("'data/exp/picks'", "'data/exp/picks_kn2'")
exec(compile(src, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py'), 'exec'), {'__name__': '__main__', '__file__': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py')})
