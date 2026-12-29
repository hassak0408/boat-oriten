"""試し（KZ5）：nk_pipetmr.py と同じく、月ごとのデータに入っている日の出馬表から一覧を作るが、置き場を STORE/data/exp/picks_kz5 にする。
騎手のずれの直し（検証計画 KZ5 の (イ)）を CHIHO_KZ5=1 で掛けた形が本物の流れで動くかを見るため。直す前の3着内も一覧に p3前 で入る。
本物の一覧と、ほかの試しの出力は上書きしない。使い方：python nk_pipetmr_kz5.py STORE 日付YYYYMMDD（chiho-exp で動かす）"""
import os
os.environ['CHIHO_KZ5'] = '1'
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py'), encoding='utf-8').read().replace("'data/exp/picks'", "'data/exp/picks_kz5'")
exec(compile(src, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py'), 'exec'), {'__name__': '__main__', '__file__': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py')})
