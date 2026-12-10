"""試し（RT1）：nk_pipetmr.py と同じく先の日の一覧を作るが、ローテーションと馬場の材料（検証計画 RT1）を足した形で、置き場を STORE/data/exp/picks_rt1 にする。
本物の一覧と、nk_pipetmr.py の出力（data/exp/picks）は上書きしない。使い方：python nk_pipetmr_rt1.py STORE 日付YYYYMMDD（chiho-exp で動かす）"""
import os, sys, runpy
os.environ['CHIHO_RT1'] = '1'
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py'), encoding='utf-8').read().replace("'data/exp/picks'", "'data/exp/picks_rt1'")
exec(compile(src, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py'), 'exec'), {'__name__': '__main__', '__file__': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipetmr.py')})
