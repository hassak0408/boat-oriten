"""外の場の一覧を、1つのまとまりだけ作る（chiho-exp 用。chiho-extra が朝に失敗した時、まとまりごとに並べて早く作り直すため。2027-01-01）。
使い方：python nk_pipeo_one.py STORE まとまりの番号 日付YYYYMMDD → STORE/data/exp/extra_日付_番号/data/picks/日付.json。できたら data/picks_extra/日付_名前.json へ手で写す"""
import os, runpy, sys
store, g, day = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
sys.argv = ['nk_pipeo.py', store, g, day, f'{store}/data/exp/extra_{day}_{g}']
runpy.run_path(os.path.join(here, 'nk_pipeo.py'), run_name='__main__')
