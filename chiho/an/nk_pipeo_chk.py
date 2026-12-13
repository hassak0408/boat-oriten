"""確かめ：外の場の一覧（nk_pipeo.py）を、出力を一時の置き場（/tmp/pipeo_chk）にして動かし、ログをそのまま出す。
chiho-extra はログを残さないので、直し（PM1・KS5 など）が外の場の流れで掛かったかを見るときに使う。置き場（STORE）には何も書かない。
使い方：python nk_pipeo_chk.py STORE まとまり（1〜5） 日付YYYYMMDD（chiho-exp で動かす。引数は数字だけ）"""
import os, sys, runpy
store, g, day = sys.argv[1:4]
sys.argv = ['nk_pipeo.py', store, g, day, '/tmp/pipeo_chk']
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nk_pipeo.py'), run_name='__main__')
