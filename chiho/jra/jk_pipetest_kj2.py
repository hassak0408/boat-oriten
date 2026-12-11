"""試し（KJ2）：jk_pipetest.py と同じく毎日の一覧（jpipe.py）を試しに動かすが、3着内の帯の直し（検証計画 KJ2）を掛けた形で、置き場を STORE/jra/exp/picks_kj2 にする。
使い方：python jk_pipetest_kj2.py STORE 日付YYYYMMDD（jra-exp で動かす）"""
import os, sys, runpy
os.environ['PICKS_DIR'] = 'jra/exp/picks_kj2'; os.environ['JRA_KJ2'] = '1'
sys.argv = ['jpipe.py', sys.argv[1], sys.argv[2]]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'jpipe.py'), run_name='__main__')
