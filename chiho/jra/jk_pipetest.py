"""試し：毎日の一覧（jpipe.py）を、置き場を STORE/jra/exp/picks に替えて動かす（本物の一覧を上書きしない。GitHub の方の jra-exp で動かす）。
使い方：python jk_pipetest.py STORE 日付YYYYMMDD [1＝ニューラルネットの形（検証計画 JN1）で。置き場は picks_nn]"""
import os, sys, runpy, subprocess
os.environ['PICKS_DIR'] = 'jra/exp/picks'
if sys.argv[3:] == ['1']:
    os.environ.update(JRA_NN='1', PICKS_DIR='jra/exp/picks_nn')
    try: import jax      # noqa: F401
    except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
sys.argv = ['jpipe.py', sys.argv[1], sys.argv[2]]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'jpipe.py'), run_name='__main__')
