"""試し（LD2）：nk_pipetmr.py と同じく、月ごとのデータに入っている日の出馬表から5場の一覧を作るが、全部の場で学んだモデル（zen.py）で見込みを出し、置き場を STORE/data/exp/picks_zen にする。
本物の一覧は上書きしない。使い方：python nk_pipetmr_zen.py STORE 日付YYYYMMDD [1＝枝 model_test の物を使う]（chiho-exp で動かす）"""
import os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
os.environ['CHIHO_ZEN'] = '1'; os.environ.setdefault('CHIHO_NN', '1'); store = sys.argv[1]
if len(sys.argv) > 3:
    os.environ['CHIHO_ZEN_AGE'] = '400'; out = os.environ['CHIHO_MODEL'] = '/tmp/zen_test'; os.makedirs(out, exist_ok=True)
    subprocess.run(['git', '-C', store, 'fetch', '-q', '--depth', '1', 'origin', 'model_test'], check=True)
    a = subprocess.Popen(['git', '-C', store, 'archive', 'FETCH_HEAD'], stdout=subprocess.PIPE); subprocess.run(['tar', '-x', '-C', out], stdin=a.stdout, check=True); a.wait(); sys.argv = sys.argv[:3]
src = open(os.path.join(here, 'nk_pipetmr.py'), encoding='utf-8').read().replace("'data/exp/picks'", "'data/exp/picks_zen'")
exec(compile(src, os.path.join(here, 'nk_pipetmr.py'), 'exec'), {'__name__': '__main__', '__file__': os.path.join(here, 'nk_pipetmr.py')})
