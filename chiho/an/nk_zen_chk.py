"""確かめ（LD2）：全部の場で学んだモデルを読む本番の流れ（pipe.py ＋ zen.py）で、過ぎた日の一覧を、その日より前のデータだけで作り直す。答え合わせ用の見込み（nk_ld2_pred）と同じになるかを見る。
使い方：python nk_zen_chk.py STORE まとまり（1〜6。6＝5場） 日付YYYYMMDD [1＝枝 model_test の物を使う]（chiho-exp で動かす）→ STORE/data/exp/zenchk_日付_番号/data/picks/"""
import os, runpy, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); store, g, day = sys.argv[1:4]; br = 'model_test' if len(sys.argv) > 4 else 'model'
out = os.environ['CHIHO_MODEL'] = '/tmp/zen_chk'; os.environ['CHIHO_ZEN'] = '1'; os.environ.setdefault('CHIHO_NN', '1'); os.environ['CHIHO_ZEN_AGE'] = '400'; os.makedirs(out, exist_ok=True)
subprocess.run(['git', '-C', store, 'fetch', '-q', '--depth', '1', 'origin', br], check=True)
a = subprocess.Popen(['git', '-C', store, 'archive', 'FETCH_HEAD'], stdout=subprocess.PIPE); subprocess.run(['tar', '-x', '-C', out], stdin=a.stdout, check=True); a.wait()
sys.argv = ['nk_pipeo.py', store, g, day, f'{store}/data/exp/zenchk_{day}_{g}']
runpy.run_path(os.path.join(here, 'nk_pipeo.py'), run_name='__main__')
