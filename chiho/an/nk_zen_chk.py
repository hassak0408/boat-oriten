"""確かめ（LD2）：全部の場で学んだモデルを読む本番の流れ（pipe.py ＋ zen.py）で、過ぎた日の一覧を、その日より前のデータだけで作り直す。答え合わせ用の見込み（nk_ld2_pred）と同じになるかを見る。
使い方：python nk_zen_chk.py STORE まとまり（1〜6。6＝5場） 日付YYYYMMDD [1＝枝 model_test、2＝枝 model_new（次の本番）の物を使う（0＝本番の枝）] [形：1＝昔 2＝NN 3＝木 4＝名前 5＝走り。無ければ nar_fix.json の「使う形」]（chiho-exp で動かす）→ STORE/data/exp/zenchk_日付_番号/data/picks/"""
import os, runpy, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); store, g, day = sys.argv[1:4]; br = {'1': 'model_test', '2': 'model_new'}.get(''.join(sys.argv[4:5]), 'model'); kt = {'1': '昔', '2': 'NN', '3': '木', '4': '名前', '5': '走り'}.get(''.join(sys.argv[5:6]))
out = os.environ['CHIHO_MODEL'] = '/tmp/zen_chk'; os.environ['CHIHO_ZEN'] = '1'; os.environ['CHIHO_ZEN_AGE'] = '400'; os.environ.update({'CHIHO_KATA': kt} if kt else {}); os.makedirs(out, exist_ok=True)
subprocess.run(['git', '-C', store, 'fetch', '-q', '--depth', '1', 'origin', br], check=True)
a = subprocess.Popen(['git', '-C', store, 'archive', 'FETCH_HEAD'], stdout=subprocess.PIPE); subprocess.run(['tar', '-x', '-C', out], stdin=a.stdout, check=True); a.wait()
sys.argv = ['nk_pipeo.py', store, g, day, f'{store}/data/exp/zenchk_{day}_{g}']
runpy.run_path(os.path.join(here, 'nk_pipeo.py'), run_name='__main__')
