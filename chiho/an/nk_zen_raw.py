"""確かめ（NN1）：答え合わせと同じ材料づくり（zen_feat.build）で作った過ぎた日の行に、置いてある学んだ物（枝 model_test）をそのまま当てて、直しの前の見込みを出す。
本番の流れ（nk_zen_chk.py の一覧）と、同じ重みで同じ数字になるかを見るため。馬場は良・天候は晴にそろえる。
使い方：python nk_zen_raw.py STORE まとまり（1〜5。zen_feat の番号：5＝5場） 日付YYYYMMDD [形：1＝昔 2＝NN 3＝木 4＝名前。無ければ NN]（chiho-exp で動かす）→ STORE/data/exp/zenraw_日付_まとまり.csv.gz"""
import json, os, subprocess, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen, zen_feat as ZF
store, g, day = sys.argv[1:4]; mp = '/tmp/zen_raw'; os.makedirs(mp, exist_ok=True); os.environ['CHIHO_ZEN_AGE'] = '400'
subprocess.run(['git', '-C', store, 'fetch', '-q', '--depth', '1', 'origin', 'model_test'], check=True); a = subprocess.Popen(['git', '-C', store, 'archive', 'FETCH_HEAD'], stdout=subprocess.PIPE); subprocess.run(['tar', '-x', '-C', mp], stdin=a.stdout, check=True); a.wait()
r = subprocess.run([sys.executable, f'{HERE}/zen_feat.py', store, g, '/tmp/raw.pkl'], capture_output=True, text=True); print(r.stdout[-400:], r.stderr[-1500:] if r.returncode else '')
H = pd.read_pickle('/tmp/raw.pkl'); H = H[H['競走年月日'].astype(str) == day].reset_index(drop=True); H['馬場'] = '良'; H['天候'] = '晴'
for a, b in (('同馬場走', '良走'), ('同馬場着率', '良着率')): H[a] = H[b].astype('float32')
kt = {'1': '昔', '3': '木', '4': '名前'}.get(''.join(sys.argv[4:5]), 'NN'); fm = {'木': {'順': 'ki', 'NN': None}, 'NN': None}.get(kt, 0)
if fm == 0: fm = json.load(open(f'{HERE}/nar_fix.json', encoding='utf-8'))['全部の場で学ぶ']['形'][kt + ('・値' if g == '5' else '・値（外の場）')]
if (fm or {}).get('名前'): import zen_nn3; zen_nn3.add_names(H, [f'{store}/data_all'])
import cj_feat; cj_feat.add(H, f'{store}/jra/data', [f'{store}/data_all'])
P, m = zen.predict(mp, H, day, fm); print(m, len(H)); o = H[[c for c in ZF.KEY + ['馬番', '年', 'n', '勝', '3着内', '着', '人気'] + ZF.AFTER if c in H]].copy()
for k, v in P.items(): o[k] = v
o.to_csv(f'{store}/data/exp/zenraw_{day}_{g}.csv.gz', index=False, float_format='%.8g'); print('できた', list(P))
