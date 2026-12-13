# NQ2 の下ごしらえ：pipe.py の材料の作り（材料1〜3）をそのまま手元で動かし、NQ1 の区分の元の列を、過去の全部の走りについて書き出す（検証計画 NQ2）。
# 置き場の作りは nk_pipetmr.py と同じ（今日の分として 12/11 の出馬表を月ごとのデータから置く。過去の行の材料は今日の分に関係しない）。
# 使い方：python nq2_h.py STORE 日付（出力：STORE/data/exp/nq2_h.csv.gz。非公開の置き場）
import os, sys, glob, shutil, pandas as pd
store, day = os.path.abspath(sys.argv[1]), sys.argv[2]
AN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'an'); AN = os.path.abspath(AN)
FIVE = {'盛岡', '水沢', '園田', '姫路', '笠松'}
T = '/tmp/nar_nq2'
shutil.rmtree(T, ignore_errors=True); os.makedirs(f'{T}/data/daily/{day}')
os.symlink(f'{store}/data/race', f'{T}/data/race')
for d in glob.glob(f'{store}/data/daily/2*'):
    b = os.path.basename(d)
    if b != day: os.symlink(d, f'{T}/data/daily/{b}')
for kind in ('racelist', 'horselist'):
    x = pd.read_csv(glob.glob(f'{store}/data_all/race/{day[:6]}/*{kind}*.csv.gz')[0], dtype=str, keep_default_na=False)
    x[x['競馬場'].isin(FIVE) & (x['競走年月日'] == day)].to_csv(f'{T}/data/daily/{day}/race_{kind}_am.csv.gz', index=False, compression='gzip')
os.environ['CHIHO_DATA'] = f'{T}/data'; os.environ.setdefault('CHIHO_ALL', f'{store}/data_all')
sys.argv = ['pipe.py', store, day]
src = open(f'{AN}/pipe.py', encoding='utf-8').read()
src = src[:src.index('# 脚質の材料（style.py と同じ）')]
ns = {'__name__': '__nq2__', '__file__': f'{AN}/pipe.py'}
exec(compile(src, f'{AN}/pipe.py', 'exec'), ns)
H = ns['H']; print('USE3', ns['USE3'], '行', len(H))
sys.path.insert(0, os.path.join(AN, '..', 'jra')); import jk_q1
# FT1：来かた×戦目（pipe.py の「前の所属による直し」と同じ作り）
import numpy as np
H = H.sort_values(['馬', '日', 'レース番号'])
first = np.select([(H['五場走数'] == 0) & (H['全走'] == 0), (H['五場走数'] == 0) & (H['初データ'] == 1) & (H['芝走'] > 0),
                   (H['五場走数'] == 0) & (H['初データ'] == 1), (H['五場走数'] == 0) & (H['初データ'] == 0)], ['デビュー', '中央', '外（芝なし）', 'ほかの地方'], '')
H['来かた'] = pd.Series(first, index=H.index).replace('', np.nan); H['来かた'] = H.groupby('馬')['来かた'].transform(lambda s: s.ffill())
H['戦目'] = H['五場走数'] + 1
H['組'] = np.where(H['来かた'].notna() & (H['戦目'] <= 3), H['来かた'].astype(str) + H['戦目'].astype(int).astype(str), '')
cols = ns['KEY'] + ['馬番', '年', '予測', '枠番', '組', '来かた', '戦目'] + (['前場'] if '前場' in H else []) + [c for c in jk_q1.NEEDS_NAR if c not in ('年',)]
miss = [c for c in cols if c not in H]; print('無い列', miss)
O = H.loc[~H['予測'], [c for c in cols if c in H]].copy()
os.makedirs(f'{store}/data/exp', exist_ok=True)
O.to_csv(f'{store}/data/exp/nq2_h.csv.gz', index=False, compression='gzip')
print('書いた', len(O), O['年'].min(), O['年'].max())
