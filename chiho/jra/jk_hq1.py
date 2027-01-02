"""中央：あとの直しの値を決めるための材料（2021年から）を書き出す。偏りの直し（jk_q1.NEEDS）の元の列だけ。使い方：python chiho/jra/jk_hq1.py STORE → STORE/jra/exp/hq1.csv.gz"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jfeat, jk_q1
store = sys.argv[1]; H = jfeat.build(f'{store}/jra/data', verbose=False); K = ['年月日', '場', 'R', '馬番']; H = H.loc[~H['予測'] & (H['年'] >= 2021), K + jk_q1.NEEDS]; os.makedirs(f'{store}/jra/exp', exist_ok=True)
H.to_csv(f'{store}/jra/exp/hq1.csv.gz', index=False, float_format='%.6g'); print('できた', len(H), H['年月日'].astype(str).max(), flush=True)
