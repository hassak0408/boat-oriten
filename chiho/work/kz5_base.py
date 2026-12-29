# 騎手のずれの元表（検証計画 KZ5 (イ)）：2026/9/29 までの、騎手名|所属|地域×日ごとの、3着内に来た数と見込みの和。見込みは nk_rt1_pred に帯の直し（KN2）を掛けて足して3にした物（kz5_skill.py の p3）
# 出力は非公開の置き場 chiho-keiba の data/ref/kishu_zure_base.csv.gz。使い方：kz4_jfix.py → kz5_skill.py → これ
import pandas as pd, numpy as np
M=pd.read_pickle('/tmp/kz4_M.pkl'); M['p']=np.load('/tmp/kz5_q.npz')['p3']; M=M[(M['日']<'20260930')&(M['日']>='20250101')]      # 365日より古い分は使わないので、2025年からにする
M['key']=M['騎手名'].str.strip()+'|'+M['騎所'].str.strip()+'|'+M['地']; B=M.groupby(['key','日']).agg(w=('w3','sum'),p=('p','sum')).reset_index(); B['p']=B['p'].round(5); B.to_csv('/home/claude/chiho-keiba/data/ref/kishu_zure_base.csv.gz',index=False,compression='gzip'); print(len(B),B['日'].min(),B['日'].max(),B['key'].nunique())
