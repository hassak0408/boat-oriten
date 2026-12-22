# SN10：かなりでない来やすい型（0.2964 ≤ f < 0.4217）の単勝を人気の帯ごとに（検証計画 SN10。決めごとは数える前に書いた）
import glob, numpy as np, pandas as pd
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('/home/claude/chiho-keiba/data/exp/nk_z2r_pred_20*.csv.gz'))], ignore_index=True).drop_duplicates(['競馬場', '競走年月日', 'レース番号', '馬番'])
d['単'] = d['単'].fillna(0.0); d['日'] = d['競走年月日'].astype(str); rng = np.random.default_rng(1222)
d['期'] = np.select([d['年'] <= 2020, d['年'] <= 2023], ['2018〜20', '2021〜23'], '2024〜26')
K = d[(d['f'] >= 0.2964) & (d['f'] < 0.4217)]
def ci(g):
    du, ix = np.unique(g['日'].to_numpy(), return_inverse=True); W = rng.poisson(1.0, (2000, len(du))).astype(float)
    bs = (W @ np.bincount(ix, g['単'].to_numpy(float), len(du))) / (W @ np.bincount(ix, None, len(du))); return np.percentile(bs, 2.5), np.percentile(bs, 97.5)
for nm, sel in (('1〜3番人気', K['人気'].between(1, 3)), ('4〜6番人気', K['人気'].between(4, 6)), ('7〜9番人気', K['人気'].between(7, 9)), ('10番人気以下', K['人気'] >= 10), ('4〜9番人気', K['人気'].between(4, 9))):
    g = K[sel]; per = '／'.join(f"{g.loc[g['期'] == p, '単'].mean():.1f}%" for p in ('2018〜20', '2021〜23', '2024〜26')); lo, hi = ci(g)
    print(f'{nm}：{len(g):,}頭（1年に約{len(g) / 9:.0f}頭）・1着 {g["勝"].mean() * 100:.1f}%・期ごと {per}・9年 {g["単"].mean():.1f}%（{lo:.1f}〜{hi:.1f}）')
