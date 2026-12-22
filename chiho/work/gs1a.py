# GS1a：今の候補を年ごとに洗い直す（数だけ。2026-12-22）
import glob, numpy as np, pandas as pd
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']; rng = np.random.default_rng(1222)
def load(pat, grp):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pat))], ignore_index=True).drop_duplicates(K + ['馬番'])
    d['単'] = d['単'].fillna(0.0); d['日'] = d['競走年月日'].astype(str); d['まとまり'] = grp
    c1 = d[d['人気'] == 1].groupby(K).size(); ok = set(c1[c1 == 1].index)
    fav = d[d['人気'] == 1].copy(); fav = fav[[tuple(x) in ok for x in fav[K].itertuples(index=False)]]
    fav['V'] = fav['f'] <= fav.groupby('年')['f'].transform(lambda s: s.quantile(0.10))
    d = d.merge(fav[K + ['V']], on=K, how='left'); d['V'] = d['V'].fillna(False).astype(bool); return d
F5 = load(f'{ST}/data/exp/nk_z2r_pred_20*.csv.gz', '5場')
FO = pd.concat([load(f'{ST}/data/exp/nk_z2o_{g}_pred_20*.csv.gz', g) for g in ('g1', 'g2', 'g3', 'g4')], ignore_index=True)
def ci(g):
    if len(g) < 30: return (np.nan, np.nan)
    du, ix = np.unique(g['日'].to_numpy(), return_inverse=True); W = rng.poisson(1.0, (2000, len(du))).astype(float)
    bs = (W @ np.bincount(ix, g['単'].to_numpy(float), len(du))) / (W @ np.bincount(ix, None, len(du))); return np.percentile(bs, 2.5), np.percentile(bs, 97.5)
C = {
 'C1 ★×4〜6番人気（5場）': F5[(F5['f'] >= 0.4217) & F5['人気'].between(4, 6)],
 'C2 ★×4〜9番人気（5場）': F5[(F5['f'] >= 0.4217) & F5['人気'].between(4, 9)],
 'C3 不安な1番人気のレースの来やすい型（5場）': F5[F5['V'] & (F5['人気'] != 1) & (F5['f'] >= 0.2964)],
 'C4 不安な1番人気のレースの来やすい型（外の場）': FO[FO['V'] & (FO['人気'] != 1) & (FO['f'] >= 0.2964)],
}
for nm, g in C.items():
    yr = '・'.join(f"{y % 100:02d}年 {g.loc[g['年'] == y, '単'].mean():.0f}%" for y in range(2018, 2027))
    a = g[g['年'] <= 2024]; b = g[g['年'] >= 2025]; la, ha = ci(a); lb, hb = ci(b)
    print(f'{nm}：{len(g):,}点\n   {yr}\n   2018〜24 {a["単"].mean():.1f}%（{la:.0f}〜{ha:.0f}）{len(a):,}点／2025〜26 {b["単"].mean():.1f}%（{lb:.0f}〜{hb:.0f}）{len(b):,}点')
