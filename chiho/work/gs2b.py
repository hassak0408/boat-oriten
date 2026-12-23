# GS2b：中央の★にあたる型と「前走で出遅れなど」を年ごとに（数だけ。2026-12-23）
import glob, numpy as np, pandas as pd
ST = '/home/claude/chiho-keiba'; rng = np.random.default_rng(1223)
def ci(g, col='払戻'):
    du, ix = np.unique(g['日'].to_numpy(), return_inverse=True); W = rng.poisson(1.0, (2000, len(du))).astype(float)
    bs = (W @ np.bincount(ix, g[col].to_numpy(float), len(du))) / (W @ np.bincount(ix, None, len(du))); return np.percentile(bs, 2.5), np.percentile(bs, 97.5)
def show(g, nm):
    yr = '・'.join(f"{y % 100:02d}年 {g.loc[g['年'] == y, '払戻'].mean():.0f}%" for y in sorted(g['年'].unique()))
    a, b = g[g['年'] <= 2024], g[g['年'] >= 2025]; la, ha = ci(a); lb, hb = ci(b)
    print(f'{nm}：{len(g):,}頭\n   {yr}\n   〜2024 {a["払戻"].mean():.1f}%（{la:.0f}〜{ha:.0f}）／2025〜26 {b["払戻"].mean():.1f}%（{lb:.0f}〜{hb:.0f}）{len(b):,}頭')
z = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{ST}/jra/exp/z2r_pred_20*.csv.gz'))], ignore_index=True).drop_duplicates(['年月日', '場', 'R', '馬番'])
z['払戻'] = np.where(z['勝'] == 1, z['単勝オッズ'] * 100, 0.0); z['日'] = z['年月日'].astype(str)
show(z[(z['f'] >= 0.2269) & z['単勝オッズ'].between(3, 6)], '中央 かなり来やすい型×3〜6倍')
show(z[(z['f'] >= 0.2269) & z['人気'].between(4, 6)], '中央 かなり来やすい型×4〜6番人気')
show(z[(z['f'] >= 0.165) & z['人気'].between(4, 6)], '中央 来やすい型（かなり含む）×4〜6番人気')
h = pd.concat([pd.read_csv(f, usecols=['年月日', '場', 'R', '馬番', '馬', '年', '人気', '単勝オッズ', '勝', '不利発走']) for f in sorted(glob.glob(f'{ST}/jra/exp/hdump_20*.csv.gz'))], ignore_index=True)
h = h.sort_values(['馬', '年月日', 'R']); h['前走出遅れ'] = h.groupby('馬')['不利発走'].shift(1)
h['払戻'] = np.where(h['勝'] == 1, h['単勝オッズ'] * 100, 0.0); h['日'] = h['年月日'].astype(str)
k2 = h[(h['前走出遅れ'] == 1) & (h['年'] >= 2021)]
show(k2, '中央 前走で出遅れなど（全部の人気）')
show(k2[k2['人気'].between(1, 6)], '中央 前走で出遅れなど×1〜6番人気')
print('くらべ：中央の全部の馬の単勝', f"{h.loc[h['年'] >= 2021, '払戻'].mean():.1f}%")
