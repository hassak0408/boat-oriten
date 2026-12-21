# FV5：中央の不安な1番人気のレースで、来やすい型の単勝に旨味はあるか（検証計画 FV5。決めごとは数える前に書いた：ee0b605）
import glob, numpy as np, pandas as pd
ST = '/home/claude/chiho-keiba'; rng = np.random.default_rng(1221)
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{ST}/jra/exp/z2r_pred_20*.csv.gz'))], ignore_index=True).drop_duplicates(['年月日', '場', 'R', '馬番'])
K = ['年月日', '場', 'R']
d['払戻'] = np.where(d['勝'] == 1, d['単勝オッズ'] * 100, 0.0); d['日'] = d['年月日'].astype(str)
c1 = d[d['人気'] == 1].groupby(K).size(); d = d.set_index(K).loc[c1[c1 == 1].index].reset_index()
fav = d[d['人気'] == 1].copy(); fav['V'] = fav['f'] <= fav.groupby('年')['f'].transform(lambda s: s.quantile(0.10))
d = d.merge(fav[K + ['V']], on=K)
d['期'] = np.select([d['年'] <= 2020, d['年'] <= 2023], ['C（2018〜20・参考）', 'A（2021〜23）'], 'B（2024〜26）')
def show(g, nm):
    du, ix = np.unique(g['日'].to_numpy(), return_inverse=True); W = rng.poisson(1.0, (2000, len(du))).astype(float)
    bs = (W @ np.bincount(ix, g['払戻'].to_numpy(float), len(du))) / (W @ np.bincount(ix, None, len(du)))
    return f'{nm}：{len(g):,}点・1着 {g["勝"].mean() * 100:.1f}%・払戻の割合 {g["払戻"].mean():.1f}%（{np.percentile(bs, 2.5):.1f}〜{np.percentile(bs, 97.5):.1f}）'
for per in ('A（2021〜23）', 'B（2024〜26）', 'C（2018〜20・参考）'):
    S = d[(d['期'] == per) & (d['人気'] != 1)]; nV = S.loc[S['V'], K].drop_duplicates().shape[0]
    print(f'== {per}：不安な1番人気のレース {nV:,}')
    for lab, sel in (('来やすい型（かなり含む）', S['f'] >= 0.165), ('数だけ：全部の馬', S['人気'] > 1), ('数だけ：2〜6番人気', S['人気'].between(2, 6))):
        print('  ' + show(S[sel & S['V']], lab + '・不安') + '／' + show(S[sel & ~S['V']], 'ほか'))
