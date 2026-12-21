# FV2：地方の不安な1番人気（1番人気どうしで f が下から1割）のレースで、2・3番人気の単勝は得になるか（検証計画 FV2。決めごとは数える前に書いた：2981af4）
import glob, numpy as np, pandas as pd
ST = '/home/claude/chiho-keiba'; rng = np.random.default_rng(1221)
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{ST}/data/exp/nk_z2r_pred_20*.csv.gz'))], ignore_index=True)
d = d.drop_duplicates(['競馬場', '競走年月日', 'レース番号', '馬番'])
K = ['競馬場', '競走年月日', 'レース番号']
d['単'] = d['単'].fillna(0.0); d['日'] = d['競走年月日'].astype(str)
c1 = d[d['人気'] == 1].groupby(K).size(); ok = c1[c1 == 1].index
d = d.set_index(K).loc[ok].reset_index()
fav = d[d['人気'] == 1].copy()
fav['線'] = fav.groupby('年')['f'].transform(lambda s: s.quantile(0.10)); fav['V'] = fav['f'] <= fav['線']
d = d.merge(fav[K + ['V']], on=K)
d['期'] = np.select([d['年'] <= 2020, d['年'] <= 2023], ['C（2018〜20・参考）', 'A（2021〜23）'], 'B（2024〜26）')
def show(g, nm):
    du, ix = np.unique(g['日'].to_numpy(), return_inverse=True); W = rng.poisson(1.0, (2000, len(du))).astype(float)
    bs = (W @ np.bincount(ix, g['単'].to_numpy(float), len(du))) / (W @ np.bincount(ix, None, len(du)))
    return f'{nm}：{len(g):,}点・1着 {g["勝"].mean() * 100:.1f}%・払戻の割合 {g["単"].mean():.1f}%（{np.percentile(bs, 2.5):.1f}〜{np.percentile(bs, 97.5):.1f}）'
for per in ('A（2021〜23）', 'B（2024〜26）', 'C（2018〜20・参考）'):
    S = d[d['期'] == per]; nV = S.loc[S['V'], K].drop_duplicates().shape[0]; nN = S.loc[~S['V'], K].drop_duplicates().shape[0]
    print(f'== {per}：不安な1番人気のレース {nV:,}・ほか {nN:,}')
    for lab, sel in (('(a) 2番人気', S['人気'] == 2), ('(b) 3番人気', S['人気'] == 3), ('(c) 2・3番人気', S['人気'].isin([2, 3])), ('数だけ：1番人気', S['人気'] == 1)):
        print('  ' + show(S[sel & S['V']], lab + '・不安') + '／' + show(S[sel & ~S['V']], 'ほか'))
    F = S[(S['人気'] == 1)]
    print(f'  数だけ：1番人気の3着内 不安 {F.loc[F["V"], "3着内"].mean() * 100:.1f}%・ほか {F.loc[~F["V"], "3着内"].mean() * 100:.1f}%')
g = [c for c in d.columns if c.startswith('g_')]
F = d[(d['人気'] == 1) & d['V']]; N = d[(d['人気'] == 1) & ~d['V']]
dif = (F[g].mean() - N[g].mean()).sort_values()
print('数だけ：不安な1番人気の f を押し下げている材料（ほかの1番人気との差、低い順）：', '・'.join(f'{k[2:]} {v:+.3f}' for k, v in dif.head(4).items()))
