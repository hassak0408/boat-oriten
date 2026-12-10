# SN8：5場の外の場の★（かなり来やすい型×4〜6番人気）の単勝を、場のまとまりごとに確かめる（検証計画 SN8。決めごとは数える前に書いた）
import glob, os, numpy as np, pandas as pd
rng = np.random.default_rng(1210)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']; KA, UP = 0.4217, 0.2964

def dci(D):
    du, ix = np.unique(D['競走年月日'].to_numpy(), return_inverse=True)
    a = np.bincount(ix, D['払'].to_numpy(float), len(du)); b = np.bincount(ix, None, len(du)) * 100.0
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ b) * 100
    return a.sum() / b.sum() * 100, np.percentile(r, 2.5), np.percentile(r, 97.5)

for gno, GN in ((1, '名古屋金沢'), (2, '佐賀高知'), (3, '門別'), (4, '南関東')):
    fs = sorted(glob.glob(f'{ST}/data/exp/nk_z2o_g{gno}_pred_*.csv.gz'))
    if not fs: print(f'■ {GN}：まだ無い'); continue
    Z = pd.concat([pd.read_csv(f, dtype={k: str for k in K}) for f in fs], ignore_index=True).dropna(subset=['人気', 'f'])
    Z['払'] = np.where(Z['勝'] == 1, Z['単'].fillna(0), 0.0)
    Z['期'] = np.select([Z['年'] <= 2020, Z['年'] <= 2023], ['2018〜20', '2021〜23'], '2024〜26')
    print(f"■ {GN}：{Z['年'].min()}〜{Z['年'].max()}年・{len(Z):,}頭・f の散らばり {Z['f'].std():.3f}・かなり来やすい型の割合 {(Z['f'] >= KA).mean()*100:.1f}%・来やすい型（かなり含む）{(Z['f'] >= UP).mean()*100:.1f}%")
    for lab, m in (('★ かなり来やすい型×4〜6番人気（決める物）', (Z['f'] >= KA) & Z['人気'].between(4, 6)), ('数だけ 来やすい型（かなり含む）×4〜6番人気', (Z['f'] >= UP) & Z['人気'].between(4, 6)), ('くらべ 4〜6番人気の全部', Z['人気'].between(4, 6))):
        Q = Z[m]; parts = []; okall = True
        for g in ('2018〜20', '2021〜23', '2024〜26'):
            R = Q[Q['期'] == g]; ret = R['払'].sum() / (100 * max(len(R), 1)) * 100; okall = okall and len(R) > 0 and ret >= 100
            parts.append(f"{g} {len(R):,}頭・的中 {(R['払'] > 0).mean()*100:.1f}%・戻り {ret:.1f}%")
        r, l, u = dci(Q)
        s = f'  {lab}：' + '／'.join(parts) + f'／9年 {r:.1f}%（{l:.1f}〜{u:.1f}）'
        if lab.startswith('★'): s += ' → ' + ('使える' if okall and l > 100 else '向きは同じ。まだ決めきれない' if okall else '使えない')
        print(s)
