# SN5：地方の「かなり来やすい型×4〜6番人気」の単勝を、使っていない 2018〜2020年で確かめる（検証計画 SN5。決めごとは数える前に書いた）
import numpy as np, pandas as pd
rng = np.random.default_rng(1210)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']; KA, UP = 0.4217, 0.2964
Z = pd.concat([pd.read_csv(f'{ST}/data/exp/nk_z2r_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '年', '勝', '人気', '単', 'f']) for y in range(2018, 2027)], ignore_index=True)
Z = Z.dropna(subset=['人気', 'f']); Z['単払'] = np.where(Z['勝'] == 1, Z['単'].fillna(0), 0.0)
Z['期'] = np.select([Z['年'] <= 2020, Z['年'] <= 2023], ['O', 'A'], 'B')

def dci(D):
    du, ix = np.unique(D['競走年月日'].to_numpy(), return_inverse=True)
    a = np.bincount(ix, D['単払'].to_numpy(float), len(du)); b = np.bincount(ix, None, len(du)) * 100.0
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ a) / (W @ b) * 100
    return a.sum() / b.sum() * 100, np.percentile(r, 2.5), np.percentile(r, 97.5)

O = Z[Z['期'] == 'O']; N = Z[Z['期'] != 'O']
print(f"f の散らばり 2018〜20 {O['f'].std():.3f}（2021〜26 {N['f'].std():.3f}）・かなり来やすい型の割合 {(O['f'] >= KA).mean()*100:.1f}%（{(N['f'] >= KA).mean()*100:.1f}%）・来やすい型（かなり含む）{(O['f'] >= UP).mean()*100:.1f}%（{(N['f'] >= UP).mean()*100:.1f}%）")
for lab, m in (('かなり来やすい型×4〜6番人気（決める物）', (Z['f'] >= KA) & Z['人気'].between(4, 6)), ('数だけ 来やすい型（かなり含む）×4〜6番人気', (Z['f'] >= UP) & Z['人気'].between(4, 6))):
    Q = Z[m]; parts = []
    for g, nm in (('O', '2018〜20'), ('A', '2021〜23'), ('B', '2024〜26')):
        R = Q[Q['期'] == g]; parts.append(f"{nm} {len(R):,}頭・的中 {(R['単払'] > 0).mean()*100:.1f}%・戻り {R['単払'].sum() / (100 * max(len(R), 1)) * 100:.1f}%")
    r, l, u = dci(Q); ro, lo_, uo = dci(Q[Q['期'] == 'O'])
    print(f' {lab}：' + '／'.join(parts) + f'／2018〜20だけの幅 {lo_:.1f}〜{uo:.1f}／2018〜2026を合わせ {r:.1f}%（{l:.1f}〜{u:.1f}）')
    for y in (2018, 2019, 2020):
        R = Q[Q['年'] == y]; print(f"   {y}年：{len(R)}頭・的中 {(R['単払'] > 0).mean()*100:.1f}%・戻り {R['単払'].sum() / (100 * max(len(R), 1)) * 100:.1f}%")
    if lab.startswith('かなり'):
        okO = Q[Q['期'] == 'O']['単払'].sum() / (100 * len(Q[Q['期'] == 'O'])) >= 1
        print('判断：', '使える' if okO and l > 100 else '向きは同じ。まだ決めきれない' if okO else '2018〜20 は100%未満。2021〜26年の約110%は偶然の分が大きい')
