# ST1：★の付き方（指数の順と人気）と、1レースに★が2頭以上の時（検証計画 ST1。決めごとは数える前に書いた：386bc71）
import numpy as np, pandas as pd
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']; KA = 0.4217
# (1) 2021〜26年：指数（NK1 と同じ作り方）の順 × かなり来やすい型
rows = []
for y in range(2021, 2027):
    M = pd.read_csv(f'{ST}/data/exp/nk_m6_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '年', 'pl_1_EV'])
    Z = pd.read_csv(f'{ST}/data/exp/nk_z2r_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '勝', '人気', '単', 'f'])
    for D in (M, Z): D['馬番'] = pd.to_numeric(D['馬番'], errors='coerce'); D['レース番号'] = D['レース番号'].astype(str).str.lstrip('0')
    rows.append(M.merge(Z.drop_duplicates(K + ['馬番']), on=K + ['馬番'], how='inner'))
H = pd.concat(rows, ignore_index=True).dropna(subset=['馬番', 'pl_1_EV', '人気', 'f'])
H['n'] = H.groupby(K)['馬番'].transform('size'); H = H[H['n'] >= 5].copy()
H['idx'] = np.clip(np.round(50 + 10 / np.log(2) * np.log(np.maximum(H['pl_1_EV'], 1e-4) * H['n']) - 1), 0, 100)
H = H.sort_values(K + ['idx', 'pl_1_EV'], ascending=[True, True, True, False, False]); H['順'] = H.groupby(K).cumcount() + 1
H['単払'] = np.where(H['勝'] == 1, H['単'].fillna(0), 0.0); H['期'] = np.where(H['年'] <= 2023, 'A', 'B')
S = H[H['f'] >= KA]
print(f'(1) かなり来やすい型（2021〜26年）{len(S):,}頭')
res1 = {}
for nm, m in (('指数1位', S['順'] == 1), ('指数2位', S['順'] == 2), ('指数3位以下', S['順'] >= 3)):
    Q = S[m]; dist = pd.cut(Q['人気'], [0, 1, 2, 3, 6, 99], labels=['1番', '2番', '3番', '4〜6番', '7番以下']).value_counts(normalize=True).reindex(['1番', '2番', '3番', '4〜6番', '7番以下']).mul(100).round(1)
    T = Q[Q['人気'].between(4, 6)]; rr = {g: T[T['期'] == g]['単払'].sum() / (100 * max(len(T[T['期'] == g]), 1)) * 100 for g in 'AB'}
    res1[nm] = (dist['4〜6番'], rr)
    print(f"  {nm}（{len(Q):,}頭・★の{len(Q) / len(S) * 100:.0f}%）：人気 " + '・'.join(f'{k} {v}%' for k, v in dist.items()) + f"／4〜6番人気になった {len(T):,}頭の単勝の戻り A {rr['A']:.1f}%・B {rr['B']:.1f}%")
d1, r1 = res1['指数1位']
print('  判断：', '指数1位の馬には★を出さない' if d1 < 10 and r1['A'] < 100 and r1['B'] < 100 else '★の出し方は今のまま（見方に指数の順の目安を足す）')
# (2) 2018〜2026年：1レースに対象（かなり来やすい型×4〜6番人気）が2頭以上
Z = pd.concat([pd.read_csv(f'{ST}/data/exp/nk_z2r_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '年', '勝', '人気', '単', 'f']) for y in range(2018, 2027)], ignore_index=True)
Z = Z.dropna(subset=['人気', 'f']); Z['単払'] = np.where(Z['勝'] == 1, Z['単'].fillna(0), 0.0); Z['期'] = np.where(Z['年'] <= 2021, 'A', 'B')
T = Z[(Z['f'] >= KA) & Z['人気'].between(4, 6)].copy(); T['数'] = T.groupby(K)['馬番'].transform('size')
print(f'\n(2) 対象の馬 {len(T):,}頭・レース {T.groupby(K).ngroups:,}（2頭以上のレース {T[T["数"] >= 2].groupby(K).ngroups:,}・その馬 {(T["数"] >= 2).sum():,}頭）')
ok = []
for g in 'AB':
    Q = T[(T['期'] == g)]; M2 = Q[Q['数'] >= 2]; M1 = Q[Q['数'] == 1]
    one_f = M2.loc[M2.groupby(K)['f'].idxmax()]; one_p = M2.sort_values('人気').groupby(K).head(1)
    r_all = M2['単払'].sum() / (100 * max(len(M2), 1)) * 100; ok.append(r_all >= 100)
    print(f"  {g}（{'2018〜21' if g == 'A' else '2022〜26'}）：1頭だけのレース {len(M1):,}頭 戻り {M1['単払'].sum() / (100 * max(len(M1), 1)) * 100:.1f}%／2頭以上のレース 全部買う {len(M2):,}頭 戻り {r_all:.1f}%・"
          f"f の高い1頭 {len(one_f):,}頭 {one_f['単払'].sum() / (100 * max(len(one_f), 1)) * 100:.1f}%・人気の上の1頭 {one_p['単払'].sum() / (100 * max(len(one_p), 1)) * 100:.1f}%")
print('  判断：', '全部買う（今のまま）' if all(ok) else '決まりは変えない（数をそのまま伝える）')
