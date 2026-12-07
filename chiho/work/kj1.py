# KJ1：格上の大敗を割り引けているか（検証計画 KJ1。決めごとは数える前に書いた：008374b）
# U＝格上で負けた馬、S＝同格で負けた馬（どちらも今日の条件で走れた跡がある）。AI＝m8_pred、市場＝確定単勝オッズ。期 A・B、日を単位の95%幅。
import glob, numpy as np, pandas as pd
rng = np.random.default_rng(1207)
ST = '/home/claude/chiho-keiba'
LV = {'未勝利': 1, '1勝': 2, '2勝': 3, '3勝': 4, 'オープン': 5}
GR = {'L': 6, 'GIII': 7, 'GII': 8, 'GI': 9}

R = pd.concat([pd.read_csv(f, dtype=str, usecols=['年月日', '場', 'R', '条件', '格', '芝ダ', '距離', '頭数']) for f in sorted(glob.glob(f'{ST}/jra/data/*/*_races.csv.gz'))], ignore_index=True).drop_duplicates(['年月日', '場', 'R'])
R['段'] = R['格'].map(GR).fillna(R['条件'].map(LV))
R['距'] = pd.to_numeric(R['距離'], errors='coerce'); R['頭'] = pd.to_numeric(R['頭数'], errors='coerce')
H = pd.concat([pd.read_csv(f, dtype=str, usecols=['年月日', '場', 'R', '馬番', '馬名', '着順']) for f in sorted(glob.glob(f'{ST}/jra/data/*/*_horses.csv.gz'))], ignore_index=True)
H = H.merge(R[['年月日', '場', 'R', '条件', '段', '芝ダ', '距', '頭']], on=['年月日', '場', 'R'], how='left')
H['着'] = pd.to_numeric(H['着順'], errors='coerce'); H['日'] = pd.to_numeric(H['年月日'], errors='coerce')
# 前の競走（着順が数のものだけ）
J = H[H['着'].notna() & H['段'].notna()].sort_values(['馬名', '日', '場', 'R']).copy()
g = J.groupby('馬名', sort=False)
for k in range(1, 11):
    for c in ('段', '芝ダ', '距', '着', '頭'): J[f'{c}{k}'] = g[c].shift(k)
# 対象：2021〜26年の平地（新馬・障害を除く）
T = J[(J['日'] >= 20210101) & (J['芝ダ'] != '障害') & (J['条件'] != '新馬')].copy()
big = []; exc = []; noexc = []
for k in (1, 2, 3):
    b = (T[f'着{k}'] > T[f'頭{k}'] / 2) & T[f'着{k}'].notna()
    e = (T[f'段{k}'] > T['段']) | ((T[f'距{k}'] - T['距']).abs() > 400) | (T[f'芝ダ{k}'] != T['芝ダ'])
    big.append(b); exc.append(b & e); noexc.append(b & ~e)
nb = sum(x.astype(int) for x in big); ne = sum(x.astype(int) for x in exc); nn = sum(x.astype(int) for x in noexc)
proven = pd.Series(False, index=T.index)
for k in range(1, 11):
    proven |= (T[f'着{k}'] <= 3) & (T[f'段{k}'] >= T['段']) & ((T[f'距{k}'] - T['距']).abs() <= 200) & (T[f'芝ダ{k}'] == T['芝ダ'])
T['U'] = (nb >= 2) & (ne == nb) & proven
T['S'] = (nb >= 2) & (nn == nb) & proven
T['S全'] = (nb >= 2) & (nn == nb)
# AI と市場
K = ['年月日', '場', 'R', '馬番']
P = pd.concat([pd.read_csv(f, dtype={k: str for k in K}, usecols=K + ['勝', '3着内', '単勝オッズ', 'p1_EV', 'p3_EV']) for f in sorted(glob.glob(f'{ST}/jra/exp/m8_pred_*.csv.gz'))], ignore_index=True)
P['rid'] = P.groupby(['年月日', '場', 'R']).ngroup()
P['p1'] = P['p1_EV'] / P.groupby('rid')['p1_EV'].transform('sum'); P['p3'] = P['p3_EV']
iv = 1 / pd.to_numeric(P['単勝オッズ'], errors='coerce'); P['pm'] = iv / iv.groupby(P['rid']).transform('sum')
P['勝'] = pd.to_numeric(P['勝'], errors='coerce').fillna(0).astype(int); P['3着内'] = pd.to_numeric(P['3着内'], errors='coerce').fillna(0).astype(int)
P['単払'] = P['勝'] * pd.to_numeric(P['単勝オッズ'], errors='coerce').fillna(0) * 100
M = P.merge(T[K + ['日', '段', 'U', 'S', 'S全']], on=K, how='inner')
M = M[M['p1'].notna() & M['pm'].notna()].copy()
M['期'] = np.where(M['日'] <= 20231231, 'A', 'B')
print(f"対象：{M['rid'].nunique()} レース・{len(M)} 頭（{M['年月日'].min()}〜{M['年月日'].max()}）。U {int(M['U'].sum())} 頭・S {int(M['S'].sum())} 頭・S全 {int(M['S全'].sum())} 頭")

def run(M, title, decide=False):
    print(f'\n■ {title}'); res = {}
    for per in 'AB':
        Q = M[M['期'] == per]; du, ix = np.unique(Q['日'].to_numpy(), return_inverse=True); W = rng.poisson(1.0, (2000, len(du)))
        def agg(mask, col): return np.bincount(ix, Q[col].to_numpy(float) * mask, len(du))
        out = {}
        for gname in ('U', 'S', 'S全'):
            m = Q[gname].to_numpy().astype(float)
            a1, p1, a3, p3, pm = agg(m, '勝'), agg(m, 'p1'), agg(m, '3着内'), agg(m, 'p3'), agg(m, 'pm')
            with np.errstate(invalid='ignore', divide='ignore'):
                b1 = (W @ a1) / (W @ p1); b3 = (W @ a3) / (W @ p3); bm = (W @ a1) / (W @ pm)
            out[gname] = b3
            S = Q[Q[gname]]
            if len(S) == 0: print(f' {per} {gname}：0頭'); continue
            q = lambda b: f"（{np.nanpercentile(b, 2.5):.2f}〜{np.nanpercentile(b, 97.5):.2f}）"
            print(f" {per} {gname}：{len(S)}頭・1着 {int(S['勝'].sum())}（AI {S['p1'].sum():.1f}）・3着内 {int(S['3着内'].sum())}（AI {S['p3'].sum():.1f}）"
                  f"・1着の実際÷AI {a1.sum() / p1.sum():.2f}{q(b1)}・3着内の実際÷AI {a3.sum() / p3.sum():.2f}{q(b3)}・1着の実際÷市場 {a1.sum() / pm.sum():.2f}{q(bm)}・単勝の回収 {S['単払'].mean():.0f}%")
            res[(per, gname)] = (np.nanpercentile(b3, 2.5), a3.sum() / p3.sum())
        d = out['U'] - out['S']
        res[(per, '差')] = np.nanpercentile(d, 2.5)
        print(f" {per} 差（U−S の3着内の実際÷AI）：{np.nanmedian(d):+.2f}（{np.nanpercentile(d, 2.5):+.2f}〜{np.nanpercentile(d, 97.5):+.2f}）")
    if decide:
        ok = all(res[(p, 'U')][0] > 1 and res[(p, '差')] > 0 for p in 'AB')
        print('\n■ 決めごとの判断：', 'A・B とも条件を満たす → AI は格上の大敗を割り引けていない。材料を足す作り直しを別の決めごとで試す' if ok else '条件を満たさない → 材料は足さない（数だけ残す）')

run(M, '平地（新馬・障害を除く）2021〜26年', decide=True)
run(M[M['段'] >= 7], '数だけ：重賞（GIII 以上）')
