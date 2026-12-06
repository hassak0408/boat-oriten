# KR1：中央の一覧が地方の交流戦を見ていない件（検証計画 KR1。決めごとは数える前に書いた：c8ff58b）
# 交流戦＝data_all/race の racelist でレース名に「Jpn」を含むレース。中央の馬＝horselist の調教師所属が JRA。jra/data とは馬名でつなぐ。
# 交流前走＝2021〜26年の中央のダートの重賞（G1・G2・G3）の出走馬で、その日より前のいちばん新しい競走が交流戦だった馬。
# AI＝jra/exp/m8_pred の p1_EV（レースで1に）・p3_EV。市場＝確定の単勝オッズの逆数をレースで1に。期 A＝2021〜23・B＝2024〜26。幅は日を単位の95%（2,000回）。
import glob, numpy as np, pandas as pd
rng = np.random.default_rng(1206)
ST = '/home/claude/chiho-keiba'
num = lambda s: pd.to_numeric(pd.Series(s).astype(str).str.replace(',', '', regex=False), errors='coerce').values

# ---- 1. 地方の交流戦（中央の馬だけ）----
rl = pd.concat([pd.read_csv(f, dtype=str, usecols=['競馬場', '競走年月日', 'レース番号', 'レース名', '距離']) for f in sorted(glob.glob(f'{ST}/data_all/race/*/00_*_racelist.csv.gz'))], ignore_index=True)
ex = rl[rl['レース名'].astype(str).str.contains('Jpn')].drop_duplicates(['競馬場', '競走年月日', 'レース番号'])
hl = pd.concat([pd.read_csv(f, dtype=str, usecols=['競馬場', '競走年月日', 'レース番号', '馬名', '調教師所属', '着順']) for f in sorted(glob.glob(f'{ST}/data_all/race/*/02_*_horselist.csv.gz'))], ignore_index=True)
X = hl[hl['調教師所属'] == 'JRA'].merge(ex, on=['競馬場', '競走年月日', 'レース番号'], how='inner').drop_duplicates(['馬名', '競走年月日'])
X['日'] = num(X['競走年月日']); X['交流着'] = num(X['着順']); X = X.dropna(subset=['日']); X['日'] = X['日'].astype('int64')
print(f"交流戦：{ex['競走年月日'].min()}〜{ex['競走年月日'].max()}・{len(ex)} レース／中央の馬の出走 {len(X)}")

# ---- 2. 中央の成績 ----
H = pd.concat([pd.read_csv(f, dtype=str, usecols=['年月日', '場', 'R', '馬番', '馬名', '着順']) for f in sorted(glob.glob(f'{ST}/jra/data/*/*_horses.csv.gz'))], ignore_index=True)
R = pd.concat([pd.read_csv(f, dtype=str, usecols=['年月日', '場', 'R', '格', '芝ダ', 'レース名']) for f in sorted(glob.glob(f'{ST}/jra/data/*/*_races.csv.gz'))], ignore_index=True).drop_duplicates(['年月日', '場', 'R'])
H['日'] = num(H['年月日']); H = H.dropna(subset=['日']); H['日'] = H['日'].astype('int64')

# ---- 3. AI の見込み（M8）と、対象のレース ----
K = ['年月日', '場', 'R', '馬番']
P = pd.concat([pd.read_csv(f, dtype={k: str for k in K}, usecols=K + ['勝', '3着内', '単勝オッズ', 'p1_EV', 'p3_EV']) for f in sorted(glob.glob(f'{ST}/jra/exp/m8_pred_*.csv.gz'))], ignore_index=True)
P = P.merge(R, on=['年月日', '場', 'R'], how='left')
P = P[(P['芝ダ'] == 'ダート') & P['格'].isin(['GI', 'GII', 'GIII'])].copy()
P = P.merge(H[['年月日', '場', 'R', '馬番', '馬名', '日']], on=K, how='left')
P = P[P['p1_EV'].notna() & P['馬名'].notna()].copy()
P['rid'] = P.groupby(['年月日', '場', 'R']).ngroup()
P['p1'] = P['p1_EV'] / P.groupby('rid')['p1_EV'].transform('sum'); P['p3'] = P['p3_EV']
iv = 1 / pd.to_numeric(P['単勝オッズ'], errors='coerce'); P['pm'] = iv / iv.groupby(P['rid']).transform('sum')
P['勝'] = pd.to_numeric(P['勝'], errors='coerce').fillna(0).astype(int); P['3着内'] = pd.to_numeric(P['3着内'], errors='coerce').fillna(0).astype(int)
P['単払'] = P['勝'] * pd.to_numeric(P['単勝オッズ'], errors='coerce').fillna(0) * 100

# ---- 4. 前走：中央の前の競走の日と、交流戦の前の競走の日（その日より前のいちばん新しいもの）----
P = P.sort_values('日'); Hs = H[['馬名', '日']].drop_duplicates().sort_values('日').rename(columns={'日': '中央前走日'})
P = pd.merge_asof(P, Hs.assign(日=Hs['中央前走日']), on='日', by='馬名', allow_exact_matches=False, direction='backward')
Xs = X[['馬名', '日', '交流着', 'レース名']].rename(columns={'レース名': '交流名'}).sort_values('日')
P = pd.merge_asof(P, Xs.assign(交流日=Xs['日']), on='日', by='馬名', allow_exact_matches=False, direction='backward')
P['交流前走'] = P['交流日'].notna() & (P['中央前走日'].isna() | (P['交流日'] > P['中央前走日']))
P['交流3着内'] = P['交流前走'] & (P['交流着'] <= 3)
P['期'] = np.where(P['日'] <= 20231231, 'A', 'B')
print(f"対象：中央のダート重賞 {P['rid'].nunique()} レース・{len(P)} 頭（{P['年月日'].min()}〜{P['年月日'].max()}）／交流前走 {int(P['交流前走'].sum())} 頭（うち交流戦で3着内 {int(P['交流3着内'].sum())}）")

def boot(G, pairs, B=2000):
    du, ix = np.unique(G['日'].to_numpy(), return_inverse=True); W = rng.poisson(1.0, (B, len(du))); out = {}
    for name, (a, b) in pairs.items():
        sa = np.bincount(ix, G[a].to_numpy(float), len(du)); sb = np.bincount(ix, G[b].to_numpy(float), len(du))
        with np.errstate(invalid='ignore', divide='ignore'): out[name] = (sa.sum() / sb.sum(), (W @ sa) / (W @ sb))
    return out

def table(P, label):
    print(f'\n■ {label}')
    res = {}
    for per in 'AB':
        Q = P[P['期'] == per]; G = Q[['日']].copy()
        groups = {'交流前走': Q['交流前走'], 'うち交流戦で3着内': Q['交流3着内'], 'それ以外': ~Q['交流前走']}
        pairs = {}
        for g, m in groups.items():
            m = m.to_numpy()
            for c in ('勝', '3着内', 'p1', 'p3', 'pm'): G[f'{c}_{g}'] = Q[c].to_numpy() * m
            pairs[f'a1_{g}'] = (f'勝_{g}', f'p1_{g}'); pairs[f'a3_{g}'] = (f'3着内_{g}', f'p3_{g}'); pairs[f'm1_{g}'] = (f'勝_{g}', f'pm_{g}')
        Rb = boot(G, pairs)
        for g, m in groups.items():
            S = Q[m.to_numpy()]
            if len(S) == 0: print(f' {per} {g}：0頭'); continue
            f = lambda k: f"{Rb[k][0]:.2f}（{np.nanpercentile(Rb[k][1], 2.5):.2f}〜{np.nanpercentile(Rb[k][1], 97.5):.2f}）"
            res[(per, g)] = (np.nanpercentile(Rb[f'a3_{g}'][1], 2.5), np.nanpercentile(Rb[f'a3_{g}'][1], 97.5), Rb[f'a3_{g}'][0])
            print(f" {per} {g}：{len(S)}頭・1着 {int(S['勝'].sum())}（AI の見込み {S['p1'].sum():.1f}）・3着内 {int(S['3着内'].sum())}（AI {S['p3'].sum():.1f}）"
                  f"・1着の実際÷AI {f(f'a1_{g}')}・3着内の実際÷AI {f(f'a3_{g}')}・1着の実際÷市場 {f(f'm1_{g}')}・単勝の回収 {S['単払'].mean():.0f}%")
    return res

res = table(P, 'ダートの重賞（G1・G2・G3）')
ok = all((per, '交流前走') in res and res[(per, '交流前走')][0] > 1 for per in 'AB')
print('\n■ 決めごとの判断：', 'A・B とも交流前走の3着内の実際÷AI の幅の下の端が1より上 → AI が低く見すぎ。交流戦を足す作り直しを別の決めごとで試す' if ok else '条件を満たさない → 交流戦は足さない（数だけ残す）')
table(P[P['格'] == 'GI'], '数だけ：G1 だけ')
