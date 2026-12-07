# FV1：中央・1番人気が来にくい型のレースで、ほかの馬は舐められているか（検証計画 FV1。決めごとは数える前に書いた：2fc65b0）
# V＝1番人気（確定単勝オッズがいちばん低い）が来にくい型（f ≤ −0.2528）のレース、N＝それ以外。組：(a) 2番人気 (b) 3番人気 (c) AI の最上位（1番人気を除く） (d) 来やすい型（1番人気を除く）。
# 1着の実際÷市場（pm をレースで1に）を V・N、期 A・B で。幅は日を単位の95%（2,000回）、差（V−N）も同じ取り直しで。
import glob, numpy as np, pandas as pd
rng = np.random.default_rng(1207)
ST = '/home/claude/chiho-keiba'; K = ['年月日', '場', 'R']; UP, DOWN = 0.165, -0.2528
Z = pd.concat([pd.read_csv(f, dtype={k: str for k in K}, usecols=K + ['馬番', 'f', 'pm', '勝', '3着内', '単勝オッズ']) for f in sorted(glob.glob(f'{ST}/jra/exp/z2r_pred_*.csv.gz'))], ignore_index=True)
A = pd.concat([pd.read_csv(f, dtype={k: str for k in K}, usecols=K + ['馬番', 'p1_EV']) for f in sorted(glob.glob(f'{ST}/jra/exp/m8_pred_*.csv.gz'))], ignore_index=True)
M = Z.merge(A, on=K + ['馬番'], how='inner')
M = M[M['f'].notna() & (M['pm'] > 0) & M['p1_EV'].notna()].copy()
M['rid'] = M.groupby(K).ngroup(); M['pmn'] = M['pm'] / M.groupby('rid')['pm'].transform('sum')
M['勝'] = pd.to_numeric(M['勝'], errors='coerce').fillna(0).astype(int); M['3着内'] = pd.to_numeric(M['3着内'], errors='coerce').fillna(0).astype(int)
M['_no'] = pd.to_numeric(M['馬番'], errors='coerce')
M = M.sort_values(['rid', 'pmn', '_no'], ascending=[True, False, True]); M['人気'] = M.groupby('rid').cumcount() + 1
fav = M[M['人気'] == 1].set_index('rid')['f']; M['V'] = M['rid'].map(fav <= DOWN)
M['AI順'] = M[M['人気'] > 1].groupby('rid')['p1_EV'].rank(ascending=False, method='first');
M['日'] = pd.to_numeric(M['年月日'].astype(str).str.replace('-', '', regex=False).str[:8], errors='coerce').astype('int64')
M['期'] = np.where(M['日'] <= 20231231, 'A', 'B')
M['単払'] = M['勝'] * pd.to_numeric(M['単勝オッズ'], errors='coerce').fillna(0) * 100
G = {'(a) 2番人気': M['人気'] == 2, '(b) 3番人気': M['人気'] == 3, '(c) AIの最上位（1番人気を除く）': M['AI順'] == 1, '(d) 来やすい型（1番人気を除く）': (M['人気'] > 1) & (M['f'] >= UP),
     '数だけ：1番人気': M['人気'] == 1}
print(f"レース {M['rid'].nunique()}（V {M.loc[M['人気'] == 1, 'V'].sum()}）・頭 {len(M)}（{M['年月日'].min()}〜{M['年月日'].max()}）")
hits = []
for name, m in G.items():
    print(f'\n■ {name}')
    for per in 'AB':
        Q = M[(M['期'] == per) & m]
        du, ix = np.unique(Q['日'].to_numpy(), return_inverse=True); W = rng.poisson(1.0, (2000, len(du)))
        out = {}
        for lab, vm in (('V', Q['V'].to_numpy()), ('N', ~Q['V'].to_numpy())):
            a = np.bincount(ix, Q['勝'].to_numpy(float) * vm, len(du)); b = np.bincount(ix, Q['pmn'].to_numpy(float) * vm, len(du))
            with np.errstate(invalid='ignore', divide='ignore'): out[lab] = (a.sum() / b.sum(), (W @ a) / (W @ b))
            S = Q[vm]
            print(f" {per} {lab}：{len(S)}頭・1着 {int(S['勝'].sum())}（市場 {S['pmn'].sum():.1f}）・実際÷市場 {out[lab][0]:.2f}（{np.nanpercentile(out[lab][1], 2.5):.2f}〜{np.nanpercentile(out[lab][1], 97.5):.2f}）・3着内 {int(S['3着内'].sum())}・単勝の回収 {S['単払'].mean():.0f}%")
        d = out['V'][1] - out['N'][1]; lo, hi = np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5)
        print(f" {per} 差（V−N）：{out['V'][0] - out['N'][0]:+.2f}（{lo:+.2f}〜{hi:+.2f}）")
        if not name.startswith('数だけ'): hits.append((name, per, np.nanpercentile(out['V'][1], 2.5) > 1 and lo > 0))
print('\n■ 決めごとの判断')
ok = [n for n in G if not n.startswith('数だけ') and all(h for (nm, p, h) in hits if nm == n)]
print('、'.join(ok) + '：A・B とも条件を満たす（舐められている）' if ok else 'どの組も条件を満たさない（数だけ残す）')
