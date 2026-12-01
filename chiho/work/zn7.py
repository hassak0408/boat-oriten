# ZN7：f の高い所の当たり方と、人気薄で f を縮める直し（検証計画 ZN7。決めごとは数える前に書いた：c640a56）
# (1) f の帯 × 確定の人気の帯で、今の見込み q（pm·e^f をレースの中で1に）の平均と実際の1着の率
# (2) log q' = log pm + b1·f + b2·f·[7番人気以下] + b3·f·[4〜6番人気] を一方の期で決め、もう一方で確かめる（両方の向き）
import glob, numpy as np, pandas as pd
from scipy.optimize import minimize
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']
Z = pd.concat([pd.read_csv(f, dtype={k: str for k in K}) for f in sorted(glob.glob(f'{ST}/data/exp/nk_z2_pred_*.csv.gz'))], ignore_index=True)
Z['馬番'] = pd.to_numeric(Z['馬番'], errors='coerce').astype('Int64'); Z['人気'] = pd.to_numeric(Z['人気'], errors='coerce')
Z = Z[Z['f'].notna() & Z['人気'].notna() & Z['馬番'].notna() & (Z['pm'] > 0)].copy()
q90, q95, q98 = Z['f'].quantile(0.90), Z['f'].quantile(0.95), Z['f'].quantile(0.98)
Z['期'] = np.where(Z['競走年月日'] <= '20231231', 'A', 'B')       # A＝2021〜23、B＝2024〜26
Z = Z.sort_values(K).reset_index(drop=True)
Z['rid'] = Z.groupby(K, sort=False).ngroup()
Z['勝'] = pd.to_numeric(Z['勝'], errors='coerce').fillna(0).astype(int)
# 今の見込み
e = Z['pm'] * np.exp(Z['f']); Z['q'] = e / e.groupby(Z['rid']).transform('sum')
Z['f帯'] = pd.cut(Z['f'], [-np.inf, q90, q95, q98, np.inf], labels=['q90未満', 'q90〜95', 'q95〜98', 'q98以上'], right=False)
Z['人帯'] = np.select([Z['人気'] <= 3, Z['人気'] <= 6], ['1〜3', '4〜6'], '7以下')
pd.set_option('display.width', 250)
print('(1) 当たり方：見込み（q の平均）と実際の1着の率（%）')
for per, nm in (('A', '2021〜23'), ('B', '2024〜26')):
    s = Z[Z['期'] == per]
    T = s.groupby(['f帯', '人帯'], observed=True).agg(頭=('勝', 'size'), 見込み=('q', 'mean'), 実際=('勝', 'mean'))
    T['見込み'] *= 100; T['実際'] *= 100; T['実際÷見込み'] = T['実際'] / T['見込み']
    print(nm); print(T.round(2).to_string())
# (2) 条件付きロジット
def design(d):
    f = d['f'].values; p7 = (d['人気'] >= 7).values.astype(float); p46 = ((d['人気'] >= 4) & (d['人気'] <= 6)).values.astype(float)
    return np.column_stack([f, f * p7, f * p46]), np.log(d['pm'].values), d['rid'].values, d['勝'].values
def keep_one_winner(d):
    w = d.groupby('rid')['勝'].transform('sum'); return d[w == 1]
def nll(beta, X, off, rid, win):
    s = off + X @ beta
    u, start = np.unique(rid, return_index=True)
    m = np.maximum.reduceat(s, start); idx = np.repeat(np.arange(len(u)), np.diff(np.append(start, len(s))))
    ex = np.exp(s - m[idx]); den = np.add.reduceat(ex, start); p = ex / den[idx]
    ll = (s[win == 1] - m - np.log(den)).sum()
    g = X[win == 1].sum(0) - np.add.reduceat(p[:, None] * X, start).sum(0)
    return -ll / len(u), -g / len(u)
fuku, tan = {}, {}
for fn in sorted(glob.glob(f'{ST}/data/race/202[1-6]*/*payback*.csv.gz')):
    P = pd.read_csv(fn, dtype=str, keep_default_na=False)
    for _, r in P.iterrows():
        k = (r['競馬場'], r['競走年月日'], r['レース番号'])
        for i in (1, 2, 3):
            b = pd.to_numeric(r.get(f'複勝組番{i}', ''), errors='coerce'); y = pd.to_numeric(str(r.get(f'複勝払戻金{i}（円）', '')).replace(',', ''), errors='coerce')
            if b == b and y == y: fuku[k + (int(b),)] = float(y)
        b = pd.to_numeric(r.get('単勝組番', ''), errors='coerce'); y = pd.to_numeric(str(r.get('単勝払戻金（円）', '')).replace(',', ''), errors='coerce')
        if b == b and y == y: tan[k + (int(b),)] = float(y)
key = list(zip(Z['競馬場'], Z['競走年月日'], Z['レース番号'], Z['馬番'].astype(int)))
Z['複払'] = [fuku.get(k, 0.0) for k in key]; Z['単払'] = [tan.get(k, 0.0) for k in key]
has = set(k[:3] for k in fuku); Z['払戻あり'] = [k[:3] in has for k in key]
print('\n(2) 直し')
res = {}
for fit, test in (('A', 'B'), ('B', 'A')):
    dfit = keep_one_winner(Z[Z['期'] == fit]); dte = keep_one_winner(Z[Z['期'] == test])
    Xf, of, rf, wf = design(dfit); Xt, ot, rt, wt = design(dte)
    r = minimize(nll, np.array([1.0, 0.0, 0.0]), args=(Xf, of, rf, wf), jac=True, method='L-BFGS-B')
    b = r.x; now_t = nll(np.array([1.0, 0, 0]), Xt, ot, rt, wt)[0]; new_t = nll(b, Xt, ot, rt, wt)[0]
    a_ok = new_t < now_t
    fp_fit = design(Z[Z['期'] == fit])[0] @ b; thr = np.quantile(fp_fit, 0.95)
    T = Z[(Z['期'] == test) & Z['払戻あり']].copy(); T['fp'] = design(T)[0] @ b
    old = T[T['f'] >= q95]; new = T[T['fp'] >= thr]
    b_ok = (new['単払'].mean() >= old['単払'].mean() - 2) and (new['複払'].mean() >= old['複払'].mean() - 2)
    res[fit] = a_ok and b_ok
    print(f"決めた期 {fit} → 確かめる期 {test}：b1 {b[0]:.3f}・b2（7番人気以下）{b[1]:+.3f}・b3（4〜6番人気）{b[2]:+.3f}")
    print(f"  (a) 確かめる期の1着の対数尤度（1レースあたり、小さいほど良い）今の形 {now_t:.5f} → 直した形 {new_t:.5f}：{'良くなった' if a_ok else '良くならない'}")
    print(f"  (b) 今の型（f≥{q95:.3f}）{len(old)}頭 単勝 {old['単払'].mean():.1f}%・複勝 {old['複払'].mean():.1f}%・7番人気以下の割合 {(old['人気']>=7).mean()*100:.0f}%")
    print(f"      直した型（f'≥{thr:.3f}）{len(new)}頭 単勝 {new['単払'].mean():.1f}%・複勝 {new['複払'].mean():.1f}%・7番人気以下の割合 {(new['人気']>=7).mean()*100:.0f}%：{'満たす' if b_ok else '満たさない'}")
print('\n判断：', '両方の向きで満たした＝直した型を、これからのレースで並べて数える' if all(res.values()) else '満たさない向きがある＝記録して終わる')
