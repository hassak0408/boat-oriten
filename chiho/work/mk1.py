# MK1：地方の人気の作られ方と、そのずれ（検証計画 MK1。決めごとは数える前に書いた：a3b6698）
# (i) 市場の頭の中：log pm（レースの中の平均を引く）を材料で説明する最小二乗
# (ii) 市場のずれ：1着の条件付きロジット（log pm を係数1で入れる）の材料の係数 γ。2021〜23 で候補（|z|≥3）、2024〜26 で確かめ（同じ向き・|z|≥2）
import glob, numpy as np, pandas as pd
from scipy.optimize import minimize
rng = np.random.default_rng(1202)
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']
# ---- 出馬表・成績（全部の場、2019年6月から）----
UC = ['競馬場', '競走年月日', 'レース番号', '枠番', '馬番', '馬名', '性', '齢', '生年月日', '騎手名', '負担重量', '馬体重増減', '着順', 'タイム', '上がり3F', '人気']
hs, rl = [], []
for d in sorted(glob.glob(f'{ST}/data_all/race/2*')):
    if d.rsplit('/', 1)[1] < '201906': continue
    for f in glob.glob(f'{d}/*horselist*.csv.gz'): hs.append(pd.read_csv(f, dtype=str, usecols=lambda c: c in UC))
    for f in glob.glob(f'{d}/*racelist*.csv.gz'): rl.append(pd.read_csv(f, dtype=str, usecols=lambda c: c in K + ['距離']))
H = pd.concat(hs, ignore_index=True); RL = pd.concat(rl, ignore_index=True).drop_duplicates(K)
H = H[~H['競馬場'].str.contains('帯広', na=False)].drop_duplicates(K + ['馬番'])
H = H.merge(RL, on=K, how='left')
H['dt'] = pd.to_datetime(H['競走年月日'], format='%Y%m%d', errors='coerce')
H['id'] = H['馬名'].fillna('') + '|' + H['生年月日'].fillna(''); H['騎手名'] = H['騎手名'].fillna('')
for c, n in (('着順', '着'), ('人気', '人'), ('上がり3F', '上3'), ('距離', '距'), ('馬番', '番'), ('枠番', '枠'), ('齢', '齢n')):
    H[n] = pd.to_numeric(H[c], errors='coerce')
H['秒'] = pd.to_numeric(H['タイム'], errors='coerce') / 10
H['増減'] = pd.to_numeric(H['馬体重増減'].str.replace('+', '', regex=False), errors='coerce')
H['減量'] = H['負担重量'].fillna('').str.contains('[▲△☆◇★]')
H['rk'] = H.groupby(K)['上3'].rank(method='min')
w = H[H['着'] == 1].groupby(K)['秒'].min().rename('勝ち秒'); H = H.join(w, on=K); H['差'] = H['秒'] - H['勝ち秒']
print('出馬表', len(H), '行')
# ---- 前走（走った回だけ）----
R = H[H['着'].notna()].sort_values(['dt', 'レース番号']).copy()
R['前着'] = R['着']; R['前人'] = R['人']; R['前差'] = R['差']; R['前場'] = R['競馬場']; R['前距'] = R['距']; R['前上3順'] = R['rk']; R['前騎手'] = R['騎手名']; R['前dt'] = R['dt']
R['走数'] = R.groupby('id').cumcount() + 1
prev = R[['id', 'dt', '前着', '前人', '前差', '前場', '前距', '前上3順', '前騎手', '前dt', '走数']].sort_values('dt')
# ---- 騎手の前の365日の勝率（全部の場）----
J = R.groupby(['騎手名', 'dt']).agg(乗=('着', 'size'), 勝=('着', lambda s: (s == 1).sum())).reset_index().sort_values(['dt'])
J['c乗'] = J.groupby('騎手名')['乗'].cumsum(); J['c勝'] = J.groupby('騎手名')['勝'].cumsum()
# ---- 対象：5場 2021〜2026（ZN と同じ）----
Z = pd.concat([pd.read_csv(f, dtype={k: str for k in K}) for f in sorted(glob.glob(f'{ST}/data/exp/nk_z2_pred_*.csv.gz'))], ignore_index=True)
Z['番'] = pd.to_numeric(Z['馬番'], errors='coerce'); Z['人気'] = pd.to_numeric(Z['人気'], errors='coerce')
Z = Z[Z['番'].notna() & Z['人気'].notna() & (Z['pm'] > 0)].copy()
T = Z.merge(H[K + ['番', 'id', 'dt', '騎手名', '減量', '枠', '増減', '齢n', '性', '距']], on=K + ['番'], how='left')
T = T[T['dt'].notna()].sort_values('dt')
T = pd.merge_asof(T, prev.rename(columns={'dt': 'pdt'}), left_on='dt', right_on='pdt', by='id', allow_exact_matches=False)
for col, sh in (('a', 1), ('b', 366)):
    q = T[['騎手名', 'dt']].copy(); q['t'] = q['dt'] - pd.Timedelta(days=sh); q['i'] = np.arange(len(q)); q = q.sort_values('t')
    m = pd.merge_asof(q, J[['騎手名', 'dt', 'c乗', 'c勝']].rename(columns={'dt': 'jt'}), left_on='t', right_on='jt', by='騎手名').sort_values('i')
    T['乗' + col] = m['c乗'].fillna(0).values; T['勝' + col] = m['c勝'].fillna(0).values
T['騎手率'] = np.where(T['乗a'] - T['乗b'] >= 30, (T['勝a'] - T['勝b']) / (T['乗a'] - T['乗b']).clip(lower=1), np.nan)
T['期'] = np.where(T['競走年月日'] <= '20231231', 'A', 'B')
T = T.sort_values(K + ['番']).reset_index(drop=True); T['rid'] = T.groupby(K, sort=False).ngroup()
T['勝'] = pd.to_numeric(T['勝'], errors='coerce').fillna(0).astype(int)
# ---- 材料（区切りは決めごとのとおり）----
has = T['前着'].notna(); hi, lo = T['騎手率'].quantile(0.90), T['騎手率'].quantile(0.30)
F = {
    '前走1着': T['前着'] == 1, '前走2着': T['前着'] == 2, '前走3着': T['前着'] == 3, '前走4〜5着': T['前着'].between(4, 5), '前走10着以下': T['前着'] >= 10, '前走なし': ~has,
    '前走1番人気': T['前人'] == 1, '前走2〜3番人気': T['前人'].between(2, 3), '前走7番人気以下': T['前人'] >= 7,
    '前走 人気より3つ以上上': (T['前人'] - T['前着']) >= 3, '前走 人気より3つ以上下': (T['前着'] - T['前人']) >= 3,
    '前走 勝ち': T['前差'] <= 0, '前走 0.5秒以内': (T['前差'] > 0) & (T['前差'] <= 0.5), '前走 1.0秒以内': (T['前差'] > 0.5) & (T['前差'] <= 1.0), '前走 2.0秒より大きい': T['前差'] > 2.0,
    '間隔14日以内': (T['dt'] - T['前dt']).dt.days <= 14, '間隔36〜90日': (T['dt'] - T['前dt']).dt.days.between(36, 90), '間隔91日以上': (T['dt'] - T['前dt']).dt.days >= 91,
    '前走と違う場': has & (T['前場'] != T['競馬場']), '距離200m以上短縮': (T['距'] - T['前距']) <= -200, '距離200m以上延長': (T['距'] - T['前距']) >= 200,
    '前走上がり1位': T['前上3順'] == 1, '前走上がり2〜3位': T['前上3順'].between(2, 3),
    '乗り替わり': has & (T['騎手名'] != T['前騎手']), '減量騎手': T['減量'].fillna(False).astype(bool),
    '1〜2枠': T['枠'] <= 2, '7〜8枠': T['枠'] >= 7, '体重+10kg以上': T['増減'] >= 10, '体重−10kg以下': T['増減'] <= -10,
    '2歳': T['齢n'] == 2, '3歳': T['齢n'] == 3, '7歳以上': T['齢n'] >= 7, '牝馬': T['性'] == '牝',
    '騎手勝率 上位10%': T['騎手率'] >= hi, '騎手勝率 下位30%': T['騎手率'] <= lo, 'キャリア1〜2戦': T['走数'].between(1, 2),
}
names = list(F); X = np.column_stack([F[k].fillna(False).astype(float).values for k in names])
import sys
WITH_F = len(sys.argv) > 1 and sys.argv[1] == 'f'      # 数字だけ：log pm に今の f も足した所から見る（f がもうそのずれを持っているか）
off = np.log(T['pm'].values) + (pd.to_numeric(T['f'], errors='coerce').fillna(0).values if WITH_F else 0); rid = T['rid'].values; win = T['勝'].values
def fit(mask):
    idx = np.where(mask)[0]; r = rid[idx]; ok = pd.Series(win[idx]).groupby(r).transform('sum').values == 1; idx = idx[ok]
    Xs, os_, rs, ws = X[idx], off[idx], rid[idx], win[idx]
    _, start = np.unique(rs, return_index=True); cnt = np.diff(np.append(start, len(rs))); rep = np.repeat(np.arange(len(start)), cnt)
    def nll(g):
        s = os_ + Xs @ g; m = np.maximum.reduceat(s, start); ex = np.exp(s - m[rep]); den = np.add.reduceat(ex, start); p = ex / den[rep]
        ll = (s[ws == 1] - m - np.log(den)).sum(); gr = Xs[ws == 1].sum(0) - np.add.reduceat(p[:, None] * Xs, start).sum(0)
        return -ll, -gr
    r = minimize(nll, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B'); g = r.x
    s = os_ + Xs @ g; m = np.maximum.reduceat(s, start); ex = np.exp(s - m[rep]); den = np.add.reduceat(ex, start); p = ex / den[rep]
    Ex = np.add.reduceat(p[:, None] * Xs, start); Hm = (Xs * p[:, None]).T @ Xs - Ex.T @ Ex
    se = np.sqrt(np.diag(np.linalg.pinv(Hm))); return g, se, len(start)
def market(mask):      # (i) log pm をレースの中で平均を引いて、材料（同じく平均を引く）で説明
    d = pd.DataFrame(X[mask], columns=names); y = pd.Series(off[mask]); r = rid[mask]
    yd = y - y.groupby(r).transform('mean'); Xd = d - d.groupby(r).transform('mean')
    b, *_ = np.linalg.lstsq(Xd.values, yd.values, rcond=None); return b
mA = (T['期'] == 'A').values; mB = (T['期'] == 'B').values
if len(sys.argv) > 1 and sys.argv[1] == 'kata':      # 数字だけ：来にくい型（f の下位1割）・来やすい型（上位1割）に多い材料
    fv = pd.to_numeric(T['f'], errors='coerce'); lo10, hi10 = fv.quantile(0.10), fv.quantile(0.90)
    tab = pd.DataFrame({'材料': names, '全部%': X.mean(0) * 100, '来にくい型%': X[(fv <= lo10).values].mean(0) * 100, '来やすい型%': X[(fv >= hi10).values].mean(0) * 100})
    tab['来にくい÷全部'] = tab['来にくい型%'] / tab['全部%']; tab['来やすい÷全部'] = tab['来やすい型%'] / tab['全部%']
    kk = T[(fv <= lo10).values]; print('来にくい型', len(kk), '頭 ／人気の分かれ', kk['人気'].clip(upper=7).value_counts(normalize=True).sort_index().round(3).to_dict(), '／1着', round(kk['勝'].mean() * 100, 2), '% ／同じ人気の順の全部の馬の1着', round(T.groupby(T['人気'].clip(upper=7))['勝'].mean().reindex(kk['人気'].clip(upper=7)).mean() * 100, 2), '%')
    pd.set_option('display.width', 250); print(tab.sort_values('来にくい÷全部', ascending=False).round(2).to_string(index=False)); raise SystemExit(0)
gA, sA, nA = fit(mA); gB, sB, nB = fit(mB); bA = market(mA)
out = pd.DataFrame({'材料': names, '割合%': X[mA].mean(0) * 100, '市場の重み(A)': bA, 'ずれγ(A)': gA, 'z(A)': gA / sA, 'ずれγ(B)': gB, 'z(B)': gB / sB})
out['候補'] = out['z(A)'].abs() >= 3
out['確かめられた'] = out['候補'] & (np.sign(out['ずれγ(A)']) == np.sign(out['ずれγ(B)'])) & (out['z(B)'].abs() >= 2)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 100)
print('レース A', nA, 'B', nB, '／騎手勝率のしきい 上位10%', round(float(hi), 3), '下位30%', round(float(lo), 3))
print(out.round(3).to_string(index=False))
# ---- 3. 市場が軽く見すぎる（γ>0）確かめられたずれ：その材料を持つ馬の単勝・複勝の B の回収 ----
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
key = list(zip(T['競馬場'], T['競走年月日'], T['レース番号'], T['番'].astype(int)))
T['複払'] = [fuku.get(k, 0.0) for k in key]; T['単払'] = [tan.get(k, 0.0) for k in key]
races_with = set(k[:3] for k in fuku); T['払あり'] = [k[:3] in races_with for k in key]
def ci(S, col):
    d = S['競走年月日'].values; ds = np.sort(np.unique(d)); ix = np.searchsorted(ds, d); W = rng.poisson(1.0, (1000, len(ds)))
    r = (W @ np.bincount(ix, S[col].values, len(ds))) / (W @ np.bincount(ix, None, len(ds))); return np.percentile(r, [2.5, 97.5])
if WITH_F: raise SystemExit(0)
print('\n3. 市場が軽く見すぎる、確かめられたずれ（2024〜26 の回収）')
for _, row in out[out['確かめられた'] & (out['ずれγ(B)'] > 0)].iterrows():
    S = T[mB & F[row['材料']].fillna(False).values & T['払あり'].values]
    lt, ut = ci(S, '単払'); lf, uf = ci(S, '複払')
    okb = (S['単払'].mean() >= 100 and lt > 95) or (S['複払'].mean() >= 100 and lf > 95)
    print(f"  {row['材料']}：{len(S)}頭 単勝 {S['単払'].mean():.1f}%（{lt:.1f}〜{ut:.1f}）・複勝 {S['複払'].mean():.1f}%（{lf:.1f}〜{uf:.1f}）→ {'これからのレースで数える' if okb else '数えない'}")
print('\n市場が重く見すぎる、確かめられたずれ：', '・'.join(out[out['確かめられた'] & (out['ずれγ(B)'] < 0)]['材料']) or 'なし')
out.to_csv('/home/claude/work/mk1_out.csv', index=False)
