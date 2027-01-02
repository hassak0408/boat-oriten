"""地方：中央での成績の材料（検証計画 CJ1）。地方の出馬表には、中央で何着・何人気・どのクラスだったかが無い（通算の走数・勝率だけ）。中央の成績（置き場の jra/data。2016年〜）を、馬名と生まれ年で地方の馬につなぐ。
  table(jra/data の場所) → 中央の平地の1走ごとに、その走りまでの成績をまとめた表（鍵は 名・生年・日）
  attach(X, T) → X（馬名・生年月日・競走年月日 のある表）の馬ごとに、その日より前の最後の中央の走りまでの成績を付ける。中央を走っていない馬は空
  add(H, jra/data, [data_all の場所]) → 学ぶ表 H（競馬場・競走年月日・レース番号・馬番）に、月ごとの出馬表で馬名をつないでから材料の列を足す
材料（NAMES）：走数・勝率・3着内率、最後の中央の走りからの日数、最後の走りと直近5走の 着順の割合・着差（1000mあたりの秒）・人気（オッズから見た強さ）・レースの格（1着賞金）、ダートだけの走数・成績、強さの点数（jk_elo と同じやり方の、中央の平地だけの点数）"""
import glob, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); num = lambda v: pd.to_numeric(v, errors='coerce'); K0 = ['年月日', '場', 'R']
NAMES = ['中_走', '中_勝率', '中_3率', '中_間', '中_着1', '中_差1', '中_市1', '中_賞1', '中_芝1', '中_距1', '中_着5', '中_着5小', '中_差5', '中_差5小', '中_市5', '中_市5大', '中_賞5大', '中_好賞', '中_ダ走', '中_ダ3率', '中_ダ着5', '中_ダ差5小', '中_ダ市5', '中_E', '中_E差', '中_障']
kana = lambda s: s.astype(str).str.replace(r'[^ァ-ヶー]', '', regex=True)


def table(jroot, log=None):
    rd = lambda p, c: pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=c) for f in sorted(glob.glob(f'{jroot}/20*/*_{p}.csv.gz'))], ignore_index=True)
    R = rd('races', K0 + ['芝ダ', 'コース', '距離', '賞金']).drop_duplicates(K0, keep='last'); R['障'] = ~R['コース'].str.contains('右|左|直') | ~R['芝ダ'].isin(['芝', 'ダート']); R['距離'] = num(R['距離']); R['賞'] = np.log10(num(R['賞金']).clip(lower=1e5))
    J = rd('horses', K0 + ['馬番', '馬名', '齢', 'タイム', '単勝オッズ', '状態', '着順']).drop_duplicates(K0 + ['馬番', '馬名'], keep='last').merge(R[K0 + ['芝ダ', '距離', '賞', '障']], on=K0, how='inner')
    for c in ('齢', 'タイム', '単勝オッズ', '着順'): J[c] = num(J[c])
    J['名'] = kana(J['馬名']); J = J[J['齢'].between(2, 15) & (J['名'] != '') & (J['着順'].notna() | J['状態'].isin(['競走中止', '中止', '失格']))].copy(); J['生年'] = J['年月日'].str[:4].astype('int64') - J['齢'].astype('int64'); J['日'] = J['年月日'].astype('int64')
    g = J.groupby(K0); n = g['馬名'].transform('size'); J['着率'] = ((J['着順'] - 1) / (n - 1).clip(lower=1)).clip(0, 1).where(J['着順'].notna(), 1.); J['差'] = ((J['タイム'] - g['タイム'].transform('min')) / J['距離'] * 1000).clip(0, 5)
    m = 1 / J['単勝オッズ'].where(J['単勝オッズ'] >= 1); J['市'] = np.log((m / m.groupby([J[k] for k in K0]).transform('sum') * n).clip(1e-3, 50)); J['y1'] = (J['着順'] == 1).astype(float); J['y3'] = (J['着順'] <= 3).astype(float); J['ダ'] = (J['芝ダ'] == 'ダート').astype(float)
    J = J.sort_values(['名', '生年', '日', 'R']).reset_index(drop=True); key = ['名', '生年']; J['障数'] = J.groupby(key)['障'].cumsum().astype(float); O = J[key + ['日', '障数']].copy()
    F = J[~J['障']].copy().reset_index(drop=True); h = F.groupby(key, sort=False); k = h.cumcount() + 1; roll = lambda s, f, w=5: getattr(s.groupby([F['名'], F['生年']], sort=False).rolling(w, min_periods=1), f)().reset_index(level=[0, 1], drop=True).reindex(F.index)
    F['中_走'] = np.log1p(k); F['中_勝率'] = (h['y1'].cumsum() + .2) / (k + 3); F['中_3率'] = (h['y3'].cumsum() + .6) / (k + 3); F['中_着1'] = F['着率']; F['中_差1'] = F['差']; F['中_市1'] = F['市']; F['中_賞1'] = F['賞']; F['中_芝1'] = 1 - F['ダ']; F['中_距1'] = F['距離']
    F['中_着5'] = roll(F['着率'], 'mean'); F['中_着5小'] = roll(F['着率'], 'min'); F['中_差5'] = roll(F['差'], 'mean'); F['中_差5小'] = roll(F['差'], 'min'); F['中_市5'] = roll(F['市'], 'mean'); F['中_市5大'] = roll(F['市'], 'max'); F['中_賞5大'] = roll(F['賞'], 'max')
    F['中_好賞'] = F['賞'].where(F['y3'] > 0).groupby([F['名'], F['生年']], sort=False).cummax().groupby([F['名'], F['生年']], sort=False).ffill()      # 3着内に来たことのある、いちばん格の高いレース
    D = F[F['ダ'] > 0].copy(); dh = D.groupby(key, sort=False); dk = dh.cumcount() + 1; dr = lambda s, f: getattr(s.groupby([D['名'], D['生年']], sort=False).rolling(5, min_periods=1), f)().reset_index(level=[0, 1], drop=True).reindex(D.index)
    D['中_ダ走'] = np.log1p(dk); D['中_ダ3率'] = (dh['y3'].cumsum() + .6) / (dk + 3); D['中_ダ着5'] = dr(D['着率'], 'mean'); D['中_ダ差5小'] = dr(D['差'], 'min'); D['中_ダ市5'] = dr(D['市'], 'mean'); dc = ['中_ダ走', '中_ダ3率', '中_ダ着5', '中_ダ差5小', '中_ダ市5']
    F = F.join(D[dc]); F[dc] = F.groupby(key, sort=False)[dc].ffill(); F['中_E'] = rating(F)
    F = F.drop_duplicates(key + ['日'], keep='last'); O = O.drop_duplicates(key + ['日'], keep='last').rename(columns={'障数': '中_障'}); T = O.merge(F[key + ['日'] + [c for c in NAMES if c in F]], on=key + ['日'], how='left').sort_values(key + ['日']); c = [c for c in NAMES if c in F]; T[c] = T.groupby(key, sort=False)[c].ffill(); fl = F[key + ['日']].assign(平日=F['日']); T = T.merge(fl, on=key + ['日'], how='left'); T['平日'] = T.groupby(key, sort=False)['平日'].ffill()
    if log: log('中央の成績', len(J), '走 馬', J.groupby(key).ngroups, '平地', len(F))
    return T.sort_values('日').reset_index(drop=True)


def rating(F, start=1500., k_new=100., k_old=50.):
    """強さの点数（jk_elo.add_elo の馬の点数と同じ動かし方。同じ日のレースは、その日の前の点数で見込む）。その走りの結果まで入れた点数を返す"""
    f = F['着順'].to_numpy(float); u = pd.factorize(F['名'] + '|' + F['生年'].astype(str))[0]; r = F.groupby(K0, sort=False).ngroup().to_numpy(); d = F['日'].to_numpy(); ok = ~np.isnan(f); S = np.full(u.max() + 1, start); C = np.zeros(u.max() + 1, int); out = np.full(len(F), np.nan); o = np.lexsort((r, d)); dd, rr = d[o], r[o]; cut = np.flatnonzero(np.r_[True, dd[1:] != dd[:-1], True])
    for a, b in zip(cut[:-1], cut[1:]):
        ii = o[a:b]; jj = ii[ok[ii]]; rj = r[jj]; c = np.flatnonzero(np.r_[True, rj[1:] != rj[:-1], True]); new = []
        for x, y in zip(c[:-1], c[1:]):
            i = jj[x:y]; m = len(i)
            if m < 2: continue
            R = S[u[i]]; E = ((1 / (1 + 10 ** ((R[None, :] - R[:, None]) / 400))).sum(1) - .5) / (m - 1); p = f[i]; W = ((p[None, :] > p[:, None]).sum(1) + .5 * ((p[None, :] == p[:, None]).sum(1) - 1)) / (m - 1); new.append((u[i], R + np.where(C[u[i]] < 4, k_new, k_old) * (W - E)))
        for v, z in new: S[v] = z; C[v] += 1
        out[ii] = np.where(C[u[ii]] > 0, S[u[ii]], np.nan)
    return out


def attach(X, T):
    """X の行の順で材料を返す。X：馬名・生年月日・競走年月日（文字）、競馬場・レース番号（中_E差 はレースの中の、点数のある馬の平均との差）"""
    L = pd.DataFrame({'名': kana(X['馬名']).values, '生年': num(X['生年月日'].astype(str).str[:4]).fillna(0).astype('int64').values, '日': X['競走年月日'].astype(str).astype('int64').values, 'i': np.arange(len(X))}).sort_values('日'); M = pd.merge_asof(L, T, on='日', by=['名', '生年'], allow_exact_matches=False).sort_values('i')
    dt = lambda v: pd.to_datetime(pd.Series(v).astype('Int64').astype(str), format='%Y%m%d', errors='coerce'); M['中_間'] = (dt(L.sort_values('i')['日'].values).values - dt(M['平日'].values).values) / np.timedelta64(1, 'D'); M['中_間'] = np.log1p(pd.Series(M['中_間'].values, index=M.index).clip(0, 3000)); g = [X[k].astype(str).values for k in ('競馬場', '競走年月日', 'レース番号')]; M['中_E差'] = M['中_E'].values - pd.Series(M['中_E'].values).groupby(g).transform('mean').values
    return M[NAMES].astype('float32').reset_index(drop=True)


def add(H, jroot, roots, log=None):
    """学ぶ表 H に材料の列を足す（H をそのまま書きかえる）。つながらない行（昔の分など、roots に出馬表の無い行）は空"""
    K = ['競馬場', '競走年月日', 'レース番号']; L = pd.concat([X for r in roots for f in sorted(glob.glob(f'{r}/race/2*/*horselist*.csv.gz')) for X in [pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬番', '馬名', '生年月日'])] if len(X)], ignore_index=True)
    it = lambda v: num(v).fillna(-1).astype(int).astype(str); key = lambda X: X[K[0]].astype(str).str.strip() + '|' + X[K[1]].astype(str) + '|' + it(X[K[2]]) + '|' + it(X['馬番']); L.index = key(L); L = L[~L.index.duplicated(keep='last')]; Z = L[['馬名', '生年月日']].reindex(key(H).values).fillna(''); Z = Z.assign(**{k: H[k].values for k in K}); A = attach(Z, table(jroot, log)); ok = Z['馬名'].values != ''
    for c in NAMES: H[c] = A[c].values
    if log: log('中央の成績を付けた', len(H), '馬名の分かる行', round(float(ok.mean()), 4), '中央の成績のある行', round(float(H['中_走'].notna().mean()), 3))

