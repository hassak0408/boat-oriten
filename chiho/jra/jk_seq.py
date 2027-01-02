"""中央：過去の走りを1つずつ読む NN（検証計画 SQ1 の中央版）のための、走りの表。jra/data（成績表）と jra/ses（推定上り）から、平地の1走ごとの結果と条件を並べる。過去の人気・オッズは使わない（中央の一覧の「純粋な評価」に合わせる）。
runs(jroot, ses, K, card) → (U, sq)：U＝1走1行の表（鍵は 年月日・場・R・馬番）、sq＝zen_nn4.fit に渡す物。rows(X, U)＝X の行が U の何番目か"""
import os, sys, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'an'))
import jfeat, cj_feat as CJ
num = jfeat.num; PL = ['札幌', '函館', '福島', '新潟', '東京', '中山', '中京', '京都', '阪神', '小倉']; GO = {'良': 0, '稍重': 1, '重': 2, '不良': 3}
key = lambda X: X['年月日'].astype(str) + '|' + X['場'].astype(str) + '|' + num(X['R']).astype('Int64').astype(str) + '|' + num(X['馬番']).astype('Int64').astype(str)


def runs(jroot, ses, K=10, years=None, card=None):
    R, H = jfeat.read_all(jroot, years); R = R.drop_duplicates(CJ.K0, keep='last'); R['障'] = ~R['コース'].str.contains('右|左|直') | ~R['芝ダ'].isin(['芝', 'ダート']); R['距離'] = num(R['距離']); R['賞'] = np.log10(num(R['賞金']).clip(lower=1e5)); H = H.drop_duplicates(CJ.K0 + ['馬番', '馬名'], keep='last')
    if card is not None:      # 今日の馬（結果なし）
        C = card.assign(障=False, 賞=np.log10(num(card['賞金']).clip(lower=1e5))); C['距離'] = num(C['距離']); R = pd.concat([R, C.drop_duplicates(CJ.K0)[[c for c in R.columns if c in C]]], ignore_index=True); H = pd.concat([H, C[[c for c in H.columns if c in C]].assign(着順='', タイム='', 状態='今日')], ignore_index=True)
    J = H.merge(R[CJ.K0 + ['芝ダ', 'コース', '距離', '賞', '障', '馬場', '角']], on=CJ.K0, how='inner'); J = J[~J['障']].copy(); J = J.merge(CJ.corners(R), on=CJ.K0 + ['馬番'], how='left').merge(CJ.speed(R, J), on=CJ.K0 + ['馬番', '馬名'], how='left')
    for c in ('齢', 'タイム', '着順', '斤量', '馬体重', '増減'): J[c] = num(J[c])
    J['名'] = CJ.kana(J['馬名']); J = J[(J['名'] != '') & num(J['馬番']).notna() & (J['着順'].notna() | J['状態'].isin(['競走中止', '中止', '失格', '今日']))].drop_duplicates(CJ.K0 + ['馬番']).copy(); J['生年'] = J['年月日'].str[:4].astype('int64') - J['齢'].fillna(0).astype('int64'); J['日'] = J['年月日'].astype('int64'); now = (J['状態'] == '今日').to_numpy()
    up = jfeat.up_from_ses(ses); J.index = key(J); J = J[~J.index.duplicated(keep='last')].copy(); now = (J['状態'] == '今日').to_numpy()
    if up is not None: U_ = up[['推上順率', '推上差']]; U_.index = [i for i in up.index]; U_ = U_[~U_.index.duplicated()]; J['推上順率'] = U_['推上順率'].reindex(J.index).values; J['推上差'] = U_['推上差'].reindex(J.index).values
    g = J.groupby(CJ.K0); n = g['馬名'].transform('size').to_numpy(float); ch = J['着順'].to_numpy(float); dead = np.isnan(ch); J['着率'] = np.where(dead, 1., (ch - 1) / np.maximum(n - 1, 1)); F = J.assign(着順=J['着順'].where(~now)); J['E'] = CJ.rating(F.reset_index(drop=True)); J['E相手'] = J.groupby(CJ.K0)['E'].transform('mean'); turf = (J['芝ダ'] == '芝').to_numpy()
    V = pd.DataFrame({'着率': J['着率'].to_numpy(), '1着': (ch == 1) * 1., '3着内': (ch <= 3) * 1., '着差': ((J['タイム'] - g['タイム'].transform('min')) / J['距離'] * 1000).clip(0, 5).to_numpy(), '指数': J['指'].to_numpy(), '初角': J['初角'].to_numpy(), '終角': J['終角'].to_numpy(), '推上順率': J['推上順率'].to_numpy() if '推上順率' in J else np.nan, '推上差': J['推上差'].to_numpy() if '推上差' in J else np.nan,
                      '距離': J['距離'].to_numpy(), '賞': J['賞'].to_numpy(), 'n': n, '馬番率': num(J['馬番']).to_numpy() / n, '斤量': J['斤量'].to_numpy(), '馬体重': J['馬体重'].where(J['馬体重'].between(300, 700)).to_numpy(), '増減': J['増減'].clip(-40, 40).to_numpy(), 'E': J['E'].to_numpy(), 'E相手': J['E相手'].to_numpy(), '齢': J['齢'].to_numpy()}).astype('float32')
    day = pd.to_datetime(J['年月日'], format='%Y%m%d').to_numpy().astype('datetime64[D]').astype(np.int64); rn = num(J['R']).to_numpy(); h = pd.factorize(J['名'] + '|' + J['生年'].astype(str))[0]; o = np.lexsort((rn, day, h)); ho = h[o]; st = np.maximum.accumulate(np.where(np.r_[True, ho[1:] != ho[:-1]], np.arange(len(o)), 0)); pos = np.arange(len(o)); prev = np.full((len(o), K), -1, np.int32)
    for k in range(1, K + 1): j = pos - k; ok = j >= st; prev[o[ok], k - 1] = o[j[ok]]
    for k in range(K): v = prev[:, k]; prev[(v >= 0) & (day[np.maximum(v, 0)] >= day), k] = -1
    pc = J['場'].map({p: i for i, p in enumerate(PL)}).fillna(-1).to_numpy(np.int16); gc = J['馬場'].map(GO).fillna(-1).to_numpy(np.int16); sc = turf.astype(np.int8); X = np.column_stack([turf] + [pc == i for i in range(len(PL))] + [J['コース'].str.contains('外').to_numpy(), J['コース'].str.contains('直').to_numpy()]).astype(np.uint8)
    return J[CJ.K0 + ['馬番', '馬名']], dict(R=V, X=X, prev=prev, B=dict(day=day.astype(np.int32), d=J['距離'].to_numpy(np.float32), pc=pc, gc=gc, gi=gc.copy(), w=J['斤量'].to_numpy(np.float32), z=(J['賞'] * np.log(10)).to_numpy(np.float32), s=sc))


def rows(X, U):
    r = pd.Series(np.arange(len(U)), index=U.index).reindex(key(X)).to_numpy()
    if np.isnan(r).any(): raise RuntimeError(f'走りの表に無い行 {int(np.isnan(r).sum())}')
    return r.astype(np.int64)
