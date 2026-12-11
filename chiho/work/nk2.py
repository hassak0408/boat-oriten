# NK2（数だけ。判断はしない）：「1頭抜け」のレースは3着を当てるゲームか。札ごとに、1着・2着・3着に AI の何番手（指数の順）が来たか（地方5場 2021〜26年。指数は NK1 と同じ作り方）
import glob, numpy as np, pandas as pd
ST = '/home/claude/chiko-keiba'.replace('chiko', 'chiho'); K = ['競馬場', '競走年月日', 'レース番号']
P = pd.concat([pd.read_csv(f'{ST}/data/exp/nk_m6_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '年', 'pl_1_EV']) for y in range(2021, 2027)], ignore_index=True)
P['馬番'] = pd.to_numeric(P['馬番'], errors='coerce'); P = P.dropna(subset=['馬番', 'pl_1_EV'])
F = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬番', '着順']) for f in sorted(glob.glob(f'{ST}/data/race/202[1-6]*/*horselist*.csv.gz'))], ignore_index=True)
F['馬番'] = pd.to_numeric(F['馬番'], errors='coerce'); F['着'] = pd.to_numeric(F['着順'], errors='coerce'); F['レース番号'] = F['レース番号'].astype(str).str.lstrip('0')
P['レース番号'] = P['レース番号'].astype(str).str.lstrip('0')
M = P.merge(F[K + ['馬番', '着']].drop_duplicates(K + ['馬番']), on=K + ['馬番'], how='left')
rows = []
for k, g in M.groupby(K, sort=False):
    if len(g) < 5 or g['着'].isna().all(): continue
    p1 = g['pl_1_EV'].to_numpy(); n = len(g); idx = np.clip(np.round(50 + 10 / np.log(2) * np.log(np.maximum(p1, 1e-4) * n) - 1), 0, 100)
    o = list(np.lexsort((-p1, -idx))); rk = np.empty(n, int); rk[o] = np.arange(1, n + 1)
    lab = '1頭抜け' if idx[o[0]] - idx[o[1]] >= 10 else ('2頭抜け' if idx[o[2]] < 50 else '拮抗')
    fin = g['着'].to_numpy(); pos = {}
    for place in (1, 2, 3):
        w = np.where(fin == place)[0]
        if len(w) != 1: break
        pos[place] = rk[w[0]]
    if len(pos) == 3: rows.append((lab, n, pos[1], pos[2], pos[3], fin[o[0]]))
R = pd.DataFrame(rows, columns=['札', '頭数', '1着', '2着', '3着', '1位の着'])
print(f'{len(R):,}レース（同着などを除く）')
band = lambda s: pd.cut(s, [0, 1, 2, 3, 5, 99], labels=['1位', '2位', '3位', '4〜5位', '6位以下']).value_counts(normalize=True).reindex(['1位', '2位', '3位', '4〜5位', '6位以下']).mul(100).round(1).tolist()
for lab in ('1頭抜け', '2頭抜け', '拮抗'):
    Q = R[R['札'] == lab]; a = Q['1位の着']
    print(f'\n■ {lab}（{len(Q):,}レース）：指数1位の着 1着 {(a == 1).mean() * 100:.1f}%・2着 {(a == 2).mean() * 100:.1f}%・3着 {(a == 3).mean() * 100:.1f}%・4着以下 {(a > 3).mean() * 100:.1f}%')
    for place in ('1着', '2着', '3着'):
        print(f'  {place}に来た馬の指数の順：1位・2位・3位・4〜5位・6位以下 = ' + '・'.join(f'{x}%' for x in band(Q[place])))
    S = Q[Q['1位の着'] <= 3]
    print(f'  指数1位が3着内だった時、ほかの2頭がどちらも指数2〜5位 {((S[["1着", "2着", "3着"]].apply(lambda r: sorted(x for x in r if x != 1), axis=1).apply(lambda v: all(2 <= x <= 5 for x in v))).mean() * 100):.1f}%・6位以下が1頭でも入った {((S[["1着", "2着", "3着"]] >= 6).any(axis=1)).mean() * 100:.1f}%')
