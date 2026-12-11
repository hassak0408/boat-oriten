# JK3：騎手の腕を場面ごとにすると、次の年も当たるか（検証計画 JK3。決めごとは数える前に書いた：8a1879a）
import numpy as np, pandas as pd, glob
src = open('/home/claude/boat-oriten/chiho/work/jk2.py', encoding='utf-8').read().split("res = {'来る'")[0]
g = {}; exec(src, g); H, ci = g['H'], g['ci']
num = g['num']
R = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=['年月日', '場', 'R', '芝ダ', 'コース']) for f in sorted(glob.glob('/home/claude/chiho-keiba/jra/data/20*/*_races.csv.gz'))], ignore_index=True)
R.loc[~R['コース'].astype(str).str.contains('右|左|直'), '芝ダ'] = '障害'
R['R'] = num(R['R']); H['R'] = num(H['R']); R = R.dropna(subset=['R']).drop_duplicates(['年月日', '場', 'R'], keep='last')
H = H.merge(R[['年月日', '場', 'R', '芝ダ']], on=['年月日', '場', 'R'], how='inner')
SC = [('芝の人気馬・1着', (H['芝ダ'] == '芝') & (H['人気'] <= 3), '勝', 'bw'), ('芝の人気馬・3着内', (H['芝ダ'] == '芝') & (H['人気'] <= 3), '3着内', 'b3'),
      ('ダートの人気馬・1着', (H['芝ダ'] == 'ダート') & (H['人気'] <= 3), '勝', 'bw'), ('ダートの人気馬・3着内', (H['芝ダ'] == 'ダート') & (H['人気'] <= 3), '3着内', 'b3'),
      ('芝の人気薄・3着内', (H['芝ダ'] == '芝') & (H['人気'] >= 6), '3着内', 'b3'), ('ダートの人気薄・3着内', (H['芝ダ'] == 'ダート') & (H['人気'] >= 6), '3着内', 'b3')]
for nm, m, y, b in SC:
    S = H[m]; res = {'来る': [], '来ない': []}; parts = {'来る': [], '来ない': []}; line = []
    for T in (2023, 2024, 2025, 2026):
        Wd = g['base'](S[S['年'].isin([T - 2, T - 1])]); lab = {}
        for j, Q in Wd.groupby('騎手'):
            if len(Q) < 100: continue
            r, lo, hi = ci(Q, y, b)
            if r >= 1.10 and lo > 1: lab[j] = '来る'
            elif r <= 0.90 and hi < 1: lab[j] = '来ない'
        Te = g['base'](S[S['年'] == T]); Te['印'] = Te['騎手'].map(lab).fillna('')
        for k in ('来る', '来ない'):
            Q = Te[Te['印'] == k]
            if len(Q): parts[k].append(Q); res[k].append(Q[y].sum() / Q[b].sum())
        line.append(f"{T}（来る{sum(v == '来る' for v in lab.values())}人 ×{res['来る'][-1] if len(res['来る']) == len([1 for _ in res['来る']]) and parts['来る'] and parts['来る'][-1] is not None else float('nan'):.2f}・来ない{sum(v == '来ない' for v in lab.values())}人）")
    out = []
    for k, sg in (('来る', 1), ('来ない', -1)):
        if not parts[k]: out.append(f'{k} 印なし'); continue
        Q = pd.concat(parts[k]); r = ci(Q, y, b); ok = sum((x - 1) * sg > 0 for x in res[k])
        passed = (r[1] > 1 if sg > 0 else r[2] < 1) and ok >= 3 and len(res[k]) >= 3
        out.append(f"{k} {len(Q):,}回 ×{r[0]:.3f}（{r[1]:.3f}〜{r[2]:.3f}）年ごと {'・'.join(f'{x:.2f}' for x in res[k])} 向き {ok}/{len(res[k])} → {'出す' if passed else '出さない'}")
    print(f'■ {nm}：' + '／'.join(out))
