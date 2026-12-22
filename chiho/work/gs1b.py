# GS1b：2018〜24年で選び、2025〜26年に当てる（検証計画 GS1b。決めごとは数える前に書いた：d265ec8）
import itertools, numpy as np, pandas as pd
exec(open('/home/claude/boat-oriten/chiho/work/gs1a.py', encoding='utf-8').read().split('def ci(g):')[0])
rng = np.random.default_rng(1222)
def lo_of(g):
    if len(g) < 30: return np.nan
    du, ix = np.unique(g['日'].to_numpy(), return_inverse=True); W = rng.poisson(1.0, (2000, len(du))).astype(float)
    return np.percentile((W @ np.bincount(ix, g['単'].to_numpy(float), len(du))) / (W @ np.bincount(ix, None, len(du))), 2.5)
TY = {'かなり': lambda d: d['f'] >= 0.4217, 'かなりでない来やすい': lambda d: (d['f'] >= 0.2964) & (d['f'] < 0.4217), '来やすい全部': lambda d: d['f'] >= 0.2964}
PO = {'2〜3': (2, 3), '4〜6': (4, 6), '7〜9': (7, 9), '4〜9': (4, 9), '2〜9': (2, 9)}
RC = {'全部': lambda d: d['人気'] > 0, '不安なレース': lambda d: d['V'], 'それ以外': lambda d: ~d['V']}
rows = []
for (vn, D), (tn, tf), (pn, (a, b)), (rn, rf) in itertools.product((('5場', F5), ('外の場', FO)), TY.items(), PO.items(), RC.items()):
    g = D[tf(D) & D['人気'].between(a, b) & rf(D) & (D['人気'] != 1)]
    tr, te = g[g['年'] <= 2024], g[g['年'] >= 2025]
    rows.append(dict(場=vn, 型=tn, 人気=pn, レース=rn, 選ぶ点=len(tr), 選ぶ=tr['単'].mean(), 選ぶ下=lo_of(tr) if len(tr) >= 300 else np.nan, 確かめる点=len(te), 確かめる=te['単'].mean(), 全部=g['単'].mean(), 全部下=lo_of(g)))
R = pd.DataFrame(rows)
sel = R[(R['選ぶ点'] >= 300) & (R['選ぶ下'] > 100)].copy()
print(f'90のうち、2018〜24年で選ばれたもの：{len(sel)}')
sel['残る'] = (sel['確かめる'] > 100) & (sel['全部下'] > 100)
print(sel.sort_values('確かめる', ascending=False)[['場', '型', '人気', 'レース', '選ぶ点', '選ぶ', '選ぶ下', '確かめる点', '確かめる', '全部', '全部下', '残る']].round(1).to_string(index=False))
print('使える候補（2025〜26年も100%超え、9年の下の端も100%超え）：', int(sel['残る'].sum()))
R.round(2).to_csv('/home/claude/work/gs1b_all.csv', index=False)
