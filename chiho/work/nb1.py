# NB1：地方の1着の見込みが強い馬で高めに出ていないか（検証計画 NB1。決めごとは数える前に書いた：df5ecba）
import json, glob, os, numpy as np, pandas as pd
from nqbase import build, Fit
B = [0, .05, .10, .20, .30, .40, .50, 1.01]; L = ['〜5', '5〜10', '10〜20', '20〜30', '30〜40', '40〜50', '50〜']
def table(p, y, per, nm):
    T = pd.DataFrame({'b': pd.cut(p, B, labels=L, right=False), 'per': per, 'y': y, 'p': p}).groupby(['b', 'per'], observed=True).agg(頭=('y', 'size'), 勝=('y', 'sum'), 見=('p', 'sum'))
    T['実÷見'] = (T['勝'] / T['見']).round(3); print(nm); print(T.reset_index().pivot(index='b', columns='per', values=['頭', '実÷見']).to_string())
Dn, _ = build(); Db, _ = build(jcol='pl_1_b_def')
for D, nm in ((Db, '確かめ1：RT1 の前（b）'), (Dn, '確かめ1：RT1 入り（n、今の本番の形）')):
    per = np.where(D['年'] <= 2023, 'A', 'B'); y = D['勝'].to_numpy().astype(float)
    print(nm, '1着の当て分け A', round(float(-np.log(D.loc[(y == 1) & (per == 'A'), 'p1']).mean()), 5), 'B', round(float(-np.log(D.loc[(y == 1) & (per == 'B'), 'p1']).mean()), 5))
    table(D['p1'].to_numpy(), y, per, nm)
# 前向き：11/17〜12/11 の本物の一覧（RT1 は 12/11 から）
rows = []
for f in sorted(glob.glob('/home/claude/chiho-keiba/data/picks/2026*.json')):
    b = os.path.basename(f)[:-5]
    if not b.isdigit() or not ('20261117' <= b <= '20261211'): continue
    o = json.load(open(f, encoding='utf-8')); res = pd.read_csv(f'/home/claude/chiho-keiba/data/daily/{b}/race_horselist.csv.gz', dtype=str, keep_default_na=False).set_index(['競馬場', 'レース番号', '馬番'])['着順'].to_dict()
    for r in o['レース']:
        ps = np.array([h['p1'] for h in r['馬']]); ps = ps / ps.sum()
        for h, q in zip(r['馬'], ps): rows.append(dict(日=b, p=q, 着=pd.to_numeric(res.get((r['場'], str(r['R']), str(h['馬番'])), ''), errors='coerce')))
W = pd.DataFrame(rows).dropna(subset=['着']); table(W['p'].to_numpy(), (W['着'] == 1).to_numpy().astype(float), np.where(W['日'] <= '20261129', 'A(〜11/29)', 'B(11/30〜)'), '前向き（本物の一覧、11/17〜12/11）')
# 確かめ2：RT1 入りの見込みを p^τ に
F = Fit(Dn); X = np.log(F.p)[:, None]
ok = F.test(X, '確かめ2：p^τ（値は τ−1）', lam=0.0)
