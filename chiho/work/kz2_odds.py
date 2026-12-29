# KG2 の (3)：オッズの歪み（WD10 と同じ値打ち）を、組の2頭の型（1着も狙える＝勝ちきり度0.2より上／3着まで＝0.2以下）で分ける（検証計画 KG2。数える前に書いた：e738a57）。下ごしらえは wd10.py と同じ
import glob, json, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/boat-oriten/chiho/jra'); import jk_wide
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']
AN = '/home/claude/boat-oriten/chiho/an'; V = json.load(open(f'{AN}/nar_fix.json', encoding='utf-8'))['体の大きさの直し']['値']
WC = json.load(open(f'{AN}/wide_calib.json', encoding='utf-8'))
WD8 = dict(c=0.3397, a=0.5826, b=0.5940); WD9 = dict(c=0.4509, ai=0.4785, ww=0.1531, w3=0.5749)
L = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
rng = np.random.default_rng(1220)
# nqbase の下ごしらえの表（nq2_h）が手元に無いので、本番の順を学ぶモデルの見込み（nk_rt1_pred）をそのまま使う（枠・偏り・体の大きさの直しは入らない。WD10 との小さな違い）
D = pd.read_csv(f'{ST}/data/exp/nk_rt1_pred_2026.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', 'n', 'pl_1_n_def', 'pl_3_n_def']); D['馬番'] = pd.to_numeric(D['馬番'], errors='coerce'); D = D.dropna(subset=['馬番'])
D = D[(D['競走年月日'].astype(str) >= '20260301') & (D['競走年月日'].astype(str) <= '20261130')].rename(columns={'pl_1_n_def': 'p', 'pl_3_n_def': 'p3'}).copy()
# オッズと払戻
O = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(f'{ST}/data/odds/2026*/*_odds.csv.gz'))], ignore_index=True)
O = O[O['賭式'].isin(['ワイド', '３連複'])].copy()
for c in ('番号1', '番号2', '番号3', 'オッズ'): O[c] = pd.to_numeric(O[c], errors='coerce')
O = O.drop_duplicates(K + ['賭式', '番号1', '番号2', '番号3'], keep='last')
P = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(f'{ST}/data/race/2026*/01_*payback*.csv.gz'))], ignore_index=True).drop_duplicates(K, keep='last')
WP = {}
for _, x in P.iterrows():
    d = {}
    for i in (1, 2, 3):
        a, b, y = x.get(f'ワイド組番{i}馬番1'), x.get(f'ワイド組番{i}馬番2'), x.get(f'ワイド払戻金{i}（円）')
        try: d[frozenset((int(float(a)), int(float(b))))] = d.get(frozenset((int(float(a)), int(float(b)))), 0) + float(str(y).replace(',', ''))
        except (TypeError, ValueError): pass
    WP[(x['競馬場'], str(x['競走年月日']), str(int(float(x['レース番号']))))] = d
OG = {k: g for k, g in O.groupby(K)}
L26 = pd.read_pickle('/tmp/kz8_l26.pkl')
T = []
for k, g in D.groupby(K):
    kk = (k[0], k[1], str(int(float(k[2]))))
    od = OG.get((k[0], k[1], k[2])) if (k[0], k[1], k[2]) in OG else OG.get(kk)
    pay = WP.get(kk)
    if od is None or pay is None or len(pay) != 3 or len(g) < 5: continue
    w = od[(od['賭式'] == 'ワイド') & (od['オッズ'] > 0)]
    if not len(w): continue
    nums = g['馬番'].astype(int).to_numpy(); p1 = g['p'].to_numpy(); p1 = p1 / p1.sum(); p3 = g['p3'].to_numpy(); win = dict(zip(nums, p1 / p3 > 0.2)); q3 = dict(zip(nums, p3))
    M = jk_wide.pairprob(p1, WC['λ2'], WC['λ3']); pos = {int(x): i for i, x in enumerate(nums)}
    for (a1, a2), o in zip(w[['番号1', '番号2']].astype(int).to_numpy(), w['オッズ'].to_numpy()):
        if a1 not in pos or a2 not in pos: continue
        ai = float(np.interp(M[pos[a1], pos[a2]], WC['見込み'], WC['直した見込み'])); b8 = 1 / (1 + np.exp(-(WD8['c'] + WD8['a'] * L(ai) + WD8['b'] * L(min(0.75 / o, 0.99)))))
        T.append((k[1], k[0] + str(k[2]), b8, ai, o, pay.get(frozenset((a1, a2)), 0.0), int(win[a1]) + int(win[a2]), min(q3[a1], q3[a2]), L26.get((k[0].strip(),str(k[1]),int(float(k[2])),int(a1)),0), L26.get((k[0].strip(),str(k[1]),int(float(k[2])),int(a2)),0)))
T = pd.DataFrame(T, columns=['日', 'R', 'b', 'ai', 'o', '払', '型', 'min3', 'j1', 'j2']); T['期'] = np.where(T['日'] <= '20260731', '前半', '後半'); T['v'] = T['b'] * T['o']; T['va'] = T['ai'] * T['o']
print(f"{T['日'].nunique()}日・{T.groupby(['日','R']).ngroups}レース・{len(T):,}組")


def show(nm, S):
    o = []
    for pr in ('前半', '後半'):
        x = S[S['期'] == pr]
        if len(x) < 30: o.append(f'{pr} {len(x)}点'); continue
        du, ix = np.unique(x['日'].to_numpy(), return_inverse=True); W = rng.poisson(1.0, (2000, len(du))).astype(float); bs = (W @ np.bincount(ix, x['払'].to_numpy(), len(du))) / (W @ np.bincount(ix, None, len(du)))
        o.append(f"{pr} {len(x):,}点・AIの見込み{x['ai'].mean() * 100:.1f}%・的中{(x['払'] > 0).mean() * 100:.1f}%・戻り{x['払'].mean():.1f}%（{np.percentile(bs, 2.5):.0f}〜{np.percentile(bs, 97.5):.0f}）")
    print(f'  {nm}：' + ' ／ '.join(o))



T['小']=T[['j1','j2']].min(axis=1); T['大']=T[['j1','j2']].max(axis=1); T['札']=np.where(T['小']==-1,'買われすぎを含む',np.where(T['大']==1,'甘い騎手を含む（買われすぎなし）','ふつうどうし'))
for t,S0 in (('AIの見込み×オッズ 1以上',T[T['va']>=1.0]),('同・低い方の3着内20%以上',T[(T['va']>=1.0)&(T['min3']>=.2)]),('同・低い方の3着内35%以上',T[(T['va']>=1.0)&(T['min3']>=.35)]),('0.8以上・低い方35%以上',T[(T['va']>=0.8)&(T['min3']>=.35)])):
    print('##',t); show('全部',S0)
    for nm in ('甘い騎手を含む（買われすぎなし）','ふつうどうし','買われすぎを含む'): show(nm,S0[S0['札']==nm])
