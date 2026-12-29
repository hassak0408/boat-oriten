"""KG2（検証計画「同じ3着内でも1着も狙える馬と3着までの馬」）。(1) 馬ごと (2) 軸＝順1と相手の組。使い方：python3 kg2.py STORE　（(3) オッズの歪みは kg2_odds.py）"""
import sys, glob, numpy as np, pandas as pd
ST = sys.argv[1]; K = ['競馬場', '競走年月日', 'レース番号']; five = ['盛岡', '水沢', '園田', '姫路', '笠松']; NK = ['競馬場', '日', 'レ']
def key(d): d['日'] = d['競走年月日'].astype(str).str.replace(r'\D', '', regex=True); d['レ'] = pd.to_numeric(d['レース番号'], errors='coerce').astype('Int64'); return d
D = key(pd.concat([pd.read_csv(f'{ST}/data/exp/nk_m6_pred_{y}.csv.gz', dtype={k: str for k in K}, usecols=K + ['馬番', '年', '人気', 'pl_1_EV', 'pl_3_EV']) for y in range(2021, 2027)], ignore_index=True)); D['馬番'] = pd.to_numeric(D['馬番'], errors='coerce')
R, P = [], []
for y in range(2021, 2027):
    for f in sorted(glob.glob(f'{ST}/data_all/race/{y}*/*horselist*.csv.gz')):
        d = pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬番', '着順']); R.append(d[d['競馬場'].isin(five)])
    for f in sorted(glob.glob(f'{ST}/data_all/race/{y}*/*payback*.csv.gz')):
        d = pd.read_csv(f, dtype=str, keep_default_na=False); P.append(d[d['競馬場'].isin(five)])
R = key(pd.concat(R, ignore_index=True)); P = key(pd.concat(P, ignore_index=True)).drop_duplicates(NK, keep='last'); num = lambda s: pd.to_numeric(s.astype(str).str.replace(',', ''), errors='coerce')
R['馬番'] = num(R['馬番']); R['着'] = num(R['着順']); D = D.merge(R.dropna(subset=['馬番']).drop_duplicates(NK + ['馬番'])[NK + ['馬番', '着']], on=NK + ['馬番']).dropna(subset=['着', '人気', 'pl_3_EV'])
D['n'] = D.groupby(NK)['馬番'].transform('size'); D = D[D['n'] >= 5].copy(); D['期'] = np.where(D['年'] <= 2023, 'A', 'B'); D['度'] = D['pl_1_EV'] / D['pl_3_EV']; D['型'] = np.where(D['度'] <= 0.2, '3着まで', '1着も'); D['順'] = D.groupby(NK)['pl_3_EV'].rank(ascending=False, method='first')
for i in (1, 2, 3): P[f'f{i}'] = num(P[f'複勝組番{i}']); P[f'fy{i}'] = num(P[f'複勝払戻金{i}（円）'])
fk = pd.concat([P[NK + [f'f{i}', f'fy{i}']].rename(columns={f'f{i}': '馬番', f'fy{i}': '複払'}) for i in (1, 2, 3)]).dropna(); D = D.merge(fk.drop_duplicates(NK + ['馬番']), on=NK + ['馬番'], how='left'); D['複払'] = D['複払'].fillna(0.0)
rng = np.random.default_rng(1229); print('レース', D.groupby(NK).ngroups, '／勝ちきり度0.2以下の馬', round((D['型'] == '3着まで').mean() * 100, 1), '%')
print('\n(1) 馬ごと：同じ3着内の見込みの帯の中で（A／B）')
D['帯'] = pd.cut(D['pl_3_EV'], [0, .2, .3, .4, .5, .6, 1], labels=['〜20', '20〜30', '30〜40', '40〜50', '50〜60', '60〜'], right=False)
for b in ('20〜30', '30〜40', '40〜50'):
    for t in ('1着も', '3着まで'):
        q = [D[(D['帯'] == b) & (D['型'] == t) & (D['期'] == g)] for g in 'AB']
        print(f"  3着内{b}%・{t}：{len(q[0]):,}／{len(q[1]):,}頭　1着 {'／'.join(f'{(x.着 == 1).mean() * 100:.1f}' for x in q)}%　2着まで {'／'.join(f'{(x.着 <= 2).mean() * 100:.1f}' for x in q)}%　3着内 {'／'.join(f'{(x.着 <= 3).mean() * 100:.1f}' for x in q)}%　複勝の戻り {'／'.join(f'{x.複払.mean():.0f}' for x in q)}%　人気の平均 {'／'.join(f'{x.人気.mean():.1f}' for x in q)}")
W, B = {}, {}
for r in P.itertuples(index=False): pass
pp = P.set_index(NK)
def pays(cols): 
    o = {}
    for a, b, y in cols:
        for k, u, v, z in zip(pp.index, num(pp[a]), num(pp[b]), num(pp[y])):
            if u == u and v == v and z == z: o[(k, frozenset((int(u), int(v))))] = o.get((k, frozenset((int(u), int(v)))), 0) + z
    return o
W = pays([(f'ワイド組番{i}馬番1', f'ワイド組番{i}馬番2', f'ワイド払戻金{i}（円）') for i in (1, 2, 3)]); B = pays([('馬複組番1', '馬複組番2', '馬複払戻金（円）')])
ax = D[D['順'] == 1][NK + ['馬番', '型', '人気']].rename(columns={'馬番': '軸', '型': '軸型', '人気': '軸人'}); C = D[D['順'].between(2, 6) & D['pl_3_EV'].between(.2, .5, inclusive='left')].merge(ax, on=NK)
ks = list(zip(zip(C['競馬場'], C['日'], C['レ']), (frozenset((int(a), int(b))) for a, b in zip(C['軸'], C['馬番'])))); C['ワ'] = [W.get(k, 0.0) for k in ks]; C['連'] = [B.get(k, 0.0) for k in ks]


def line(nm, Q):
    o = []
    for g in 'AB':
        X = Q[Q['期'] == g]; du, ix = np.unique(X['日'].values, return_inverse=True); w = rng.poisson(1.0, (2000, len(du))).astype(float); s = []
        T = (X['型'] == '1着も').values; c1, c0 = np.bincount(ix, T, len(du)), np.bincount(ix, ~T, len(du))
        for y, lab in (('ワ', 'ワイド'), ('連', '馬連')):
            v = X[y].values; a, b = v[T], v[~T]; d = (w @ np.bincount(ix, v * T, len(du))) / (w @ c1) - (w @ np.bincount(ix, v * ~T, len(du))) / (w @ c0)
            s.append(f"{lab} 的中 {(a > 0).mean() * 100:.1f}／{(b > 0).mean() * 100:.1f}%・戻り {a.mean():.1f}／{b.mean():.1f}%・差 {a.mean() - b.mean():+.1f}（{np.percentile(d, 2.5):+.1f}〜{np.percentile(d, 97.5):+.1f}）")
        o.append(f"    {g}（{T.sum():,}／{(~T).sum():,}点）" + '　'.join(s))
    print(f'  {nm}：1着も狙える相手／3着までの相手\n' + '\n'.join(o))


print('\n(2) 組ごと：軸＝順1、相手＝順2〜6・3着内の見込み20〜50%'); line('全部（判断に使う）', C)
print('  ―数字だけ―')
for b in ('20〜30', '30〜40', '40〜50'): line(f'相手の3着内 {b}%', C[C['帯'] == b])
for lo, hi in ((1, 3), (4, 6), (7, 18)): line(f'相手が窓口の{lo}〜{hi}番人気', C[C['人気'].between(lo, hi)])
print('\n（数字だけ）順1を使わない組：順2〜5どうし、どちらも3着内20〜60%')
E = D[D['順'].between(2, 5) & D['pl_3_EV'].between(.2, .6)][NK + ['馬番', '型', '期', 'pl_3_EV', '度']]; Q = E.merge(E, on=NK + ['期'], suffixes=('', '2')); Q = Q[Q['馬番'] < Q['馬番2']].copy()
ks = list(zip(zip(Q['競馬場'], Q['日'], Q['レ']), (frozenset((int(a), int(b))) for a, b in zip(Q['馬番'], Q['馬番2'])))); Q['ワ'] = [W.get(k, 0.0) for k in ks]; Q['連'] = [B.get(k, 0.0) for k in ks]; Q['数'] = (Q['型'] == '1着も').astype(int) + (Q['型2'] == '1着も').astype(int)
for t, nm in ((2, '2頭とも1着も狙える'), (1, '片方だけ'), (0, '2頭とも3着まで')):
    o = []
    for g in 'AB': x = Q[(Q['数'] == t) & (Q['期'] == g)]; o.append(f"{g} {len(x):,}点 ワイド 的中{(x['ワ'] > 0).mean() * 100:.1f}%・戻り{x['ワ'].mean():.1f}%　馬連 的中{(x['連'] > 0).mean() * 100:.1f}%・戻り{x['連'].mean():.1f}%")
    print(f'  {nm}：' + ' ／ '.join(o))
print('（数字だけ）割り振りで見た型：1着の割り振り ÷ 3着内の割り振り（＝勝ちきり度×3）')
S1 = D['pl_1_EV'] / D.groupby(NK)['pl_1_EV'].transform('sum'); S3 = D['pl_3_EV'] / D.groupby(NK)['pl_3_EV'].transform('sum'); D['比'] = S1 / S3; print('  勝ちきり度0.2以下の馬の比の中ほど', round(D.loc[D['型'] == '3着まで', '比'].median(), 2), '最大', round(D.loc[D['型'] == '3着まで', '比'].quantile(.99), 2), '／0.6以下で 3着まで になる割合', round((D.loc[D['比'] <= 0.6, '型'] == '3着まで').mean() * 100, 1), '％')
for lo, hi in ((0, .6), (.6, 1.0), (1.0, 9)):
    x = D[D['比'].between(lo, hi, inclusive='left') & D['pl_3_EV'].between(.3, .5)]; print(f'  比 {lo}〜{hi}（3着内30〜50%の馬）{len(x):,}頭 1着{(x.着 == 1).mean() * 100:.1f}% 2着まで{(x.着 <= 2).mean() * 100:.1f}% 3着内{(x.着 <= 3).mean() * 100:.1f}% 複勝の戻り{x.複払.mean():.0f}%')
