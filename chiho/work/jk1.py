# JK1：はっさくさんの騎手選びの決めごとを、市場（同じ単勝オッズの帯×頭数の馬の平均）とくらべて確かめる（検証計画 JK1。決めごとは数える前に書いた：f0c404d）
import glob, json, numpy as np, pandas as pd
rng = np.random.default_rng(1211)
ST = '/home/claude/chiho-keiba/jra/data'
num = lambda s: pd.to_numeric(s, errors='coerce')
HC = ['年月日', '場', 'R', '枠', '馬番', '馬名', '斤量', '騎手', '減量', '単勝オッズ', '人気', '着順']
H = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=HC) for f in sorted(glob.glob(f'{ST}/20*/*_horses.csv.gz'))], ignore_index=True)
R = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=['年月日', '場', 'R', 'レース名', '芝ダ', 'コース', '距離', '格', '条件', '角', '払戻']) for f in sorted(glob.glob(f'{ST}/20*/*_races.csv.gz'))], ignore_index=True)
R.loc[~R['コース'].astype(str).str.contains('右|左|直'), '芝ダ'] = '障害'
for X in (H, R): X['R'] = num(X['R'])
R = R.dropna(subset=['R']).drop_duplicates(['年月日', '場', 'R'], keep='last')
H = H[~H['騎手'].str.contains(',|円') & (H['騎手'].str.len() <= 10)].copy()
H = H.merge(R, on=['年月日', '場', 'R'], how='inner')
for c in ('枠', '馬番', '斤量', '単勝オッズ', '人気', '距離'): H[c] = num(H[c])
H = H[H['単勝オッズ'].notna() & H['人気'].notna()].copy()
H['着'] = num(H['着順']); H['勝'] = (H['着'] == 1).astype(int); H['3着内'] = (H['着'] <= 3).astype(int)
H['日'] = pd.to_datetime(H['年月日'], format='%Y%m%d'); H['年'] = H['日'].dt.year
KEY = ['年月日', '場', 'R']
H['n'] = H.groupby(KEY)['馬番'].transform('size')
cl = {}
for k, js in zip(map(tuple, R[KEY].values), R['角']):
    try: d = json.loads(js) if js else {}
    except ValueError: d = {}
    if d: cl[k] = d[str(min(int(x) for x in d))]
H['初角'] = [(cl.get(k) or []).index(b) + 1 if b in (cl.get(k) or []) else np.nan for k, b in zip(map(tuple, H[KEY].values), H['馬番'])]
H = H.sort_values(['馬名', '日', 'R'], kind='mergesort').reset_index(drop=True)
g = H.groupby('馬名', sort=False)
H['前初角'] = g['初角'].shift(1); H['前n'] = g['n'].shift(1); H['前走あり'] = g.cumcount() > 0
first_pair = H.groupby(['馬名', '騎手'])['日'].transform('min')
H['テン乗り'] = H['前走あり'] & (first_pair == H['日'])
H['前逃げ'] = H['前初角'] == 1; H['前先行'] = H['前初角'] <= 3; H['差し馬'] = H['前初角'] > H['前n'] / 2
H['軽斤量'] = H['斤量'] <= H.groupby(KEY)['斤量'].transform('mean') - 2
H['減量あり'] = H['減量'].isin(['▲', '△', '☆', '◇', '★'])
H['平場'] = H['レース名'].astype(str).str.strip() == ''
H['重賞'] = H['格'].isin(['GI', 'GII', 'GIII']); H['障害'] = H['芝ダ'] == '障害'; H['芝'] = H['芝ダ'] == '芝'; H['ダ'] = H['芝ダ'] == 'ダート'
H['新馬'] = H['条件'] == '新馬'
H['人気馬'] = H['人気'] <= 3; H['穴'] = H['人気'] >= 6; H['抜け'] = (H['人気'] == 1) & (H['単勝オッズ'] <= 2.0); H['抜けない人気'] = H['人気馬'] & ~H['抜け']
# 騎手の調子（前の14日の勝ち・前の30日の乗った数と勝ち。その日を含まない）
D = H.groupby(['騎手', '日']).agg(乗=('勝', 'size'), 勝ち=('勝', 'sum')).reset_index().sort_values(['騎手', '日'])
out = []
for j, x in D.groupby('騎手', sort=False):
    s = x.set_index('日')
    out.append(pd.DataFrame({'騎手': j, '日': s.index, '勝14': s['勝ち'].rolling('14D', closed='left').sum().fillna(0).values,
                             '乗30': s['乗'].rolling('30D', closed='left').sum().fillna(0).values, '勝30': s['勝ち'].rolling('30D', closed='left').sum().fillna(0).values}))
H = H.merge(pd.concat(out), on=['騎手', '日'], how='left')
H['好調'] = H['勝14'] >= 2; H['不調'] = (H['乗30'] >= 10) & (H['勝30'] == 0)
# くらべる相手（同じ期間の、単勝オッズの帯×頭数の区分の平均）
H = H[(H['年'] >= 2021)].copy(); H['期'] = np.where(H['年'] <= 2023, 'A', 'B')
OB = [0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0, 1e9]
H['帯'] = pd.cut(H['単勝オッズ'], OB, right=False, labels=False); H['頭c'] = pd.cut(H['n'], [0, 10, 14, 16, 99], labels=False)
for c, b in (('勝', 'bw'), ('3着内', 'b3')): H[b] = H.groupby(['期', '帯', '頭c'])[c].transform('mean')
print('2021〜 の馬', len(H), 'レース', H.groupby(KEY).ngroups, '日', H['年月日'].nunique())
J = lambda *names: H['騎手'].isin(names)
P = lambda *places: H['場'].isin(places)
C = [  # (番号, 文, 条件, 指標, 向き +1 多い／−1 少ない)
    ('K00', '幸英明：1番人気', J('幸英明') & (H['人気'] == 1), '3着内', -1),
    ('K01a', '吉村誠之助：中京', J('吉村誠之助') & P('中京'), '3着内', 1),
    ('K01b', '吉村誠之助：人気薄', J('吉村誠之助') & H['穴'], '3着内', 1),
    ('K02a', '岩田康誠：1番人気', J('岩田康誠') & (H['人気'] == 1), '3着内', -1),
    ('K02b', '岩田康誠：1〜2枠の人気薄', J('岩田康誠') & (H['枠'] <= 2) & H['穴'], '3着内', 1),
    ('K03a', '岩田望来：人気馬', J('岩田望来') & H['人気馬'], '3着内', 1),
    ('K03b', '岩田望来：阪神・京都・中京の人気馬', J('岩田望来') & H['人気馬'] & P('阪神', '京都', '中京'), '3着内', 1),
    ('K04a', '原優介：ダートの人気薄', J('原優介') & H['ダ'] & H['穴'], '3着内', 1),
    ('K04b', '原優介：芝の1番人気', J('原優介') & H['芝'] & (H['人気'] == 1), '3着内', -1),
    ('K05a', '斎藤新：ダートで前走先行', J('斎藤新') & H['ダ'] & H['前先行'], '3着内', 1),
    ('K05b', '斎藤新：東京の芝の人気馬', J('斎藤新') & P('東京') & H['芝'] & H['人気馬'], '3着内', -1),
    ('K06a', '西村淳也：京都の芝', J('西村淳也') & P('京都') & H['芝'], '3着内', 1),
    ('K06b', '西村淳也：東京の芝の人気馬', J('西村淳也') & P('東京') & H['芝'] & H['人気馬'], '3着内', -1),
    ('K07', '上里直汰：減量ありの人気薄', J('上里直汰') & H['減量あり'] & H['穴'], '3着内', 1),
    ('K08a', '石川裕紀人：中山の芝', J('石川裕紀人') & P('中山') & H['芝'], '3着内', 1),
    ('K08b', '石川裕紀人：中山以外の重賞', J('石川裕紀人') & ~P('中山') & H['重賞'], '3着内', -1),
    ('K09', '木幡3兄弟：ダートの人気薄', J('木幡巧也', '木幡初也', '木幡育也') & H['ダ'] & H['穴'], '3着内', 1),
    ('K10', '酒井学：軽斤量で前走逃げ', J('酒井学') & H['軽斤量'] & H['前逃げ'], '3着内', 1),
    ('K11a', '菅原明良：中山', J('菅原明良') & P('中山'), '3着内', -1),
    ('K11b', '菅原明良：東京・京都・新潟', J('菅原明良') & P('東京', '京都', '新潟'), '3着内', 1),
    ('K12', '角田大河・大和：ダートの人気馬', J('角田大河', '角田大和') & H['ダ'] & H['人気馬'], '3着内', 1),
    ('K13', '田山旺佑：人気馬', J('田山旺佑') & H['人気馬'], '3着内', 1),
    ('K14a', '丸田恭介・黛弘人：人気薄', J('丸田恭介', '黛弘人') & H['穴'], '3着内', 1),
    ('K14b', '丸田恭介・黛弘人：1枠の人気薄', J('丸田恭介', '黛弘人') & (H['枠'] == 1) & H['穴'], '3着内', 1),
    ('K15a', '三浦皇成：芝の人気馬', J('三浦皇成') & H['芝'] & H['人気馬'], '勝', -1),
    ('K15b', '三浦皇成：ダートの人気馬', J('三浦皇成') & H['ダ'] & H['人気馬'], '3着内', 1),
    ('K15c', '三浦皇成：東京の芝の1番人気', J('三浦皇成') & P('東京') & H['芝'] & (H['人気'] == 1), '勝', -1),
    ('K16a', 'ルメール：芝の抜けた馬', J('C.ルメール') & H['芝'] & H['抜け'], '勝', 1),
    ('K16b', 'ルメール：ダートの人気馬', J('C.ルメール') & H['ダ'] & H['人気馬'], '勝', -1),
    ('K17', '川田将雅：抜けていない人気馬', J('川田将雅') & H['抜けない人気'], '勝', -1),
    ('K18a', '松山弘平：新馬以外の1番人気', J('松山弘平') & ~H['新馬'] & (H['人気'] == 1), '3着内', -1),
    ('K18b', '松山弘平・北村友一：新馬', J('松山弘平', '北村友一') & H['新馬'], '3着内', 1),
    ('K19', '丹内祐次：1番人気', J('丹内祐次') & (H['人気'] == 1), '勝', -1),
    ('K20', '北村友一：新馬', J('北村友一') & H['新馬'], '勝', 1),
    ('K21', '高杉吏麒：平場の人気薄', J('高杉吏麒') & H['平場'] & H['穴'], '3着内', 1),
    ('K22a', '池添謙一：好調（14日で2勝以上）', J('池添謙一') & H['好調'], '3着内', 1),
    ('K22b', '池添謙一：不調（30日で0勝）', J('池添謙一') & H['不調'], '3着内', -1),
    ('K23a', '荻野極：新潟・中山', J('荻野極') & P('新潟', '中山'), '3着内', 1),
    ('K23b', '荻野極：東京の1枠の人気馬', J('荻野極') & P('東京') & (H['枠'] == 1) & H['人気馬'], '3着内', -1),
    ('K24', '中村将之：障害の1番人気', J('中村将之') & H['障害'] & (H['人気'] == 1), '3着内', -1),
    ('K25', '高田潤・小牧加矢太：障害の人気馬', J('高田潤', '小牧加矢太') & H['障害'] & H['人気馬'], '3着内', 1),
    ('K26a', '坂井瑠星：前走先行', J('坂井瑠星') & H['前先行'], '3着内', 1),
    ('K26b', '坂井瑠星：差し馬へのテン乗り', J('坂井瑠星') & H['差し馬'] & H['テン乗り'], '3着内', -1),
    ('K27', '坂井瑠星：ダートの人気薄', J('坂井瑠星') & H['ダ'] & H['穴'], '3着内', 1),
    ('K28a', '武豊：1200m', J('武豊') & (H['距離'] == 1200) & ~H['障害'], '3着内', 1),
    ('K28b', '武豊：函館の1200m', J('武豊') & P('函館') & (H['距離'] == 1200), '3着内', 1),
    ('K28c', '武豊：芝1800m以上の人気馬', J('武豊') & H['芝'] & (H['距離'] >= 1800) & H['人気馬'], '3着内', 1),
    ('K28d', '武豊：ダートの抜けていない人気馬かテン乗り', J('武豊') & H['ダ'] & (H['抜けない人気'] | H['テン乗り']), '3着内', -1),
    ('K29', '横山典弘：全部', J('横山典弘'), '3着内', 1),
    ('K30', '浜中俊：抜けていない人気馬', J('浜中俊') & H['抜けない人気'], '勝', -1),
    ('K31', '松若風馬：8枠の人気薄', J('松若風馬') & (H['枠'] == 8) & H['穴'], '3着内', 1),
    ('K32', '鮫島克駿：抜けていない人気馬', J('〓島克駿') & H['抜けない人気'], '勝', -1),
    ('K33a', '横山武史：中山で前走先行', J('横山武史') & P('中山') & H['前先行'], '3着内', 1),
    ('K33b', '横山武史：抜けていない人気馬で差し馬', J('横山武史') & H['抜けない人気'] & H['差し馬'], '3着内', -1),
    ('K34a', '横山和生：ダート', J('横山和生') & H['ダ'], '3着内', 1),
    ('K34b', '横山和生：函館', J('横山和生') & P('函館'), '3着内', 1),
    ('K35a', '小林美駒：前走先行の人気馬', J('小林美駒') & H['前先行'] & H['人気馬'], '3着内', 1),
    ('K35b', '小林美駒：1番人気のテン乗り', J('小林美駒') & (H['人気'] == 1) & H['テン乗り'], '3着内', -1),
]


def ratio(Q, y, b):
    du, ix = np.unique(Q['年月日'].to_numpy(), return_inverse=True)
    aa = np.bincount(ix, Q[y].to_numpy(float), len(du)); bb = np.bincount(ix, Q[b].to_numpy(float), len(du))
    W = rng.poisson(1.0, (2000, len(du))).astype(float); r = (W @ aa) / (W @ bb)
    return aa.sum() / bb.sum(), np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)


rows = []
for cid, txt, m, y, sg in C:
    b = 'bw' if y == '勝' else 'b3'; Q = H[m]; QA = Q[Q['期'] == 'A']; QB = Q[Q['期'] == 'B']
    exp_all = Q[b].sum()
    rA = QA[y].sum() / QA[b].sum() if len(QA) and QA[b].sum() > 0 else np.nan; rB = QB[y].sum() / QB[b].sum() if len(QB) and QB[b].sum() > 0 else np.nan
    onlyB = len(QA) < 30
    base = QB if onlyB else Q
    r, lo, hi = ratio(base, y, b) if len(base) else (np.nan, np.nan, np.nan)
    if base[b].sum() < 20: v = '数が少ない'
    else:
        dirs = [rB] if onlyB else [rA, rB]
        ok = all((x - 1) * sg > 0 for x in dirs if x == x)
        strong = (hi < 1) if sg < 0 else (lo > 1)
        v = ('合う' if strong else '向きは合う（弱い）') if ok else '合わない'
        if onlyB: v += '（Bだけ）'
    rows.append((cid, txt, y, '↑' if sg > 0 else '↓', len(QA), rA, len(QB), rB, r, lo, hi, base[y].sum(), base[b].sum(), v))
    print(f"{cid} {txt}【{'1着' if y == '勝' else '3着内'}{'↑' if sg > 0 else '↓'}】A {len(QA)}回 ×{rA:.2f}／B {len(QB)}回 ×{rB:.2f}／{'B' if onlyB else '合わせ'} ×{r:.2f}（{lo:.2f}〜{hi:.2f}）実際 {base[y].sum():.0f}・平均どおり {base[b].sum():.1f} → {v}")
pd.DataFrame(rows, columns=['番号', '決めごと', '指標', '向き', 'A回', 'A倍', 'B回', 'B倍', '倍', '下', '上', '実際', '平均どおり', '判断']).to_csv('/tmp/jk1_result.csv', index=False)
from collections import Counter; print(Counter(r[-1] for r in rows))

# 数だけ（数える前には書いていない）：「合う」「向きは合う」の決めごとの、単勝・複勝の戻り（100円ずつ。単勝は確定オッズ、複勝は払戻の着順の並び）
def fuku(js, f):
    try: d = json.loads(js) if js else {}
    except ValueError: return 0.0
    v = d.get('複勝') or []
    return float(v[int(f) - 1]) if f == f and 1 <= f <= len(v) else 0.0
H['単戻'] = np.where(H['勝'] == 1, H['単勝オッズ'] * 100, 0.0); H['複戻'] = [fuku(js, f) if f == f and f <= 3 else 0.0 for js, f in zip(H['払戻'], H['着'])]
print('\n数だけ：戻り（A／B）')
for cid, txt, m, y, sg in C:
    v = [r for r in rows if r[0] == cid][0][-1]
    if not (v.startswith('合う') or v.startswith('向きは合う')): continue
    s2 = []
    for gq in ('A', 'B'):
        Q = H[m & (H['期'] == gq)]
        if len(Q): s2.append(f"{gq} {len(Q)}回 単勝 {Q['単戻'].sum() / len(Q):.0f}%・複勝 {Q['複戻'].sum() / len(Q):.0f}%")
    print(f"  {cid} {txt}（{v}）：" + '／'.join(s2))
