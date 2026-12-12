"""地方：BW2（前走の馬体重を AI の材料に足す。今の本番の材料＝RT1 入り n と、前体重・斤量比・前体重差を足した w を、朝の形で作る）。元の説明：RT1（検証計画「ローテーション（叩き何戦目）と馬場の得手不得手を AI の材料に足すと、当たるようになるか」）。
BJ1 と同じ N6 の順を学ぶモデル（jsoft、今の材料・今の木）で、Y年を Y−1年までで学び、今の材料だけ（元 b）と、足した物（新 n）を作る。
見込みは (i) 本当の馬場・天候（act）、(ii) 馬場を良・天候を晴にした物（def。朝のページの形）。
足す材料（5場の記録＝H の中の、その馬のその日より前の走りだけ）：
  間隔2（前走とその前の走りの間隔）、叩き戦目（60日以上あいた後の何戦目か。1＝休み明け初戦・初出走、5以上は5）、
  重走・良走（重・不良／良・稍重の走数）、重着率・良着率（そこでの着順÷頭数の平均）、道悪差（重着率−良着率）、
  同馬場走・同馬場着率（今日と同じ側の馬場での走数と着順率。def では良の側）。
出力：STORE/data/exp/nk_bw2_pred_年.csv.gz（朝の形 def だけ）
使い方：python chiho/an/nk_rt1.py STORE 日付YYYYMMDD 年…（日付は出馬表のある日。材料づくりに使うだけ）"""
import os, sys, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import jsoft, jk_elo
store, day = sys.argv[1], sys.argv[2]
YEARS = [int(v) for v in sys.argv[3:]] or list(range(2021, 2027))
os.environ['CHIHO_EV'] = '1'
src = open(f'{HERE}/pipe.py', encoding='utf-8').read()
head = src[:src.index("Y = int(today[:4])")]
g = {'__name__': 'pipe_head', '__file__': f'{HERE}/pipe.py'}
sys.argv = ['pipe.py', store, day]
exec(compile(head, f'{HERE}/pipe.py', 'exec'), g)
H, KEY, log, NFIX, FEATS, NEW, EXTRA3, USE3, BW = (g[k] for k in ('H', 'KEY', 'log', 'NFIX', 'FEATS', 'NEW', 'EXTRA3', 'USE3', 'BW'))
if not g['SOFT']: raise SystemExit('LightGBM が無い')
FE3 = [c for c in FEATS + NEW + (EXTRA3 if USE3 else []) if c not in BW] + list(g['JF']) + ([c for c in g['SF'] if c in H] if NFIX.get('展開の材料') else [])
FE3 = list(dict.fromkeys(c for c in FE3 if c in H))
CAT = ['場c', '馬場c', '天候c', '性c']
W3 = NFIX['木']
H, EF = jk_elo.add_elo_rel(H, KEY, ['E馬', 'E騎'])
H = H.reset_index(drop=True)
VF = ['後数1', '後着率1', '後3率1', '後指数差1', '後数3', '後着率3', '後3率3', '後指数差3']
c_ryo = H.loc[H['馬場'] == '良', '馬場c'].dropna().iloc[0]; c_hare = H.loc[H['天候'] == '晴', '天候c'].dropna().iloc[0]
log('良の番号', c_ryo, '晴の番号', c_hare)

# 足す材料（その馬の、その日より前の走りだけ）
D = H[['馬', '日', 'レース番号', '馬場', '着率', '間隔', '予測']].copy()
D['_r'] = pd.to_numeric(D['レース番号'], errors='coerce')
D = D.sort_values(['馬', '日', '_r'], kind='mergesort')
gm = D.groupby('馬', sort=False)
D['間隔2'] = gm['間隔'].shift(1)
lay = (D['間隔'].isna() | (D['間隔'] >= 60)).astype(int)
blk = lay.groupby(D['馬']).cumsum()
D['叩き戦目'] = (D.groupby([D['馬'], blk]).cumcount() + 1).clip(upper=5).astype(float)
done = (~D['予測'].astype(bool)) & D['着率'].notna()
wet = D['馬場'].isin(['重', '不良']); dry = D['馬場'].isin(['良', '稍重'])
r = D['着率'].where(done, 0.0).astype(float)
for nm, m in (('重', wet & done), ('良', dry & done)):
    cnt = m.astype(float); s = r * cnt
    c_ex = cnt.groupby(D['馬']).cumsum() - cnt; s_ex = s.groupby(D['馬']).cumsum() - s
    D[nm + '走'] = c_ex; D[nm + '着率'] = (s_ex / c_ex).where(c_ex > 0)
D['道悪差'] = D['重着率'] - D['良着率']
NEWF = ['間隔2', '叩き戦目', '重走', '良走', '重着率', '良着率', '道悪差', '同馬場走', '同馬場着率']
for c in ['間隔2', '叩き戦目', '重走', '良走', '重着率', '良着率', '道悪差']:
    H[c] = D[c].reindex(H.index)


def same_side(X, wet_today):
    X['同馬場走'] = np.where(wet_today, X['重走'], X['良走']); X['同馬場着率'] = np.where(wet_today, X['重着率'], X['良着率'])
    return X


H = same_side(H, H['馬場'].isin(['重', '不良']).values)
# BW2：前走の馬体重（その馬の1つ前の5場のレース。今回の馬体重は使わない）、斤量比、前体重差
D2 = H[['馬', '日', 'レース番号', '馬体重', '負担重量']].copy(); D2['_r'] = pd.to_numeric(D2['レース番号'], errors='coerce')
D2 = D2.sort_values(['馬', '日', '_r'], kind='mergesort'); D2['前体重'] = pd.to_numeric(D2['馬体重'], errors='coerce').groupby(D2['馬']).shift(1)
H['前体重'] = D2['前体重'].reindex(H.index); H['斤量比'] = pd.to_numeric(H['負担重量'], errors='coerce') / H['前体重']
H['前体重差'] = H['前体重'] - H.groupby(KEY)['前体重'].transform('mean')
BWF = ['前体重', '斤量比', '前体重差']
log('BW2 の材料', {c: round(float(H[c].notna().mean()), 3) for c in BWF})
log('足した材料', {c: round(float(H[c].notna().mean()), 3) for c in NEWF}, '叩き戦目の割合', H['叩き戦目'].value_counts(normalize=True).round(3).sort_index().to_dict())
H = H[~H['予測'] & (H['年'] >= 2017)].copy()
H['年月日'] = H['競走年月日']; H['場'] = H['競馬場']; H['R'] = H['レース番号']
H['着'] = pd.to_numeric(H['着'], errors='coerce')
for y in YEARS:
    tr = H[H['年'] < y]; te = H[H['年'] == y]
    if not len(te): continue
    o = te[KEY + ['馬番', '年', 'n', '勝', '3着内', '人気', '五場走数', '馬場', '天候', '間隔', '間隔2', '叩き戦目', '重走', '道悪差']].copy()
    Fb = [c for c in FE3 if tr[c].nunique(dropna=True) >= 2] + EF + VF
    Fn = Fb + [c for c in NEWF if tr[c].nunique(dropna=True) >= 2]
    td = same_side(te.copy(), np.zeros(len(te), bool)); td['馬場c'] = c_ryo; td['天候c'] = c_hare
    w = te['勝'].values == 1
    Fw = Fn + [c for c in BWF if tr[c].nunique(dropna=True) >= 2]
    for tag, F in (('n', Fn), ('w', Fw)):
        m = jsoft.fit(tr, F, CAT, wt=tuple(NFIX['重み']), params=W3)
        o[f'pl_1_{tag}_def'], o[f'pl_3_{tag}_def'] = jsoft.predict(m, td, F)
        log(y, '年', tag, 'def', '1着の当て分け', round(float(-np.log(np.clip(o[f'pl_1_{tag}_def'].values[w], 1e-9, 1)).mean()), 4))
    os.makedirs(f'{store}/data/exp', exist_ok=True)
    o.to_csv(f'{store}/data/exp/nk_bw2_pred_{y}.csv.gz', index=False)
log('できた')
