"""中央：ニューラルネットを足した形（検証計画 JN1）の、あとの直しの値を決める。見込みは jk_cr1.py の new（HGBの3着内・着差・順の木）と jk_nt1.py（3着内用の重みの木・NN・名前の NN）。順番は jpipe.py と同じ：
1着 ∝ 順の木^a × HGBの3着内^b × NN^g → 中央で初めて走る馬の値 → 枠 → 偏り（jk_q1）。3着内 ∝ 3着内用の木（初めて走る馬は HGB）^c × exp(−f×着差) × NN^k → 枠 → 帯。
A（2021〜23）で決めて B（2024〜26）に当てる、と逆向きを、今の本番の値（jra_fix.json。全部の年で決めた物なので、今の方に甘い）と、同じやり方で決め直した今の形の両方とくらべる。write を付けると jra_fix.json の「ニューラルネット」と jra_pair_calib_nn.json・jra_wide_calib_nn.json に書く（「使う」は変えない）。
使い方：cd /tmp/scr && python3 -I -W ignore jra_refit2.py [NN|NA|両] [write]"""
import glob, json, sys, numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
sys.path.insert(0, '/home/claude/boat-oriten/chiho/work'); sys.path.insert(0, '/home/claude/boat-oriten/chiho/jra')
import jk_nt1cmp as J, jk_q1, zen_refit as Z
JR = '/home/claude/boat-oriten/chiho/jra'; num = J.E.num; K0 = J.K0; BB = J.E.BB; KI = {'NN': ['NN'], 'NA': ['NA'], '両': ['NN', 'NA'], '木': [], '走': ['NN', 'NA', 'SQ'], '走地': ['NN', 'NA', 'SQM']}; kata = next((k for k in KI if k in sys.argv), '両'); rd4 = lambda d: {k: round(float(v), 4) for k, v in d.items()}      # 走・走地＝過去の走りを読む NN も足す（検証計画 SQ1 の中央版）


ASA = next((k for k in ('朝a', '朝x') if k in sys.argv), None)      # 朝の条件（馬場は良・天候は晴。検証計画 AM1、jk_am1.py の am1_pred）の見込みを使う。朝a＝良・晴に替える、朝x＝NN 3つは馬場・天候の材料なしで学んだ物


def asa(k):
    D = J.rd('am1_pred_20*.csv.gz'); u = k[1]; D = D.rename(columns={'h_a': 'h_new', 'mg_a': 'mg_new', 'p1_木a': 'p1_new', 'p3_木a': 'p3_new', 'p1_Wa': 'p1_W', 'p3_Wa': 'p3_W', **{f'{p}_{n}{u}': f'{p}_{n}' for p in ('p1', 'p3') for n in ('NN', 'NA', 'SQM')}}); return D


def load():
    if ASA: return prep(asa(ASA))
    D = J.rd('cr1_pred_20*.csv.gz').merge(J.rd('nt1_pred_20*.csv.gz')[K0 + ['馬番', '着', 'p1_W', 'p3_W', 'p1_NN', 'p3_NN', 'p1_NA', 'p3_NA']], on=K0 + ['馬番'], how='inner'); S = '/home/claude/chiho-keiba/jra'; D = D.merge(J.rd('sq1_pred_20*.csv.gz')[K0 + ['馬番', 'p1_SQ', 'p3_SQ', 'p1_SQM', 'p3_SQM']], on=K0 + ['馬番'], how='inner') if kata[:1] == '走' else D
    return prep(D)


def prep(D):
    S = '/home/claude/chiho-keiba/jra'
    q = lambda nm, c: pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, usecols=c) for f in sorted(glob.glob(f'{S}/data/202[1-9]/*_{nm}.csv.gz'))], ignore_index=True).drop_duplicates([c for c in c if c in K0 + ['馬番']])
    W, R = q('horses', K0 + ['馬番', '枠']), q('races', K0 + ['芝ダ', 'コース', '日目']); Q = pd.read_csv(f'{S}/exp/hq1.csv.gz', dtype={k: str for k in K0}).drop(columns=['走数', '新馬'])
    for X in (D, W, R, Q):
        X['R'] = num(X['R']).astype('Int64').astype(str)
        if '馬番' in X: X['馬番'] = num(X['馬番'])
    n = len(D); D = D.merge(W, on=K0 + ['馬番'], how='left').merge(R, on=K0, how='left').merge(Q, on=K0 + ['馬番'], how='left'); assert len(D) == n; w = num(D['枠']); wg = np.where(w <= 2, '内（1〜2枠）', np.where(w <= 6, '中（3〜6枠）', '外（7〜8枠）'))
    kai = np.where(D['コース'].str.contains('外'), '外回り', np.where(D['コース'].str.contains('直線'), '直線', '内回り・ふつう')); D['区分'] = np.where(w.notna() & D['芝ダ'].isin(['芝', 'ダート']), np.where(D['芝ダ'] == 'ダート', 'ダ・' + wg, '芝・' + np.where(num(D['日目']) <= 2, '1〜2日目', '3日目以降') + '・' + kai + '・' + wg), ''); print('頭', n, '枠の区分の無い馬', int((D['区分'] == '').sum()), '齢の無い馬', int(D['齢'].isna().sum()), '着率1の無い割合', round(float(D['着率1'].isna().mean()), 3))
    return J.setup(D)


def run(s, kinds, tree3, m, V=None):
    """V が無ければ m の行で値を決めて、全部の行に当てる。tree3＝3着内の元の木の列"""
    fit = V is None; V = {} if fit else V; g = lambda c: s.D[c].to_numpy(float); h, mg = g('h_new'), g('mg_new'); first = ((s.D['走数'] == 0) & (s.D['新馬'] == 0)).to_numpy(); X1 = J.X1(s, g('p1_new'), h, *[g(f'p1_{k}') for k in kinds]); X3 = J.X3(s, g(tree3), h, mg, *[g(f'p3_{k}') for k in kinds])
    if fit:
        w, c = np.round(J.fit1(s, X1, m), 3), np.round(J.fit3(s, X3, m), 3); V['1着の付け直し'] = {'a': float(w[0]), 'b': float(w[1]), 'NN': {k: float(v) for k, v in zip(kinds, w[2:])}}; V['3着内の付け直し'] = {'c': float(c[0]), 'NN': {k: float(v) for k, v in zip(kinds, c[2:])}}; V['着差のモデル'] = {'f': float(c[1])}
    A, C = V['1着の付け直し'], V['3着内の付け直し']; z = X1 @ np.array([A['a'], A['b']] + [A['NN'][k] for k in kinds]); st = np.r_[0, np.flatnonzero(np.diff(s.G)) + 1]; p = s.n1(np.exp(z - np.maximum.reduceat(z, st)[s.G])); q = s.n3(np.exp(X3 @ np.array([C['c'], V['着差のモデル']['f']] + [C['NN'][k] for k in kinds]))); fk = '中央で初めて走る馬（新馬以外）に掛ける値'
    if fit: wi = (s.y1 > 0) & m; A[fk] = round(float(minimize_scalar(lambda v: -np.log(np.clip(s.n1(p * np.where(first, v, 1.))[wi], 1e-9, 1)).mean(), bounds=(.3, 3), method='bounded').x), 3)
    p = s.n1(p * np.where(first, A[fk], 1.)); cell = s.D['区分']; t = pd.DataFrame({'k': cell[m], 'y1': s.y1[m], 'p': p[m], 'y3': s.y3[m], 'q': q[m]}).groupby('k').sum(); mul = lambda a, b: rd4({k: (x + 50) / (y + 50) for k, x, y in zip(t.index, t[a], t[b]) if k})
    if fit: V['枠の付け直し'] = {'1着': mul('y1', 'p'), '3着内': mul('y3', 'q')}
    p = s.n1(p * cell.map(V['枠の付け直し']['1着']).fillna(1.).to_numpy()); q = s.n3(q * cell.map(V['枠の付け直し']['3着内']).fillna(1.).to_numpy()); b = np.clip(np.searchsorted(BB, q, side='right') - 1, 0, 9)
    if fit: V['3着内の帯の直し'] = {'使う': True, '帯': [float(x) for x in BB], '値': [round(float(x), 4) for x in (np.bincount(b[m], s.y3[m], 10) + 50) / (np.bincount(b[m], q[m], 10) + 50)]}
    q = s.n3(q * np.asarray(V['3着内の帯の直し']['値'])[b]); X = s.D[['勝'] + jk_q1.NEEDS].copy(); X['p1'] = p; X['g'] = s.G
    if fit: V['偏りの直し'] = {'値': jk_q1.fit1(X[m].reset_index(drop=True), 'jra', 'g')}
    return jk_q1.apply(pd.Series(p), X, V['偏りの直し']['値'], pd.Series(s.G)).to_numpy(), q, V


def whole(s, *a):
    p = np.empty(len(s.D)); q = np.empty(len(s.D))
    for t, u in (('A', 'B'), ('B', 'A')): x, y, _ = run(s, *a, s.per == t); k = s.per == u; p[k] = x[k]; q[k] = y[k]
    return p, q


if __name__ == '__main__':
    s = load(); al = np.ones(len(s.D), bool); F = json.load(open(f'{JR}/jra_fix.json', encoding='utf-8')); F['1着の付け直し'] = {**F['1着の付け直し'], 'NN': {}}; F['3着内の付け直し'] = {**F['3着内の付け直し'], 'NN': {}}; now = run(s, [], 'p3_new', al, F)[:2]; nc = whole(s, [], 'p3_new'); new = whole(s, KI[kata], 'p3_W')
    s.cmp(f'中央：{kata} を足した形（期間の外で決めた値） と 今の形（同じやり方で決め直し）', new, nc); s.cmp(f'中央：{kata} を足した形（期間の外で決めた値） と 今の本番の値（全部の年で決めた物）', new, now); [s.cmp(f'中央：{kata} を足した形 と 両（JN1 の形。どちらも期間の外で決めた値）', new, whole(s, KI['両'], 'p3_W')) for _ in [0] if kata[:1] == '走']; p, q, V = run(s, KI[kata], 'p3_W', al); x, y, _ = run(s, KI[kata], 'p3_W', al, V); print('当て直して同じか', float(np.abs(x - p).max()), float(np.abs(y - q).max())); print('決めた値', {k: V[k] for k in ('1着の付け直し', '3着内の付け直し', '着差のモデル')}, V['3着内の帯の直し']['値'])
    fa = s.per == 'A'; lam = json.load(open(f'{JR}/jra_wide_calib.json', encoding='utf-8')); ren, pair, wide, _, PR, WD, _ = Z.calibs(s, *new, fa, lam['λ2'], lam['λ3']); k = PR[:, 0] == 0; print('==== 馬連・ワイドの直し（2021〜23年で作って2024〜26年を見る）'); Z.band(np.interp(PR[k, 1], pair['見込み'], pair['直した見込み']), PR[k, 2], [.02, .05, .1, .15, .2, .3, .4], '馬連の組'); k = WD[:, 0] == 0; Z.band(np.interp(WD[k, 1], wide['見込み'], wide['直した見込み']), WD[k, 2], [.05, .1, .2, .3, .4, .5], 'ワイドの組')
    _, pair, wide, _, _, _, _ = Z.calibs(s, p, q, al, lam['λ2'], lam['λ3'])
    if 'write' in sys.argv:
        W = json.load(open(f'{JR}/../an/nar_fix.json', encoding='utf-8'))['重み（3着内）']; F = json.load(open(f'{JR}/jra_fix.json', encoding='utf-8')); o = F.get('ニューラルネット') or {}
        F['ニューラルネット'] = {'使う': o.get('使う', False), '種類': KI[kata], '回数': F['NNの回数'], '重み': W['値'], '止め方も': W['止め方も'], '表': '_nn', **({'走り': F['走りを読むNN']} if kata[:1] == '走' else {}), '値': V, '作り方': '検証計画 JN1。毎朝、木と同じ行（前の年まで）でニューラルネット（NN＝名前を覚えない、NA＝騎手・調教師・父・母父・馬主・生産者の名前も覚える）と、3着内用の着の重みの木を学び、1着と3着内に掛ける（jnn.py）。値は2021〜2026年の全部で決めた（jra_refit2.py）'}
        json.dump(F, open(f'{JR}/jra_fix.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        for n, x in (('pair', pair), ('wide', wide)): x['作り方'] = '検証計画 JN1。ニューラルネットを足した形の見込みで作り直した表（2021〜2026年、jra_refit2.py）'; json.dump(x, open(f'{JR}/jra_{n}_calib_nn.json', 'w', encoding='utf-8'), ensure_ascii=False)
        print('書いた')
