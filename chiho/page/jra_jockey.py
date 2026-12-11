"""中央のページの騎手の欄（検証計画 JK1・JK2・JK3。2026-12-11 のはっさくさん「それは欲しいね。後は騎手の上手さも良いのか悪いのかも出してほしい」から）。
出馬表（STORE/jra/card/日付.csv.gz）から各馬の騎手を足し、はっさくさんの騎手選びの決めごとのうち、2021〜26年に同じ単勝オッズの馬とくらべて
A・B の両方で合った8つ（JK1 の「合う」）を印にする。人気の条件は朝には分からないので、印の文に書いて窓口で確かめてもらう。
騎手の全体の腕（オッズとくらべて）の印は、次の年に続かなかったので出さない（JK2・JK3）。
使い方：rank_page.py から add(o, 一覧.json のパス)。出馬表が見つからなければ何もしない（ページはそのまま出る）。"""
import os
import pandas as pd

# (騎手, 場面の条件（レースと馬から）, 印の文, 向き) …… 文の倍は JK1 の A＋B（2021〜26年）の数
RULES = [
    ('幸英明', lambda r: True, '幸：1番人気なら3着内が少なめ（同じオッズの馬の約0.92倍）', 'down'),
    ('岩田望来', lambda r: True, '岩田望来：1〜3番人気なら3着内が多め（約1.06倍）', 'up'),
    ('西村淳也', lambda r: r['場'] == '京都' and r['芝ダ'] == '芝', '西村淳也：京都の芝は3着内が多め（約1.17倍）', 'up'),
    ('三浦皇成', lambda r: r['芝ダ'] == '芝', '三浦：芝の1〜3番人気は1着が少なめ（約0.72倍。2〜3着候補）', 'down'),
    ('三浦皇成', lambda r: r['芝ダ'] == 'ダート', '三浦：ダートの1〜3番人気は3着内が多め（約1.10倍）', 'up'),
    ('松山弘平', lambda r: not r['新馬'], '松山：1番人気なら3着内が少なめ（約0.95倍）', 'down'),
    ('北村友一', lambda r: r['新馬'], '北村友一：新馬は1着が多め（約1.5倍）', 'up'),
]


def _store_of(path):
    d = os.path.dirname(os.path.abspath(path))
    for _ in range(6):
        if os.path.isdir(os.path.join(d, 'jra', 'card')): return d
        d = os.path.dirname(d)
    return None


def add(o, src):
    st = _store_of(src)
    cp = os.path.join(st, 'jra', 'card', f"{o['日付']}.csv.gz") if st else None
    if not cp or not os.path.exists(cp): return 0
    c = pd.read_csv(cp, dtype=str, keep_default_na=False)
    c['_R'] = pd.to_numeric(c['R'], errors='coerce'); c['_b'] = pd.to_numeric(c['馬番'], errors='coerce')
    jk = {(a, int(b), int(n)): j.strip() for a, b, n, j in zip(c['場'], c['_R'], c['_b'], c['騎手']) if b == b and n == n}
    newr = {(a, int(b)) for a, b, x in zip(c['場'], c['_R'], c['条件']) if b == b and x == '新馬'}
    cnt = 0
    for r in o['レース']:
        rr = {'場': r['場'], '芝ダ': r['芝ダ'], '新馬': (r['場'], int(r['R'])) in newr or '新馬' in (r.get('レース名') or '')}
        for h in r['馬']:
            j = jk.get((r['場'], int(r['R']), int(h['馬番'])), '')
            if not j: continue
            h['騎手'] = j.replace('〓島克駿', '鮫島克駿')
            m = [{'文': t, '向き': d} for name, cond, t, d in RULES if j == name and cond(rr)]
            if m: h['騎手印'] = m; cnt += 1
    return cnt
