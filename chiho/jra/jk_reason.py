"""中央の「市場より来やすい型・来にくい型」の理由（2026-12-02 のはっさくさんの「来にくい来やすいの理由つけてくれると分かりやすいかな」から。地方は chiho/an/nk_reason.py）。
f（市場のずれ。jz1 の木のモデル）の、材料ごとの寄与（LightGBM の pred_contrib）を、分かりやすいまとまりごとに足して、
型の向き（来やすい型なら＋、来にくい型なら−）にいちばん効いた2つのまとまりの名前を「、」でつないで返す。
「理由」は、AI が人気とずれていると見た主な所。良い・悪いの言い切りではない（人気がその材料を重く見すぎ・軽く見すぎ、という見方）。
材料の名前は jfeat.FEATS・EXTRA・PACE・TROUBLE・LAPF・UPF・PEDF と、jk_rel（○○_平均差・○○_他差）、jk_elo（E○○・後○○）。"""
import numpy as np

RECENT = ('着x1', '着率1', '差1', '着x2', '差2', '着x3', '差3', '着x4', '着x5', '過去3差', '過去3着率', '最小差5', '最良着2_5', '過去3差順率', '同着率3', '前人気着差')
RECORD = ('全走', '全勝率', '全3率', '芝ダ走', '芝ダ3率', '当場走', '当場3率', '当距走', '当距3率', '獲得計', '獲得計順率', '全3率順率', '走数')
STYLE = ('先頭率5', '先行率5', '終角率1', '上げ1', '上げ3', '他の逃げ型', '先頭率5順', '過去3角順', '過去3角', '初角率1')
GROUPS = [
    ('近走の着順と着差', lambda c: c in RECENT),
    ('タイム指数', lambda c: c.startswith('指数') or c.startswith('同指数')),
    ('上がりの脚', lambda c: c == '前上り差' or '推上' in c),
    ('前走のペース', lambda c: c == '前ペース比' or c in ('前前後半差', '過去3前後半差', '前中盤', '過去3中盤', '前失速', '過去3失速')),
    ('脚質', lambda c: c in STYLE),
    ('前走の不利', lambda c: '不利' in c),
    ('騎手', lambda c: c.startswith('騎') or c.startswith('E騎') or c in ('乗替', '減量')),
    ('厩舎', lambda c: c.startswith('調') or c == 'E調'),
    ('強さの点数', lambda c: c.startswith('E馬') or c.startswith('E芝ダ')),
    ('前走の相手のレベル', lambda c: c.startswith('後')),
    ('通算の成績', lambda c: c in RECORD),
    ('クラス', lambda c: c in ('クラス', '前クラス', 'クラス差', '前格', '賞金', '賞金比', '新馬')),
    ('レース間隔', lambda c: c in ('間隔', '叩き戦目')),
    ('距離', lambda c: c in ('距離差', '距離')),
    ('芝ダや場の替わり', lambda c: c in ('場変更', '芝ダ変更')),
    ('血統', lambda c: c.startswith('父') or c.startswith('母')),
    ('馬主と牧場', lambda c: c.startswith('主') or c.startswith('牧')),
    ('年齢と性別', lambda c: c in ('齢', '性c')),
    ('枠', lambda c: c in ('枠', '馬番', '馬番率')),
    ('斤量', lambda c: c in ('斤量', '斤量差', '斤量差レース')),
    ('前走の馬体重', lambda c: c == '前馬体重'),      # 朝の一覧は今日の馬体重を使わない（前走の分だけ）
    ('前走のブリンカー', lambda c: c == '前ブリンカー'),
]
NOT_SHOWN = ('場c', '芝ダc', '馬場c', '天候c', '月', '時', 'n', '牝限', 'ハンデ', '年齢c')      # その日のレースの条件（馬の理由ではない）


def group_of(c):
    if c in NOT_SHOWN: return None
    for sfx in ('_平均差', '_他差'):      # jk_rel の「レースの中での差」は、もとの材料のまとまりへ
        if c.endswith(sfx) and c not in RECENT: c = c[:-len(sfx)]; break
    for name, f in GROUPS:
        if f(c): return name
    return 'そのほか'


def reasons(C, FE, types, top=2, min_part=0.03):
    """C：jz1.contrib の結果（行×(材料＋1)）。types：型の文字列。型の向きに効いた上位 top のまとまりを「、」でつなぐ"""
    names = [group_of(c) for c in FE]; labels = sorted(set(n for n in names if n))
    M = np.zeros((len(FE), len(labels)))
    for j, n in enumerate(names):
        if n: M[j, labels.index(n)] = 1.0
    G = np.asarray(C)[:, :len(FE)] @ M      # 行×まとまり
    out = []
    for i, t in enumerate(types):
        t = t if isinstance(t, str) else ''
        if not t: out.append(''); continue
        d = 1.0 if '来やすい' in t else -1.0
        v = d * G[i]; order = np.argsort(-v)
        out.append('、'.join(labels[k] for k in order[:top] if v[k] >= min_part))
    return out
