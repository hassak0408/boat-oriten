"""地方の「市場より来やすい型・来にくい型」の理由（2026-12-02 のはっさくさんの「来にくい来やすいの理由つけてくれると分かりやすいかな」から）。
f（市場のずれ。jz1 の木のモデル）の、材料ごとの寄与（LightGBM の pred_contrib）を、分かりやすいまとまりごとに足して、
型の向き（来やすい型なら＋、来にくい型なら−）にいちばん効いた2つのまとまりの名前を「、」でつないで返す。
「理由」は、AI が人気とずれていると見た主な所。良い・悪いの言い切りではない（人気がその材料を重く見すぎ・軽く見すぎ、という見方）。"""
import numpy as np

GROUPS = [
    ('近走の着順と着差', lambda c: c in ('着x1', '着率1', '差1', '前人気着差', '最良着2_5', '着x2', '差2', '着x3', '差3', '過去3差', '過去3着率', '最小差5', '過去3差順率')),
    ('前走の人気', lambda c: c in ('前人気', '前人気率')),
    ('タイム指数', lambda c: c.startswith('指数') or c in ('最高T差', '最高T順率')),
    ('脚質', lambda c: c in ('上り順率1', '初角率1', '過去3角', '過去3上り', '先頭率5', '先行率5', '終角率1', '上げ1', '上げ3', '他の逃げ型', '先頭率5順', '過去3角順', '他の最大先頭率')),
    ('騎手', lambda c: c.startswith('騎') or c.startswith('E騎') or c in ('乗替', '減量')),
    ('厩舎', lambda c: c.startswith('調') or c == 'E調'),
    ('強さの点数', lambda c: c.startswith('E馬') or c.startswith('E芝ダ')),
    ('前走の相手のレベル', lambda c: c.startswith('後')),
    ('通算の成績', lambda c: c in ('全走', '全勝率', '全3率', '全連対率', '当場走', '当場勝率', '当場3率', '当距走', '当距勝率', '当距3率', '組走', '組勝率', '組3率', '全勝率順率', '全3率順率', '走数')),
    ('クラス', lambda c: c in ('クラス', '前クラス', 'クラス差', '格', '前格', '賞金', '賞金比', '新馬', '交流')),
    ('レース間隔', lambda c: c == '間隔'),
    ('距離', lambda c: c in ('距離差', '距離')),
    ('転入や前の場', lambda c: c in ('場変更', '初データ', '初出走', '外の走数', '外を挟む', '前場c', '前走外', '外走5', 'ダ走', '芝走', '芝率', 'ダ3率')),
    ('血統', lambda c: c.startswith('父') or c.startswith('母父')),
    ('馬主と牧場', lambda c: c.startswith('主') or c.startswith('牧')),
    ('年齢と性別', lambda c: c in ('齢', '性c')),
    ('枠', lambda c: c in ('枠番', '馬番', '馬番率')),
    ('斤量', lambda c: c in ('負担重量', '斤量差')),
]
NOT_SHOWN = ('場c', '月', '時', '馬場c', '天候c', 'n')      # その日のレースの条件（馬の理由ではない）


def group_of(c):
    if c in NOT_SHOWN: return None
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
