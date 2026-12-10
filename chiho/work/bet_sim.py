# 賭け方（お金の張り方）で 95% を 100% 超えにできるかの試し（数だけ）。KA1 の「AIの1番手・かなり来やすい型・1番人気」の複勝を、日付とレースの順に並べて当てる
import numpy as np, pandas as pd
exec(open('ka1.py', encoding='utf-8').read().split("def dci")[0])
Q = A1[(A1['型'] == 'かなり来やすい') & (A1['人気'] == 1)].sort_values(['競走年月日', '競馬場', 'レース番号'])
pay = Q['複払'].to_numpy() / 100.0      # 100円あたりの払戻（倍）。外れは0
hitpay = pay[pay > 0]; avg = hitpay.mean()
print(f'{len(pay):,}回・当たり {(pay > 0).mean()*100:.1f}%・当たった時の平均 {avg:.2f}倍・2回続けて外れる率 {((pay[:-1] == 0) & (pay[1:] == 0)).mean()*100:.1f}%・いちばん長い外れの続き {max(len(s) for s in "".join("x" if p == 0 else "o" for p in pay).split("o"))}回')
def run(stake_rule):
    st, ret, maxst, loss, low, bank = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for p in pay:
        s = stake_rule(loss); st += s; r = s * p; ret += r; maxst = max(maxst, s); bank += r - s; low = min(low, bank)
        loss = 0.0 if p > 0 and r - s + (-loss) >= 0 else loss + s - r
    return st, ret, maxst, low
for lab, rule in (('毎回100円（平ら）', lambda L: 100.0),
                  ('負けたら倍（上限なし）', None),
                  ('負けを取り返す額を張る（目標10円）', lambda L: 100.0 if L <= 0 else (L + 10) / (avg - 1))):
    if rule is None:
        st, ret, maxst, bank, low, s = 0.0, 0.0, 0.0, 0.0, 0.0, 100.0
        for p in pay:
            st += s; r = s * p; ret += r; maxst = max(maxst, s); bank += r - s; low = min(low, bank); s = 100.0 if p > 0 else s * 2
    else:
        st, ret, maxst, low = run(rule)
    print(f' {lab}：賭けた額 {st:,.0f}円・戻り {ret/st*100:.1f}%・損得 {ret-st:+,.0f}円・1回の最大の賭け {maxst:,.0f}円・途中のいちばん深い負け {low:,.0f}円')
