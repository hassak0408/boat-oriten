# SP1 の続き：20倍以上の馬だけで、実/市場を期ごとに（決めごとの(2)の帯ごと）
exec(open('sp1.py', encoding='utf-8').read().split("print('次走の数'")[0])
for gname, m in (('前走で逃げた', N['逃げ'] == True), ('前走で上がり最速', N['上り最速'] == True), ('全部の馬', N['逃げ'].notna())):
    for band, bm in (('20倍以上', N['odds'] >= 20), ('20倍未満', N['odds'] < 20)):
        out = []
        for pr in ('2016〜20', 'A 2021〜23', 'B 2024〜26'):
            sub = N[m & bm & (N['期'] == pr)]
            am = boot(sub, lambda W, ix, k: (W @ np.bincount(ix, sub['win'], k)) / (W @ np.bincount(ix, sub['mkt'], k)))
            out.append(f"{pr} {len(sub)}走 {sub['win'].sum() / sub['mkt'].sum():.2f}（{am[0]:.2f}〜{am[1]:.2f}）回収 {sub['pay'].sum() / len(sub):.1f}%")
        print(f'{gname}・{band}：' + '／'.join(out))
