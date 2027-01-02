"""地方の全部の場（帯広を除く14場）で学ぶ（検証計画 LD2・NN1・LD3b・NN2）。週1回、chiho-zen.yml が「部分」ごとに並べて動かす。2017年から、いちばん新しい結果までの全部のレースで学び、学んだ物を OUT/部分 に置く（読むのは zen.py）。
部分（PARTS）：ki＝木（1〜3着の順・3着内・着差）、ki_old＝順の木（昔の分 2006〜2016年も重み半分で学ぶ。外の場用）、nn＝ニューラルネット（外の場用）、nn_old＝ニューラルネット（昔の分も重み半分。5場用）、
  na・na_old＝名前も覚えるニューラルネット（検証計画 NN3。入れると決めた時だけ）、sq・sq_old＝過去の走りを1つずつ読むニューラルネット（検証計画 SQ1。同じく）
使い方：python chiho/an/zen_train.py STORE OUT 部分 [学ぶ最後の日YYYYMMDD（確かめで過去の形を作る時だけ）]"""
import gc, os, sys, json, resource, subprocess, tempfile, time, datetime as dt
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen, zen_feat as ZF, zen_model as ZM, jsoft
PARTS = {'ki': ('木', 0), 'ki_old': ('木', 1), 'nn': ('NN', 0), 'nn_old': ('NN', 1), 'na': ('名前', 0), 'na_old': ('名前', 1), 'sq': ('走り', 0), 'sq_old': ('走り', 1)}
store, out, part = sys.argv[1:4]; end = sys.argv[4] if len(sys.argv) > 4 else ''; kind, old = PARTS[part]; out = f'{out}/{part}'; t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒 {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f}GB]', *a, flush=True); od = None      # GB＝ここまでに使ったメモリのいちばん大きい所
if kind != '木': import jax      # noqa: F401  無ければ、材料を作る前に止める
if old:      # 昔の分（枝 old。非公開の置き場）
    od = os.environ.get('CHIHO_OLD') or '/tmp/old'
    if not os.path.exists(f'{od}/race'): zen.fetch(store, od, 'old')
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log, old=od)
if old:
    oy = sorted(H.loc[H['昔'] == 1, '年'].unique().tolist()); log('昔の分の年', oy, '頭', int((H['昔'] == 1).sum()))
    if oy[0] > 2006 or len(oy) < 11: raise SystemExit('昔のデータがそろっていない（2006〜2016年が要る）')
if end: H = H[H['年月日'] <= end].reset_index(drop=True)
if json.load(open(f'{HERE}/nar_fix.json', encoding='utf-8')).get('中央の成績'):      # 中央での成績の材料（検証計画 CJ1）。順を学ぶモデルとニューラルネットの材料に足す
    import cj_feat as CJ
    CJ.add(H, f'{store}/jra/data', [f'{store}/data_all'], log=log); F['順'] = F['順'] + CJ.NAMES
now = H['昔'] == 0; last = H.loc[now, '年月日'].max(); NF = json.load(open(f'{HERE}/nar_fix.json', encoding='utf-8')); use = lambda k: [c for c in F[k] if H[c].nunique(dropna=True) >= 2]; FS, FT = use('順'), use('3着内'); os.makedirs(out, exist_ok=True)
log(part, '学ぶ頭', len(H), '今の分', int(now.sum()), '最後の日', last, '場ごと', H.loc[now, '場'].str.strip().value_counts().to_dict()); rw = np.where(now, 1., .5) if old else None
if kind == '木':
    zen.save(jsoft.fit(H, FS, ZF.CAT, wt=tuple(NF['重み']), params=NF['木'], log=log, rw=rw), out, 'soft')
    w3 = NF.get('重み（3着内）') if NF.get('3着内用の木も学ぶ') else None      # 3着内の元だけ、3着内に合う着の重みで別に学ぶ（検証計画 T3。地方では 1/2 の答え合わせで通らなかったので学ばない。値は中央が使う）
    if w3: log('3着内用の重み', w3['値']); zen.save(jsoft.fit(H, FS, ZF.CAT, wt=tuple(w3['値']), own=bool(w3.get('止め方も')), params=NF['木'], log=log, rw=rw), out, 'soft3')
    for k, nm in (('3着内', 'top3'), ('着差', 'margin')) if not old else (): zen.save(ZM.fit(H, FT, ZF.CAT, k, log=log), out, nm)
elif kind == 'NN':
    import zen_nn as NN
    NN.save(NN.fit(H, FS, seeds=(0, 1, 2), log=log, rw=rw, **NN.BEST), f'{out}/nn.npz')
elif kind == '走り':      # 走りの並びは、昔の分（枝 old）も中央の平地も入れて1本にする（学ぶ行が今の分だけの時も、前の走りとして読む）
    import zen_nn3 as N3, zen_nn4 as N4, seq_runs as SR
    if not od: od = os.environ.get('CHIHO_OLD') or '/tmp/old'; os.path.exists(f'{od}/race') or zen.fetch(store, od, 'old')
    T, sq = SR.build([SR.nar([od, f'{store}/data_all'], last=end or '99999999', log=log), SR.jra(f'{store}/jra/data', f'{store}/jra/ses', log=log)], K=N4.BEST['K'], log=log); H['行'] = SR.rows(T, H['競馬場'], H['競走年月日'], H['レース番号'], H['馬番']); del T
    if N4.BEST['ents']: log('名前の付かない行', N3.add_names(H, [od, f'{store}/data_all']))
    nc = [c for e in N4.BEST['ents'] for c in H.columns if c.startswith('名_')]; H = H[[c for c in H.columns if c in set(FS + nc + ['年月日', '場', 'R', '馬番', '着', '勝', '行'] + ZF.KEY)]].copy(); gc.collect(); log('学び始める。材料の表', f'{H.memory_usage(deep=False).sum() / 1e9:.1f}GB')
    N4.save(N4.fit(H, FS, sq, seeds=(0, 1, 2), log=log, rw=rw, **N4.BEST), f'{out}/nn.npz')
else:
    import zen_nn3 as N3
    log('名前の付かない行', N3.add_names(H, ([od] if old else []) + [f'{store}/data_all'])); N3.save(N3.fit(H, FS, seeds=(0, 1, 2), log=log, rw=rw, **N3.BEST), f'{out}/nn.npz')
json.dump({'部分': part, '順': FS, '3着内': FT, '番号': codes, '番号の元': CATS, '乱数': 3, '学んだ最後の日': last, '頭': int(now.sum()), '昔の頭': int((~now).sum()), '作った時刻': dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime('%Y-%m-%d %H:%M')}, open(f'{out}/meta.json', 'w', encoding='utf-8'), ensure_ascii=False)
log('できた', part, {f: f'{os.path.getsize(f"{out}/{f}") / 1e6:.1f}MB' for f in sorted(os.listdir(out))})
