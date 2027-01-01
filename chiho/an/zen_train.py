"""地方の全部の場（帯広を除く14場）で学ぶ（検証計画 LD2。週1回の夜、chiho-zen.yml）。2017年から、いちばん新しい結果までの全部のレースで学び、学んだ物を OUT に置く（読むのは zen.py）。
使い方：python chiho/an/zen_train.py STORE OUT [学ぶ最後の日YYYYMMDD（確かめで過去の形を作る時だけ）]"""
import os, sys, json, tempfile, time, datetime as dt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen, zen_feat as ZF, zen_model as ZM, jsoft
store, out = sys.argv[1], sys.argv[2]; end = sys.argv[3] if len(sys.argv) > 3 else ''; t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True)
H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log)
if end: H = H[H['年月日'] <= end].reset_index(drop=True)
NF = json.load(open(f'{HERE}/nar_fix.json', encoding='utf-8')); use = lambda k: [c for c in F[k] if H[c].nunique(dropna=True) >= 2]; os.makedirs(out, exist_ok=True)
log('学ぶ頭', len(H), '最後の日', H['年月日'].max(), '場ごと', H['場'].str.strip().value_counts().to_dict())
FS, FT = use('順'), use('3着内'); ms = jsoft.fit(H, FS, ZF.CAT, wt=tuple(NF['重み']), params=NF['木'], log=log); zen.save(ms, out, 'soft')
for k, nm in (('3着内', 'top3'), ('着差', 'margin')): zen.save(ZM.fit(H, FT, ZF.CAT, k, log=log), out, nm)
try:      # ニューラルネット（検証計画 NN1）。jax が無い・学べない時は、木のモデルだけで置く（朝は木だけの値で作る）
    import zen_nn as NN
    import jax      # noqa: F401
    NN.save(NN.fit(H, FS, seeds=(0, 1, 2), log=log, **NN.BEST), f'{out}/nn.npz')
except Exception as e: log('NN は学べなかった（木だけで置く）', repr(e)[:300])
json.dump({'順': FS, '3着内': FT, '番号': codes, '番号の元': CATS, '乱数': 3, '学んだ最後の日': H['年月日'].max(), '頭': len(H), '作った時刻': dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime('%Y-%m-%d %H:%M')}, open(f'{out}/meta.json', 'w', encoding='utf-8'), ensure_ascii=False)
log('できた', {f: f'{os.path.getsize(f"{out}/{f}") / 1e6:.1f}MB' for f in sorted(os.listdir(out))})
