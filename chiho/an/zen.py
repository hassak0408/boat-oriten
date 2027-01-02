"""地方の全部の場で学んだモデル（検証計画 LD1・LD2・NN1・LD3b・NN2）を読んで、今日の馬の見込みを出す。学ぶのは zen_train.py（週1回。chiho-zen.yml）、置き場は非公開のリポジトリの枝 model。
置き場の中は「部分」ごと（zen_train.py の PARTS。ki・ki_old・nn・nn_old …）：meta.json（材料の名前、場・馬場・天候・性の番号、学んだ最後の日）、soft_0〜2.txt.gz（1〜3着の順）、soft3_0〜2.txt.gz（3着内用の重みで学んだ順）、top3_0〜2.txt.gz（3着内を直接）、margin_0〜2.txt.gz（着差）、nn.npz（ニューラルネット）。
部分に分かれていない前の置き方（meta.json などが枝の頭にある）は、ki と nn として読む。"""
import gzip, json, os, subprocess
import numpy as np, pandas as pd
FORM = {'順': 'ki', 'NN': 'nn'}      # どの部分を使うか（nar_fix.json の「形」。無ければこれ）。順3＝3着内の元だけ別の重みで学んだ順の木（検証計画 T3）、名前＝名前も覚えるニューラルネット（NN3）。3着内を直接・着差の木は、いつも ki


def save(ms, out, kind):
    for i, b in enumerate(ms):
        with gzip.open(f'{out}/{kind}_{i}.txt.gz', 'wt', encoding='utf-8') as f: f.write(b.model_to_string(num_iteration=b.best_iteration))


def fetch(store, out, br='model'):
    """非公開のリポジトリの枝（学んだ物＝model、昔のデータ＝old）を out に取り出す（ワークフローの中だけ）"""
    os.makedirs(out, exist_ok=True)
    subprocess.run(['git', '-C', store, 'fetch', '-q', '--depth', '1', 'origin', br], check=True)
    a = subprocess.Popen(['git', '-C', store, 'archive', 'FETCH_HEAD'], stdout=subprocess.PIPE); subprocess.run(['tar', '-x', '-C', out], stdin=a.stdout, check=True)
    if a.wait(): raise RuntimeError('学んだ物を取り出せなかった')


def where(path, part):
    """部分の置き場。無ければ None"""
    if os.path.exists(f'{path}/{part}/meta.json'): return f'{path}/{part}'
    return path if part in ('ki', 'nn') and os.path.exists(f'{path}/meta.json') and (part == 'ki' or os.path.exists(f'{path}/nn.npz')) else None


def has(path, form): return all(where(path, p) and (k != '順3' or os.path.exists(f'{where(path, p)}/soft3_0.txt.gz')) for k, p in form.items())


def _meta(path, part, TE, today):
    """その部分の説明と、番号を付けた今日の馬の表。古すぎる・合わない物なら止める"""
    meta = json.load(open(f'{where(path, part)}/meta.json', encoding='utf-8')); age = (pd.Timestamp(today) - pd.Timestamp(meta['学んだ最後の日'])).days
    if age < 0 or age > int(os.environ.get('CHIHO_ZEN_AGE', 45)): raise RuntimeError(f"{part} の学んだ最後の日 {meta['学んだ最後の日']} が合わない")
    F = list(dict.fromkeys(meta['順'] + meta['3着内'])); X = TE.copy(); lack = [c for c in F if c not in X and c not in meta['番号']]
    if lack: raise RuntimeError(f'{part} の材料が足りない {lack[:5]}')
    for c, s in meta['番号の元'].items(): X[c] = X[s].astype(str).str.strip().map({k.strip(): v for k, v in meta['番号'][c].items()})
    if X['場c'].isna().any(): raise RuntimeError(f'{part} に、学んでいない場がある')
    for c in F: X[c] = pd.to_numeric(X[c], errors='coerce').astype('float32')
    return meta, X.assign(年月日=X['競走年月日'], 場=X['競馬場'], R=X['レース番号'])


def _trees(d, k, n):
    import lightgbm as lgb
    return [lgb.Booster(model_str=gzip.open(f'{d}/{k}_{i}.txt.gz', 'rt', encoding='utf-8').read()) for i in range(n)]


def predict(path, TE, today, form=None, jra=None, runs=None):
    """TE（pipe.py の今日の馬の表）に、1着 p1・そこからの3着内 p3順・直接の3着内 p3・着差 mg と、ニューラルネットの1着 nn1・3着内 nn3（名前も覚える方は na1・na3）を出して返す（行の順は TE のまま）。
    jra＝中央の成績の置き場（jra/data）。学んだ物の材料に中央の成績（中_◯。検証計画 CJ1）があり、TE に無い時に、ここから作る。
    runs＝走りの並びの元（検証計画 SQ1。{'roots': 月ごとのデータの置き場, 'card': {'R': 今日のレース, 'H': 今日の馬}}）。形に「走り」がある時だけ使い、1着 sq1・3着内 sq3 を出す。
    古すぎる・合わない物なら止める（呼ぶ側で前の形に戻す）"""
    import jsoft
    form = {**FORM, **(form or {})}; form = {k: v for k, v in form.items() if v}
    if not has(path, form): raise RuntimeError(f'学んだ物がそろっていない {form}')
    cj = {c for p in {'ki', *form.values()} for c in json.load(open(f'{where(path, p)}/meta.json', encoding='utf-8'))['順'] if c.startswith('中_')}
    if cj - set(TE.columns):
        import cj_feat
        if not (jra and os.path.isdir(jra)): raise RuntimeError('中央の成績の置き場が無い')
        C = cj_feat.attach(TE, cj_feat.table(jra)); C.index = TE.index; TE = TE.join(C[[c for c in C if c not in TE]])
    mk, X = _meta(path, 'ki', TE, today); d = where(path, 'ki'); out = dict(p3=np.mean([b.predict(X[mk['3着内']]) for b in _trees(d, 'top3', mk['乱数'])], axis=0), mg=np.mean([b.predict(X[mk['3着内']]) for b in _trees(d, 'margin', mk['乱数'])], axis=0)); days = {'ki': mk['学んだ最後の日']}
    for k, p in form.items():
        m, B = (mk, X) if p == 'ki' else _meta(path, p, TE, today); d = where(path, p); days[p] = m['学んだ最後の日']
        if k == '順': out['p1'], q = jsoft.predict(_trees(d, 'soft', m['乱数']), B, m['順']); out.setdefault('p3順', q)
        elif k == '順3': out['p3順'] = jsoft.predict(_trees(d, 'soft3', m['乱数']), B, m['順'])[1]
        elif k == 'NN': import zen_nn; out['nn1'], out['nn3'] = zen_nn.predict(zen_nn.load(f'{d}/nn.npz'), B)
        elif k == '名前': import zen_nn3; out['na1'], out['na3'] = zen_nn3.predict(zen_nn3.load(f'{d}/nn.npz'), B)
        elif k == '走り':
            import zen_nn4, seq_runs
            ms = zen_nn4.load(f'{d}/nn.npz')
            if not runs: raise RuntimeError('走りの並びの元が無い')
            T, sq = seq_runs.build([seq_runs.nar(runs['roots'], last=str(int(today) - 1), card=runs['card']), seq_runs.jra(jra, os.path.join(os.path.dirname(jra), 'ses'))], K=ms[0]['cfg']['K']); B = B.assign(行=seq_runs.rows(T, B['競馬場'], B['競走年月日'], B['レース番号'], B['馬番'])); sq['B']['gi'][B['行'].values] = 0      # 今回の馬場は「良」とみなす
            out['sq1'], out['sq3'] = zen_nn4.predict(ms, B, sq); del T, sq
        else: raise RuntimeError(f'知らない形 {k}')
    if not all(np.isfinite(v).all() for v in out.values()): raise RuntimeError('数でない見込みが出た')
    return out, f"学んだ最後の日 {'・'.join(sorted(set(days.values())))}・学んだ頭 {mk['頭']:,}・材料 {len(mk['順'])}/{len(mk['3着内'])}・使った部分 {'・'.join(days)}{'・中央の成績あり' if cj else ''}"
