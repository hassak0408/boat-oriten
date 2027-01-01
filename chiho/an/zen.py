"""地方の全部の場で学んだモデル（検証計画 LD1・LD2）を読んで、今日の馬の見込みを出す。学ぶのは zen_train.py（週1回の夜）、置き場は非公開のリポジトリの枝 model。
置き場の中：meta.json（材料の名前、場・馬場・天候・性の番号、学んだ最後の日）、soft_0〜2.txt.gz（1〜3着の順）、top3_0〜2.txt.gz（3着内を直接）、margin_0〜2.txt.gz（着差）、nn.npz（ニューラルネット。あれば使う。検証計画 NN1）"""
import gzip, json, os, subprocess
import numpy as np, pandas as pd
KINDS = ('soft', 'top3', 'margin')


def save(ms, out, kind):
    for i, b in enumerate(ms):
        with gzip.open(f'{out}/{kind}_{i}.txt.gz', 'wt', encoding='utf-8') as f: f.write(b.model_to_string(num_iteration=b.best_iteration))


def fetch(store, out):
    """非公開のリポジトリの枝 model から、学んだ物を out に取り出す（ワークフローの中だけ）"""
    os.makedirs(out, exist_ok=True)
    subprocess.run(['git', '-C', store, 'fetch', '-q', '--depth', '1', 'origin', 'model'], check=True)
    a = subprocess.Popen(['git', '-C', store, 'archive', 'FETCH_HEAD'], stdout=subprocess.PIPE); subprocess.run(['tar', '-x', '-C', out], stdin=a.stdout, check=True)
    if a.wait(): raise RuntimeError('学んだ物を取り出せなかった')


def load(path):
    import lightgbm as lgb
    meta = json.load(open(f'{path}/meta.json', encoding='utf-8')); rd = lambda k, i: lgb.Booster(model_str=gzip.open(f'{path}/{k}_{i}.txt.gz', 'rt', encoding='utf-8').read())
    return meta, {k: [rd(k, i) for i in range(meta['乱数'])] for k in KINDS}


def predict(path, TE, today):
    """TE（pipe.py の今日の馬の表）に、1着 p1・そこからの3着内 p3順・直接の3着内 p3・着差 mg を出して返す（行の順は TE のまま）。古すぎる・合わない物なら止める（呼ぶ側で今の形に戻す）"""
    import jsoft
    meta, M = load(path)
    age = (pd.Timestamp(today) - pd.Timestamp(meta['学んだ最後の日'])).days
    if age < 0 or age > int(os.environ.get('CHIHO_ZEN_AGE', 45)): raise RuntimeError(f"学んだ最後の日 {meta['学んだ最後の日']} が合わない")
    X = TE.copy(); lack = [c for c in dict.fromkeys(meta['順'] + meta['3着内']) if c not in X and c not in meta['番号']]
    if lack: raise RuntimeError(f'材料が足りない {lack[:5]}')
    for c, s in meta['番号の元'].items(): X[c] = X[s].astype(str).str.strip().map({k.strip(): v for k, v in meta['番号'][c].items()})
    if X['場c'].isna().any(): raise RuntimeError('学んでいない場がある')
    for c in dict.fromkeys(meta['順'] + meta['3着内']): X[c] = pd.to_numeric(X[c], errors='coerce').astype('float32')
    B = X.assign(年月日=X['競走年月日'], 場=X['競馬場'], R=X['レース番号']); p1, p3 = jsoft.predict(M['soft'], B, meta['順'])
    h = np.mean([b.predict(X[meta['3着内']]) for b in M['top3']], axis=0); mg = np.mean([b.predict(X[meta['3着内']]) for b in M['margin']], axis=0)
    out = dict(p1=p1, p3順=p3, p3=h, mg=mg)
    if os.path.exists(f'{path}/nn.npz'):      # ニューラルネット（検証計画 NN1）：1着 nn1・そこからの3着内 nn3
        import zen_nn
        out['nn1'], out['nn3'] = zen_nn.predict(zen_nn.load(f'{path}/nn.npz'), B)
    if not all(np.isfinite(v).all() for v in out.values()): raise RuntimeError('数でない見込みが出た')
    return out, f"学んだ最後の日 {meta['学んだ最後の日']}・学んだ頭 {meta['頭']:,}・材料 {len(meta['順'])}/{len(meta['3着内'])}"
