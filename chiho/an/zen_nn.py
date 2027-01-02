"""地方：レースの中で1〜3着の順を学ぶニューラルネット（検証計画 NN1）。目的は jsoft と同じ（1〜3着の順。重み 1・0.5・0.25）。木のモデル（jsoft）とは間違え方が違うので、混ぜて使う。
材料は順を学ぶモデルと同じ。数は学ぶ行の並び順で正規分布の形に直し、無い値は0と「無い」の印、場・馬場・天候・性は1つずつの印にする。1頭ずつの層のあとで、レースの全部の馬の平均と最大を足して点数を出す
（相手の顔ぶれを見る）。学ぶのは jax（GitHub の方）、見込みを出すのは numpy だけ（朝は jax が要らない）。"""
import numpy as np, pandas as pd
CAT = ['場c', '馬場c', '天候c', '性c']; NMAX = 18
BEST = dict(epochs=12, lr=3e-3, wd=1e-2, drop=.3, hid=(512, 256, 64), batch=256)      # 2020年だけで選んだ作り（nk_nn0.py。検証計画 NN1）


def _norm_ppf(p):
    from scipy.special import ndtri
    return ndtri(p)


def prep_fit(X, F):
    """材料の直し方を、学ぶ行だけで決める"""
    num = [c for c in F if c not in CAT]; Q = []; miss = []; grid = np.linspace(0, 1, 101); z = _norm_ppf(np.clip(grid, .003, .997))
    for c in num:
        v = X[c].to_numpy(np.float64); ok = np.isfinite(v); q = np.quantile(v[ok], grid) if ok.any() else np.zeros(101)
        u, i = np.unique(q, return_inverse=True); zz = np.bincount(i, z) / np.bincount(i)      # 同じ値が続く所は、その平均の位置
        t = np.interp(v[ok], u, zz) if ok.any() else np.zeros(1); mu, sd = float(t.mean()), float(t.std()) or 1.0
        Q.append((u.astype(np.float32), ((zz - mu) / sd).astype(np.float32))); miss.append(bool(.005 < 1 - ok.mean() < .995))
    return dict(num=num, Q=Q, miss=np.array(miss), cat={c: int(np.nanmax(X[c].to_numpy(np.float64))) + 1 for c in F if c in CAT})


def prep(X, P):
    """行の順は X のまま。数の材料（直したもの）と、印（無い・場など）を返す"""
    A = np.zeros((len(X), len(P['num'])), np.float32); M = np.zeros((len(X), int(P['miss'].sum()) + sum(P['cat'].values())), np.uint8); j = 0
    for i, c in enumerate(P['num']):
        v = X[c].to_numpy(np.float64); ok = np.isfinite(v); u, zz = P['Q'][i]; A[ok, i] = np.interp(v[ok], u, zz) if len(u) > 1 else 0.0
        if P['miss'][i]: M[:, j] = ~ok; j += 1
    for c, k in P['cat'].items():
        v = X[c].to_numpy(np.float64); ok = np.isfinite(v) & (v >= 0) & (v < k); M[np.flatnonzero(ok), j + v[ok].astype(int)] = 1; j += k
    return A, M


def races(X, top=3):
    """レースごとの行の番号の表（足りない所は -1）と、着の順（1〜top。ほかは9）。同着は馬番の順"""
    o = pd.DataFrame({'d': X['年月日'].astype(str).values, 'p': X['場'].astype(str).values, 'r': pd.to_numeric(X['R'], errors='coerce').values, 'b': pd.to_numeric(X['馬番'], errors='coerce').values, 'i': np.arange(len(X))})
    o['f'] = pd.to_numeric(X['着'], errors='coerce').fillna(99).values if '着' in X else 99
    o = o.sort_values(['d', 'p', 'r', 'f', 'b']); g = o.groupby(['d', 'p', 'r'], sort=False).ngroup().values; k = o.groupby(['d', 'p', 'r'], sort=False).cumcount().values
    T = np.full((g.max() + 1, NMAX), -1, np.int64); T[g[k < NMAX], k[k < NMAX]] = o['i'].values[k < NMAX]; W = np.full(T.shape, 9, np.int8); j = (k < top) & (o['f'].values < 90); W[g[j], k[j]] = k[j] + 1
    return T, W


def fit(X, F, seeds=(0, 1, 2), epochs=12, lr=1e-3, wd=1e-2, drop=.3, hid=(256, 128, 64), batch=256, wt=(1., .5, .25), ema=.999, rw=None, log=None, val=None):
    """X：学ぶ行（勝・着・年月日・場・R・馬番と材料）。勝ち馬のいないレースは除く。val=(行, ) を渡すと、回ごとの1着の当て分けを log に出す"""
    import jax, jax.numpy as jnp
    P = prep_fit(X, F); A, M = prep(X, P); T, W = races(X); keep = (W == 1).any(1) & ((T >= 0).sum(1) >= 2); T, W = T[keep], W[keep]; rwr = np.ones(len(T), np.float32) if rw is None else np.asarray(rw, np.float32)[T[:, 0]]
    d = A.shape[1]; D = 2 * d + M.shape[1]; h1, h2, h3 = hid

    def init(key):
        ks = jax.random.split(key, 4); sz = [(D, h1), (h1, h2), (3 * h2, h3), (h3, 1)]
        return [(jax.random.normal(k, s) * np.sqrt(2 / s[0]) * (1 if i < 3 else .1), jnp.zeros(s[1])) for i, (k, s) in enumerate(zip(ks, sz))]

    def net(p, a, m, mk, key=None):
        k = mk[..., None]; rel = (a - (a * k).sum(1, keepdims=True) / k.sum(1, keepdims=True)) * k; x = jnp.concatenate([a, rel, m], -1)
        dr = (lambda v, q: v * jax.random.bernoulli(q, 1 - drop, v.shape) / (1 - drop)) if key is not None and drop > 0 else (lambda v, q: v); ks = jax.random.split(key, 3) if key is not None else [None] * 3
        h = dr(jax.nn.relu(x @ p[0][0] + p[0][1]), ks[0]); h = dr(jax.nn.relu(h @ p[1][0] + p[1][1]), ks[1]); mean = (h * k).sum(1, keepdims=True) / k.sum(1, keepdims=True); mx = jnp.where(k > 0, h, -1e9).max(1, keepdims=True)
        h = jnp.concatenate([h, jnp.broadcast_to(mean, h.shape), jnp.broadcast_to(mx, h.shape)], -1); h = dr(jax.nn.relu(h @ p[2][0] + p[2][1]), ks[2]); return (h @ p[3][0] + p[3][1])[..., 0]

    def loss(p, a, m, mk, o, w, key):
        s = net(p, a, m, mk, key); al = mk > 0; L = 0.
        for i, wk in enumerate(wt, 1):
            t = (o == i); has = t.any(1); z = jax.nn.logsumexp(jnp.where(al, s, -1e9), axis=1); L = L + wk * jnp.where(has, z - jnp.where(t, s, 0).sum(1), 0.) * w; al = al & ~t
        return L.sum() / w.sum()

    steps = epochs * (len(T) // batch); out = []

    @jax.jit
    def step(p, mu, nu, e, i, a, m, mk, o, w, key):
        v, g = jax.value_and_grad(loss)(p, a, m, mk, o, w, key); t = i + 1; l = lr * jnp.minimum(1., t / (.05 * steps + 1)) * .5 * (1 + jnp.cos(jnp.pi * jnp.minimum(1., t / steps)))
        mu = jax.tree.map(lambda x, y: .9 * x + .1 * y, mu, g); nu = jax.tree.map(lambda x, y: .999 * x + .001 * y * y, nu, g)
        p = jax.tree.map(lambda q, x, y: q - l * ((x / (1 - .9 ** t)) / (jnp.sqrt(y / (1 - .999 ** t)) + 1e-8) + (wd * q if q.ndim == 2 else 0.)), p, mu, nu); d_ = jnp.minimum(ema, (1. + t) / (10. + t)); e = jax.tree.map(lambda x, y: d_ * x + (1 - d_) * y, e, p); return p, mu, nu, e, v

    for sd in seeds:
        rng = np.random.default_rng(sd); key = jax.random.PRNGKey(sd); p = init(key); mu = jax.tree.map(jnp.zeros_like, p); nu = mu; e = p; i = 0
        for ep in range(epochs):
            tot = 0.; o = rng.permutation(len(T))
            for b in range(len(T) // batch):
                r = o[b * batch:(b + 1) * batch]; t = T[r]; mk = (t >= 0).astype(np.float32); a = A[t] * mk[..., None]; m = M[t].astype(np.float32) * mk[..., None]; key, k = jax.random.split(key)
                p, mu, nu, e, v = step(p, mu, nu, e, i, a, m, mk, W[r], rwr[r], k); i += 1; tot += float(v) if b % 50 == 0 else 0
            if log and val is not None:
                q = predict([dict(P=P, p=[(np.asarray(x), np.asarray(y)) for x, y in e])], val)[0]; log('NN 乱数', sd, '回', ep + 1, '確かめの1着の当て分け', round(float(-np.log(np.clip(q[val['勝'].values == 1], 1e-9, 1)).mean()), 4))
        out.append(dict(P=P, p=[(np.asarray(x, np.float32), np.asarray(y, np.float32)) for x, y in e]))
        if log: log('モデル NN', '乱数', sd, 'レース', len(T), '材料', D)
    return out


def score(md, X, A=None, M=None, T=None):
    """numpy だけで点数を出す（X の行の順）"""
    if A is None: A, M = prep(X, md['P'])
    if T is None: T, _ = races(X)
    s = np.full(len(X), np.nan); relu = lambda v: np.maximum(v, 0); p = md['p']
    for i in range(0, len(T), 2000):
        t = T[i:i + 2000]; mk = (t >= 0).astype(np.float32); k = mk[..., None]; a = A[t] * k; m = M[t].astype(np.float32) * k; n = k.sum(1, keepdims=True); x = np.concatenate([a, (a - a.sum(1, keepdims=True) / n) * k, m], -1)
        h = relu(x @ p[0][0] + p[0][1]); h = relu(h @ p[1][0] + p[1][1]); mean = (h * k).sum(1, keepdims=True) / n; mx = np.where(k > 0, h, -1e9).max(1, keepdims=True); h = np.concatenate([h, np.broadcast_to(mean, h.shape), np.broadcast_to(mx, h.shape)], -1)
        v = (relu(h @ p[2][0] + p[2][1]) @ p[3][0] + p[3][1])[..., 0]; j = t >= 0; s[t[j]] = v[j]
    return s


def predict(ms, X):
    """1着の見込み（乱数ごとにレースの中で足して1にした物の平均）と、そこからの3着内の見込み（ハービル）。X の行の順"""
    import jsoft
    idx, g = jsoft._sorted(X); st, sz = jsoft.groups(g); Z = X.loc[idx]; A, M = prep(Z, ms[0]['P']); T, _ = races(Z); ps = []
    for md in ms: s = score(md, Z, A, M, T); ps.append(jsoft.softmax_masked(s, np.ones(len(Z)), st, sz)[0])
    p = np.mean(ps, axis=0); p = p / np.repeat(np.add.reduceat(p, st), sz); p3 = jsoft.harville3(p, st, sz)
    return pd.Series(p, index=idx).reindex(X.index).values, pd.Series(p3, index=idx).reindex(X.index).values


def save(ms, path):
    """重みと材料の直し方を1つの npz に置く（見込みを出す時は numpy だけで読める）"""
    import json
    P = ms[0]['P']; d = {'meta': np.array(json.dumps({'num': P['num'], 'cat': P['cat'], '乱数': len(ms)}, ensure_ascii=False)), 'miss': P['miss']}
    for i, (u, z) in enumerate(P['Q']): d[f'u{i}'] = u; d[f'z{i}'] = z
    for k, m in enumerate(ms):
        for j, (w, b) in enumerate(m['p']): d[f'w{k}_{j}'] = np.asarray(w, np.float32); d[f'b{k}_{j}'] = np.asarray(b, np.float32)
    np.savez_compressed(path, **d)


def load(path):
    import json
    d = np.load(path, allow_pickle=False); m = json.loads(str(d['meta'])); P = dict(num=m['num'], cat=m['cat'], miss=d['miss'], Q=[(d[f'u{i}'], d[f'z{i}']) for i in range(len(m['num']))])
    return [dict(P=P, p=[(d[f'w{k}_{j}'], d[f'b{k}_{j}']) for j in range(4)]) for k in range(m['乱数'])]
