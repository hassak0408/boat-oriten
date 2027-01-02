"""地方：ニューラルネットの次の形（検証計画 NN3）。zen_nn.py（NN1）に、(b) 騎手・調教師・父・母父・馬主・生産牧場の名前ごとの数（埋め込み。学ぶ行で20頭より少ない名前は「知らない」にまとめ、学ぶ時も1割は「知らない」に替えて慣らす）と、
(c) レースの馬どうしを見合わせる層（注意の層）を足せるようにした物。材料の直し方・レースの表は zen_nn.py の物を使う。学ぶのは jax、見込みは numpy だけで出せる。"""
import numpy as np, pandas as pd
import zen_nn as N1
ENT = {'騎手': ['騎手名', '騎手所属'], '調教師': ['調教師', '調教師所属'], '父': ['父馬名'], '母父': ['母父馬名'], '馬主': ['馬主氏名'], '牧場': ['生産牧場名']}
DIM = {'騎手': 16, '調教師': 16, '父': 16, '母父': 8, '馬主': 8, '牧場': 8}
NAME = dict(ents=tuple(ENT), ewd=1.)      # 2020年だけで選んだ、名前の覚え方（検証計画 NN3 の下ごしらえの2回目）。名前の数を強めに0へ引き戻して、覚えすぎを防ぐ
BEST = dict(N1.BEST, **NAME, two=(1., 1., 1.))      # 本番の形（検証計画 NN3・T3。2020年だけで選んだ）：1〜3着を同じ重みで学ぶ2つ目の出口を足して鍛え、見込みは1つ目の出口（1着と、そこからの3着内）を使う


def name_key(X, e):
    if f'名_{e}' in X: return X[f'名_{e}'].astype(object).fillna('').astype(str)
    c = ENT[e]; s = X[c[0]].astype(str).str.strip(); s = s.str[:10] if c[0] == '生産牧場名' else s; return s if len(c) == 1 else s + '|' + X[c[1]].astype(str).str.strip()


def add_names(H, roots, ents=tuple(ENT)):
    """月ごとの出馬表（data_all と昔の分）から、名前の列（名_騎手 など。同じ字を何度も持たない形）を H に足す。鍵は 競馬場・競走年月日・レース番号・馬番"""
    import glob
    K = ['競馬場', '競走年月日', 'レース番号']; uc = K + ['馬番'] + sorted({c for e in ents for c in ENT[e]}); D = {e: {} for e in ents}; C = {e: [] for e in ents}; KS = []
    for root in roots:
        for f in sorted(glob.glob(f'{root}/race/2*/*horselist*.csv.gz')):
            X = pd.read_csv(f, dtype=str, keep_default_na=False, usecols=uc)
            if not len(X): continue
            KS.append(X[K[0]].str.strip() + '|' + X[K[1]] + '|' + X[K[2]].str.strip() + '|' + X['馬番'].str.strip())
            for e in ents: u, i = np.unique(name_key(X, e).values.astype(str), return_inverse=True); m = np.array([D[e].setdefault(k, len(D[e])) for k in u], np.int32); C[e].append(m[i])
    ix = pd.Series(np.arange(sum(map(len, KS))), index=np.concatenate([k.values for k in KS])); ix = ix[~ix.index.duplicated(keep='last')]; num = lambda v: pd.to_numeric(v, errors='coerce').astype(int).astype(str)
    r = ix.reindex(H[K[0]].astype(str).str.strip() + '|' + H[K[1]].astype(str) + '|' + num(H[K[2]]) + '|' + num(H['馬番'])).values; miss = int(np.isnan(r).sum())
    if miss > len(H) * .01: raise RuntimeError(f'名前の付かない行が多い {miss}')
    for e in ents: c = np.concatenate(C[e]); H[f'名_{e}'] = pd.Categorical.from_codes(np.where(np.isnan(r), -1, c[np.nan_to_num(r).astype(int)]), categories=list(D[e]))
    return miss


def vocab(X, ents, lo=20):
    out = {}
    for e in ents: v = name_key(X, e).value_counts(); out[e] = {k: i + 1 for i, k in enumerate(v.index[(v.values >= lo) & (v.index != '') & (v.index != '|')])}
    return out


def ids(X, V): return np.column_stack([name_key(X, e).map(V[e]).fillna(0).astype(np.int32).values for e in V]) if V else np.zeros((len(X), 0), np.int32)


def fit(X, F, seeds=(0, 1, 2), epochs=12, lr=3e-3, wd=1e-2, drop=.3, hid=(512, 256, 64), batch=256, wt=(1., .5, .25), ema=.999, rw=None, log=None, ents=(), attn=0, heads=4, pe=.1, lo=20, ewd=None, elr=1., late=0, two=None, aux=0.):
    """ents：名前を覚える物（ENT の鍵）。attn：注意の層の数。pe：学ぶ時に「知らない」へ替える割合、lo：これより少ない名前は「知らない」、ewd：名前の数を0へ引き戻す強さ（None＝wd と同じ）、elr：名前の数の学ぶ速さの倍率、late：1＝名前を最後の層だけに入れる、two：3着内用の2つ目の出口の着の重み（例 (1,1,1)。検証計画 T3。None＝出口は1つ。4つ目・5つ目を書けば4着・5着の順も学ぶ）、aux：着差（1000mあたりの秒、0〜5）を当てる出口も足す時の重み（0＝足さない。見込みには使わない）。ほかは zen_nn.fit と同じ"""
    import jax, jax.numpy as jnp
    P = N1.prep_fit(X, F); A, M = N1.prep(X, P); V = vocab(X, ents, lo); I = ids(X, V); T, W = N1.races(X, max(len(wt), len(two or ()))); keep = (W == 1).any(1) & ((T >= 0).sum(1) >= 2); T, W = T[keep], W[keep]; rwr = np.ones(len(T), np.float32) if rw is None else np.asarray(rw, np.float32)[T[:, 0]]
    d = A.shape[1]; ne = sum(DIM[e] for e in ents); D = 2 * d + M.shape[1] + (0 if late else ne); h1, h2, h3 = hid; cfg = dict(attn=attn, heads=heads, ents=list(ents), late=int(late), two=list(two) if two else None); nh = (2 if two else 1) + (1 if aux else 0);
    if aux: import zen_model; mg = zen_model.margin(X).to_numpy(np.float32); mo = np.isfinite(mg).astype(np.float32); mg = np.nan_to_num(mg)
    else: mg = mo = np.zeros(len(X), np.float32)
    ewd = wd if ewd is None else ewd

    def init(key):
        ks = iter(jax.random.split(key, 8 + 8 * attn + len(ents))); de = lambda a, b, g=1.: (jax.random.normal(next(ks), (a, b)) * np.sqrt(2 / a) * g, jnp.zeros(b)); p = dict(l1=de(D, h1), l2=de(h1, h2), l3=de(3 * h2 + (ne if late else 0), h3), l4=de(h3, nh, .1))
        for i in range(attn): p[f'q{i}'] = de(h2, 3 * h2, .7); p[f'o{i}'] = de(h2, h2, .1); p[f'f{i}'] = de(h2, h2); p[f'g{i}'] = de(h2, h2, .1); p[f'n{i}'] = (jnp.ones(h2), jnp.zeros(h2)); p[f'm{i}'] = (jnp.ones(h2), jnp.zeros(h2))
        for e in ents: p[f'e_{e}'] = jax.random.normal(next(ks), (len(V[e]) + 1, DIM[e])) * .05
        return p

    def net(p, a, m, ix, mk, key=None):
        k = mk[..., None]; n = k.sum(1, keepdims=True); ks = iter(jax.random.split(key, 12 + 4 * attn)) if key is not None else None; dr = (lambda v, r=drop: v * jax.random.bernoulli(next(ks), 1 - r, v.shape) / (1 - r)) if key is not None else (lambda v, r=drop: v)
        x = [a, (a - (a * k).sum(1, keepdims=True) / n) * k, m]; z = []
        for j, e in enumerate(ents): i = ix[..., j]; i = jnp.where(jax.random.bernoulli(next(ks), pe, i.shape), 0, i) if key is not None else i; (z if late else x).append(p[f'e_{e}'][i] * k)
        h = dr(jax.nn.relu(jnp.concatenate(x, -1) @ p['l1'][0] + p['l1'][1])); h = dr(jax.nn.relu(h @ p['l2'][0] + p['l2'][1])); ln = lambda v, q: ((v - v.mean(-1, keepdims=True)) / jnp.sqrt(v.var(-1, keepdims=True) + 1e-5)) * q[0] + q[1]; B, N, C = h.shape
        for i in range(attn):
            q, r, v = jnp.split(ln(h, p[f'n{i}']) @ p[f'q{i}'][0] + p[f'q{i}'][1], 3, -1); sp = lambda z: z.reshape(B, N, heads, C // heads).transpose(0, 2, 1, 3); s = sp(q) @ sp(r).transpose(0, 1, 3, 2) / np.sqrt(C // heads); s = jax.nn.softmax(jnp.where(mk[:, None, None, :] > 0, s, -1e9), -1)
            h = h + dr((s @ sp(v)).transpose(0, 2, 1, 3).reshape(B, N, C) @ p[f'o{i}'][0] + p[f'o{i}'][1], .1); h = h + dr(jax.nn.relu(ln(h, p[f'm{i}']) @ p[f'f{i}'][0] + p[f'f{i}'][1]) @ p[f'g{i}'][0] + p[f'g{i}'][1], .1)
        mean = (h * k).sum(1, keepdims=True) / n; mx = jnp.where(k > 0, h, -1e9).max(1, keepdims=True); h = jnp.concatenate([h, jnp.broadcast_to(mean, h.shape), jnp.broadcast_to(mx, h.shape)] + z, -1); h = dr(jax.nn.relu(h @ p['l3'][0] + p['l3'][1])); return h @ p['l4'][0] + p['l4'][1]

    def loss(p, a, m, ix, mk, o, w, gy, go, key):
        S = net(p, a, m, ix, mk, key); L = 0.
        for j, ws in enumerate((wt, two) if two else (wt,)):
            s = S[..., j]; al = mk > 0
            for i, wk in enumerate(ws, 1): t = (o == i); z = jax.nn.logsumexp(jnp.where(al, s, -1e9), axis=1); L = L + wk * jnp.where(t.any(1), z - jnp.where(t, s, 0).sum(1), 0.) * w; al = al & ~t
        if aux: L = L + aux * (((S[..., -1] - gy) ** 2) * go).sum(1) / jnp.maximum(go.sum(1), 1) * w
        return L.sum() / w.sum()

    steps = epochs * (len(T) // batch); out = []; tm = jax.tree_util.tree_map

    @jax.jit
    def step(p, mu, nu, e, i, a, m, ix, mk, o, w, gy, go, key):
        v, g = jax.value_and_grad(loss)(p, a, m, ix, mk, o, w, gy, go, key); t = i + 1; l = lr * jnp.minimum(1., t / (.05 * steps + 1)) * .5 * (1 + jnp.cos(jnp.pi * jnp.minimum(1., t / steps)))
        mu = tm(lambda x, y: .9 * x + .1 * y, mu, g); nu = tm(lambda x, y: .999 * x + .001 * y * y, nu, g); p = {c: tm(lambda q, x, y, r=(elr if c[:2] == 'e_' else 1.), u=(ewd if c[:2] == 'e_' else wd): q - l * r * ((x / (1 - .9 ** t)) / (jnp.sqrt(y / (1 - .999 ** t)) + 1e-8) + (u * q if q.ndim == 2 else 0.)), p[c], mu[c], nu[c]) for c in p}
        d_ = jnp.minimum(ema, (1. + t) / (10. + t)); return p, mu, nu, tm(lambda x, y: d_ * x + (1 - d_) * y, e, p), v

    for sd in seeds:
        rng = np.random.default_rng(sd); key = jax.random.PRNGKey(sd); p = init(key); mu = tm(jnp.zeros_like, p); nu = mu; e = p; i = 0
        for ep in range(epochs):
            o = rng.permutation(len(T))
            for b in range(len(T) // batch):
                r = o[b * batch:(b + 1) * batch]; t = T[r]; mk = (t >= 0).astype(np.float32); key, k = jax.random.split(key); p, mu, nu, e, v = step(p, mu, nu, e, i, A[t] * mk[..., None], M[t].astype(np.float32) * mk[..., None], I[t] * (t >= 0)[..., None], mk, W[r], rwr[r], mg[t], mo[t] * mk, k); i += 1
        out.append(dict(P=P, V=V, cfg=cfg, p=tm(lambda x: np.asarray(x, np.float32), e)))
        if log: log('モデル NN3', '乱数', sd, 'レース', len(T), '材料', D, cfg)
    return out


def score(md, X, A, M, I, T):
    """numpy だけで点数を出す（X の行の順）"""
    p, c = md['p'], md['cfg']; nh = 2 if c.get('two') else 1; s = np.full((len(X), nh), np.nan); relu = lambda v: np.maximum(v, 0); ln = lambda v, q: ((v - v.mean(-1, keepdims=True)) / np.sqrt(v.var(-1, keepdims=True) + 1e-5)) * q[0] + q[1]; f = lambda v, k: v @ p[k][0] + p[k][1]
    for b in range(0, len(T), 1000):
        t = T[b:b + 1000]; mk = (t >= 0).astype(np.float32); k = mk[..., None]; n = k.sum(1, keepdims=True); a = A[t] * k; z = [p[f'e_{e}'][I[t][..., j] * (t >= 0)] * k for j, e in enumerate(c['ents'])]; x = [a, (a - a.sum(1, keepdims=True) / n) * k, M[t].astype(np.float32) * k] + ([] if c.get('late') else z)
        h = relu(f(relu(f(np.concatenate(x, -1), 'l1')), 'l2')); B, N, C = h.shape; H = c['heads']; sp = lambda z: z.reshape(B, N, H, C // H).transpose(0, 2, 1, 3)
        for i in range(c['attn']):
            q, r, v = np.split(f(ln(h, p[f'n{i}']), f'q{i}'), 3, -1); w = sp(q) @ sp(r).transpose(0, 1, 3, 2) / np.sqrt(C // H); w = np.where(mk[:, None, None, :] > 0, w, -1e9); w = np.exp(w - w.max(-1, keepdims=True)); w = w / w.sum(-1, keepdims=True); h = h + f((w @ sp(v)).transpose(0, 2, 1, 3).reshape(B, N, C), f'o{i}'); h = h + f(relu(f(ln(h, p[f'm{i}']), f'f{i}')), f'g{i}')
        mean = (h * k).sum(1, keepdims=True) / n; mx = np.where(k > 0, h, -1e9).max(1, keepdims=True); h = np.concatenate([h, np.broadcast_to(mean, h.shape), np.broadcast_to(mx, h.shape)] + (z if c.get('late') else []), -1); v = f(relu(f(h, 'l3')), 'l4')[..., :nh]; j = t >= 0; s[t[j]] = v[j]
    return s


def predict(ms, X, both=False):
    """1着の見込み（乱数ごとの平均）と、そこから作った3着内の見込み。both なら、2つ目の出口から作った3着内も足して返す（出口が1つなら同じ物）。X の行の順"""
    import jsoft
    idx, g = jsoft._sorted(X); st, sz = jsoft.groups(g); Z = X.loc[idx]; A, M = N1.prep(Z, ms[0]['P']); I = ids(Z, ms[0]['V']); T, _ = N1.races(Z)
    S = [score(md, Z, A, M, I, T) for md in ms]; q = lambda j: (lambda p: p / np.repeat(np.add.reduceat(p, st), sz))(np.mean([jsoft.softmax_masked(s[:, j], np.ones(len(Z)), st, sz)[0] for s in S], axis=0)); p = q(0); out = [p, jsoft.harville3(p, st, sz)] + ([jsoft.harville3(q(S[0].shape[1] - 1), st, sz)] if both else [])
    return tuple(pd.Series(v, index=idx).reindex(X.index).values for v in out)


def save(ms, path):
    """重み・材料の直し方・名前の番号を1つの npz に置く（見込みを出す時は numpy だけで読める。名前が入るので、置き場は非公開の方だけ）"""
    import json
    P = ms[0]['P']; d = {'miss': P['miss']}; ks = []
    for i, (u, z) in enumerate(P['Q']): d[f'u{i}'] = u; d[f'z{i}'] = z
    for k, m in enumerate(ms):
        for n, v in m['p'].items():
            for j, x in enumerate(v if isinstance(v, (tuple, list)) else (v,)): d[f'a{len(ks)}'] = np.asarray(x, np.float32); ks.append([k, n, j if isinstance(v, (tuple, list)) else -1])
    d['meta'] = np.array(json.dumps({'num': P['num'], 'cat': P['cat'], '乱数': len(ms), 'cfg': ms[0]['cfg'], 'V': {e: list(v) for e, v in ms[0]['V'].items()}, '鍵': ks}, ensure_ascii=False)); np.savez_compressed(path, **d)


def load(path):
    import json
    d = np.load(path, allow_pickle=False); m = json.loads(str(d['meta'])); P = dict(num=m['num'], cat=m['cat'], miss=d['miss'], Q=[(d[f'u{i}'], d[f'z{i}']) for i in range(len(m['num']))]); V = {e: {k: i + 1 for i, k in enumerate(v)} for e, v in m['V'].items()}; ps = [{} for _ in range(m['乱数'])]
    for i, (k, n, j) in enumerate(m['鍵']):
        if j < 0: ps[k][n] = d[f'a{i}']
        else: ps[k].setdefault(n, []).append(d[f'a{i}'])
    return [dict(P=P, V=V, cfg=m['cfg'], p=p) for p in ps]
