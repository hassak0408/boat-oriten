"""地方：過去の走りを1つずつそのまま読むニューラルネット（検証計画 SQ1）。zen_nn3.py（名前も覚える NN）に、馬ごとの直近 K 走を読む部分を足した物。
これまでの材料は「前走の着差」「直近3走の平均」のように人が決めた形でまとめてあった。ここでは、1走ごとの 結果（着順・着差・タイム指数・角の位置・上り・人気）と 条件（場・距離・馬場・格・斤量・頭数・相手の強さ）に、今回との違い（何日前・距離の差・同じ場か・同じ馬場か・格の差）を付けて並べ、
今回のレースに合う走りを重く見る（注意）ように学ばせる。はっさくさんの「好走する条件が重なる部分があるのでは?」（12月）の答えを、機械に探させる形。
  runs(H, 馬, K) → {'R': 走りの数（行×種類）, 'prev': 前の走りの行番号（行×K、無ければ -1）, 'B': 今回との違いを出す元}。行は H の行の順
    （gc＝その走りの馬場、gi＝今回の馬場。朝の一覧では今回の馬場が分からないので、予想する行の gi だけを「良」に替える）
  fit(X, F, sq, …)・predict(ms, X, sq)：X は H の一部で、列「行」に H での行番号を持つ"""
import numpy as np, pandas as pd
import zen_nn as N1, zen_nn3 as N3
NEXT = ['指数1', '初角率1', '上り順率1', '終角率1', '上げ1', '後着率1', '後指数差1', '前人気率']; COND = ['距離', '賞金', 'クラス', '格', 'n', '馬番率', '負担重量', '騎勝率', 'E馬', 'E馬平均差', '齢']; NP = 24
BEST = dict(N3.BEST, K=10, rh=(192, 128), rdrop=.1)      # 名前も覚える・直近10走・読む部分を大きく（地方の2020年の下見 nk_sq1.py でいちばん良かった作り。中央は jra_fix.json の「走りを読むNN」で、名前なし）


def runs(H, horse, K=10):
    """H：場c・馬場c・年月日・R と材料の列を持つ表（行の番号は 0〜）。horse：馬の番号（-1＝分からない）"""
    day = pd.to_datetime(H['年月日'].astype(str), format='%Y%m%d').to_numpy().astype('datetime64[D]').astype(np.int64); rn = pd.to_numeric(H['R'], errors='coerce').fillna(0).to_numpy(); h = np.asarray(horse); o = np.lexsort((rn, day, h)); ho = h[o]; same = np.r_[False, (ho[1:] == ho[:-1]) & (ho[1:] >= 0) & (day[o][1:] > day[o][:-1])]
    st = np.arange(len(o)); st = np.maximum.accumulate(np.where(np.r_[True, ho[1:] != ho[:-1]] | (ho < 0), st, 0)); prev = np.full((len(o), K), -1, np.int32); pos = np.arange(len(o))
    for k in range(1, K + 1): j = pos - k; ok = j >= st; prev[o[ok], k - 1] = o[j[ok]]
    for k in range(K): v = prev[:, k]; bad = (v >= 0) & (day[np.maximum(v, 0)] >= day); prev[bad, k] = -1      # 同じ日の2走は使わない
    nx = np.full(len(o), -1, np.int64); nx[o[:-1]] = np.where(same[1:], o[1:], -1); num = lambda c: pd.to_numeric(H[c], errors='coerce').to_numpy(np.float32); n = num('n'); ch = num('着'); d = num('距離'); dead = np.isnan(ch)
    R = {'着率': np.where(dead, 1., (ch - 1) / np.maximum(n - 1, 1)), '1着': (ch == 1) * 1., '3着内': (ch <= 3) * 1., '着差': np.clip(num('差') / d * 1000, 0, 5)}
    for c in NEXT:
        if c in H: v = num(c); R['次・' + c] = np.where(nx >= 0, v[np.maximum(nx, 0)], np.nan)
    for c in COND:
        if c in H: R[c] = num(c)
    if '賞金' in R: R['賞金'] = np.log1p(np.maximum(R['賞金'], 0))
    pc = num('場c'); gc = num('馬場c'); return dict(R=pd.DataFrame(R).astype('float32'), prev=prev, B=dict(day=day.astype(np.int32), d=d, pc=np.nan_to_num(pc, nan=-1).astype(np.int16), gc=np.nan_to_num(gc, nan=-1).astype(np.int16), gi=np.nan_to_num(gc, nan=-1).astype(np.int16), w=num('負担重量'), z=R['賞金'].astype(np.float32) if '賞金' in R else np.zeros(len(o), np.float32)))


def rprep(sq, rows):
    """走りの数の直し方を、学ぶ行だけで決める"""
    D = sq['R'].iloc[rows]; return N1.prep_fit(D, list(D.columns))


def rapply(sq, P):
    """走りの数（直した物）と、無い印・馬場の印。sq['X'] があれば、0/1 の印としてそのまま足す"""
    A, M = N1.prep(sq['R'], P); M = M if sq.get('X') is None else np.hstack([M, sq['X']]); g = sq['B']['gc']; G = np.zeros((len(g), 4), np.uint8); k = np.flatnonzero((g >= 0) & (g < 4)); G[k, g[k]] = 1; return A.astype(np.float16), np.hstack([M, G])


def rel(B, i, j, xp=np):
    """今回（i）と前の走り（j、形は i＋走）の違い"""
    i = i[..., None]; f = lambda k: xp.nan_to_num(B[k][i].astype('float32') - B[k][j].astype('float32')); dd = f('day'); dx = f('d'); return xp.stack([xp.log1p(xp.maximum(dd, 0)) / 3 - 1, xp.clip(dx / 400, -3, 3), xp.clip(abs(dx) / 400, 0, 3), (B['pc'][i] == B['pc'][j]) * 1., (B['gi'][i] == B['gc'][j]) * 1., xp.clip(f('w') / 2, -3, 3), xp.clip(f('z'), -3, 3)] + ([(B['s'][i] == B['s'][j]) * 1.] if 's' in B else []), -1).astype('float32')


nrel = lambda B: 7 + ('s' in B)      # s＝芝・ダート（中央）


def fit(X, F, sq, seeds=(0, 1, 2), epochs=12, lr=3e-3, wd=1e-2, drop=.3, hid=(512, 256, 64), batch=256, wt=(1., .5, .25), ema=.999, rw=None, log=None, ents=(), pe=.1, lo=20, ewd=None, two=None, K=10, rh=(96, 64), rdrop=.1):
    """zen_nn3.fit と同じ作り（注意の層・着差の出口は無し）に、直近 K 走を読む部分を足す。rh：1走を読む2つの層の大きさ、rdrop：学ぶ時に、走りを丸ごと隠す割合"""
    import jax, jax.numpy as jnp
    gi = X['行'].to_numpy(np.int64); P = N1.prep_fit(X, F); A, M = N1.prep(X, P); V = N3.vocab(X, ents, lo); I = N3.ids(X, V); T, W = N1.races(X, max(len(wt), len(two or ()))); keep = (W == 1).any(1) & ((T >= 0).sum(1) >= 2); T, W = T[keep], W[keep]; rwr = np.ones(len(T), np.float32) if rw is None else np.asarray(rw, np.float32)[T[:, 0]]
    PR = rprep(sq, gi); RA, RM = rapply(sq, PR); prev = sq['prev'][:, :K]; BB = sq['B']; s = RA.shape[1] + RM.shape[1] + nrel(BB); d = A.shape[1]; ne = sum(N3.DIM[e] for e in ents); D = 2 * d + M.shape[1] + ne; h1, h2, h3 = hid; r1, r2 = rh; nh = 2 if two else 1; ewd = wd if ewd is None else ewd; cfg = dict(ents=list(ents), two=list(two) if two else None, K=K)

    def init(key):
        ks = iter(jax.random.split(key, 16 + len(ents))); de = lambda a, b, g=1.: (jax.random.normal(next(ks), (a, b)) * np.sqrt(2 / a) * g, jnp.zeros(b)); p = dict(l1=de(D, h1), r1=de(s, r1), r2=de(r1, r2), rk=de(r2, r2, .7), rq=de(h1, r2, .3), r0=(jnp.zeros((1, r2)), jnp.zeros(1)), l2=de(h1 + 3 * r2, h2), l3=de(3 * h2, h3), l4=de(h3, nh, .1))
        for e in ents: p[f'e_{e}'] = jax.random.normal(next(ks), (len(V[e]) + 1, N3.DIM[e])) * .05
        return p

    def net(p, a, m, ix, r, rk, mk, key=None):
        k = mk[..., None]; n = k.sum(1, keepdims=True); ks = iter(jax.random.split(key, 12)) if key is not None else None; dr = (lambda v, q=drop: v * jax.random.bernoulli(next(ks), 1 - q, v.shape) / (1 - q)) if key is not None else (lambda v, q=drop: v)
        x = [a, (a - (a * k).sum(1, keepdims=True) / n) * k, m]
        for j, e in enumerate(ents): i = ix[..., j]; i = jnp.where(jax.random.bernoulli(next(ks), pe, i.shape), 0, i) if key is not None else i; x.append(p[f'e_{e}'][i] * k)
        h0 = jax.nn.relu(jnp.concatenate(x, -1) @ p['l1'][0] + p['l1'][1])
        if key is not None: rk = rk * jax.random.bernoulli(next(ks), 1 - rdrop, rk.shape)
        e = dr(jax.nn.relu(r @ p['r1'][0] + p['r1'][1]), .1); e = jax.nn.relu(e @ p['r2'][0] + p['r2'][1]); ek = jnp.concatenate([e @ p['rk'][0] + p['rk'][1], jnp.broadcast_to(p['r0'][0], e.shape[:2] + (1, r2))], 2); q = h0 @ p['rq'][0] + p['rq'][1]; z = (ek * q[:, :, None]).sum(-1) / np.sqrt(r2); ok = jnp.concatenate([rk, jnp.ones(rk.shape[:2] + (1,))], 2); al = jax.nn.softmax(jnp.where(ok > 0, z, -1e9), -1)
        w = rk[..., None]; c = jnp.maximum(w.sum(2), 1); v = [(al[:, :, :-1, None] * e).sum(2), (e * w).sum(2) / c, jnp.where(w > 0, e, 0.).max(2)]; h = dr(jnp.concatenate([h0] + v, -1)); h = dr(jax.nn.relu(h @ p['l2'][0] + p['l2'][1]))
        mean = (h * k).sum(1, keepdims=True) / n; mx = jnp.where(k > 0, h, -1e9).max(1, keepdims=True); h = jnp.concatenate([h, jnp.broadcast_to(mean, h.shape), jnp.broadcast_to(mx, h.shape)], -1); h = dr(jax.nn.relu(h @ p['l3'][0] + p['l3'][1])); return h @ p['l4'][0] + p['l4'][1]

    def loss(p, a, m, ix, r, rk, mk, o, w, key):
        S = net(p, a, m, ix, r, rk, mk, key); L = 0.
        for j, ws in enumerate((wt, two) if two else (wt,)):
            s = S[..., j]; al = mk > 0
            for i, wk in enumerate(ws, 1): t = (o == i); z = jax.nn.logsumexp(jnp.where(al, s, -1e9), axis=1); L = L + wk * jnp.where(t.any(1), z - jnp.where(t, s, 0).sum(1), 0.) * w; al = al & ~t
        return L.sum() / w.sum()

    steps = epochs * (len(T) // batch); out = []; tm = jax.tree_util.tree_map

    @jax.jit
    def step(p, mu, nu, e, i, a, m, ix, r, rk, mk, o, w, key):
        v, g = jax.value_and_grad(loss)(p, a, m, ix, r, rk, mk, o, w, key); t = i + 1; l = lr * jnp.minimum(1., t / (.05 * steps + 1)) * .5 * (1 + jnp.cos(jnp.pi * jnp.minimum(1., t / steps)))
        mu = tm(lambda x, y: .9 * x + .1 * y, mu, g); nu = tm(lambda x, y: .999 * x + .001 * y * y, nu, g); p = {c: tm(lambda q, x, y, u=(ewd if c[:2] == 'e_' else wd): q - l * ((x / (1 - .9 ** t)) / (jnp.sqrt(y / (1 - .999 ** t)) + 1e-8) + (u * q if q.ndim == 2 else 0.)), p[c], mu[c], nu[c]) for c in p}
        d_ = jnp.minimum(ema, (1. + t) / (10. + t)); return p, mu, nu, tm(lambda x, y: d_ * x + (1 - d_) * y, e, p), v

    for sd in seeds:
        rng = np.random.default_rng(sd); key = jax.random.PRNGKey(sd); p = init(key); mu = tm(jnp.zeros_like, p); nu = mu; e = p; i = 0
        for ep in range(epochs):
            o = rng.permutation(len(T))
            for b in range(len(T) // batch):
                c = o[b * batch:(b + 1) * batch]; t = T[c]; mk = (t >= 0).astype(np.float32); r, rk = take(gi[t], mk, prev, RA, RM, BB); key, k = jax.random.split(key); p, mu, nu, e, v = step(p, mu, nu, e, i, A[t] * mk[..., None], M[t].astype(np.float32) * mk[..., None], I[t] * (t >= 0)[..., None], r, rk, mk, W[c], rwr[c], k); i += 1
        out.append(dict(P=P, V=V, PR=PR, cfg=cfg, p=tm(lambda x: np.asarray(x, np.float32), e)))
        if log: log('モデル NN4（過去の走りを読む）', '乱数', sd, 'レース', len(T), '材料', D, '1走の数', s, cfg['K'], '走')
    return out


def take(g, mk, prev, RA, RM, BB):
    """レースの馬（行番号 g、形 B×頭）の、前の走りの数（B×頭×K×種類）と、有り無し"""
    j = prev[g] * (mk[..., None] > 0) - (mk[..., None] == 0); ok = j >= 0; j0 = np.maximum(j, 0); return np.concatenate([RA[j0].astype(np.float32), RM[j0].astype(np.float32), rel(BB, g, j0)], -1) * ok[..., None], ok.astype(np.float32)


def score(md, X, A, M, I, T, sq, RA, RM):
    """numpy だけで点数を出す（X の行の順）"""
    p, c = md['p'], md['cfg']; nh = 2 if c.get('two') else 1; s = np.full((len(X), nh), np.nan); relu = lambda v: np.maximum(v, 0); f = lambda v, k: v @ p[k][0] + p[k][1]; gi = X['行'].to_numpy(np.int64); prev = sq['prev'][:, :c['K']]
    for b in range(0, len(T), 500):
        t = T[b:b + 500]; mk = (t >= 0).astype(np.float32); k = mk[..., None]; n = k.sum(1, keepdims=True); a = A[t] * k; x = [a, (a - a.sum(1, keepdims=True) / n) * k, M[t].astype(np.float32) * k] + [p[f'e_{e}'][I[t][..., j] * (t >= 0)] * k for j, e in enumerate(c['ents'])]; h0 = relu(f(np.concatenate(x, -1), 'l1')); r, rk = take(gi[t], mk, prev, RA, RM, sq['B'])
        e = relu(f(relu(f(r, 'r1')), 'r2')); ek = np.concatenate([f(e, 'rk'), np.broadcast_to(p['r0'][0], e.shape[:2] + (1, e.shape[-1]))], 2); z = (ek * f(h0, 'rq')[:, :, None]).sum(-1) / np.sqrt(e.shape[-1]); ok = np.concatenate([rk, np.ones(rk.shape[:2] + (1,), np.float32)], 2); z = np.where(ok > 0, z, -1e9); al = np.exp(z - z.max(-1, keepdims=True)); al = al / al.sum(-1, keepdims=True); w = rk[..., None]
        h = relu(f(np.concatenate([h0, (al[:, :, :-1, None] * e).sum(2), (e * w).sum(2) / np.maximum(w.sum(2), 1), np.where(w > 0, e, 0.).max(2)], -1), 'l2')); mean = (h * k).sum(1, keepdims=True) / n; mx = np.where(k > 0, h, -1e9).max(1, keepdims=True); v = f(relu(f(np.concatenate([h, np.broadcast_to(mean, h.shape), np.broadcast_to(mx, h.shape)], -1), 'l3')), 'l4')[..., :nh]; j = t >= 0; s[t[j]] = v[j]
    return s


def predict(ms, X, sq):
    import jsoft
    idx, g = jsoft._sorted(X); st, sz = jsoft.groups(g); Z = X.loc[idx]; A, M = N1.prep(Z, ms[0]['P']); I = N3.ids(Z, ms[0]['V']); T, _ = N1.races(Z); RA, RM = rapply(sq, ms[0]['PR']); S = [score(md, Z, A, M, I, T, sq, RA, RM) for md in ms]; p = np.mean([jsoft.softmax_masked(s[:, 0], np.ones(len(Z)), st, sz)[0] for s in S], axis=0); p = p / np.repeat(np.add.reduceat(p, st), sz)
    return tuple(pd.Series(v, index=idx).reindex(X.index).values for v in (p, jsoft.harville3(p, st, sz)))


def save(ms, path):
    """重み・材料の直し方（馬の材料 P と、走りの数 PR）・名前の番号を1つの npz に置く（見込みを出す時は numpy だけで読める。名前が入るので、置き場は非公開の方だけ）"""
    import json
    d = {}; ks = []; head = {}
    for t, P in (('P', ms[0]['P']), ('R', ms[0]['PR'])):
        d[f'{t}miss'] = P['miss']; head[t] = {'num': P['num'], 'cat': P['cat']}
        for i, (u, z) in enumerate(P['Q']): d[f'{t}u{i}'] = u; d[f'{t}z{i}'] = z
    for k, m in enumerate(ms):
        for n, v in m['p'].items():
            for j, x in enumerate(v if isinstance(v, (tuple, list)) else (v,)): d[f'a{len(ks)}'] = np.asarray(x, np.float32); ks.append([k, n, j if isinstance(v, (tuple, list)) else -1])
    d['meta'] = np.array(json.dumps({**head, '乱数': len(ms), 'cfg': ms[0]['cfg'], 'V': {e: list(v) for e, v in ms[0]['V'].items()}, '鍵': ks}, ensure_ascii=False)); np.savez_compressed(path, **d)


def load(path):
    import json
    d = np.load(path, allow_pickle=False); m = json.loads(str(d['meta'])); G = {t: dict(num=m[t]['num'], cat=m[t]['cat'], miss=d[f'{t}miss'], Q=[(d[f'{t}u{i}'], d[f'{t}z{i}']) for i in range(len(m[t]['num']))]) for t in 'PR'}; V = {e: {k: i + 1 for i, k in enumerate(v)} for e, v in m['V'].items()}; ps = [{} for _ in range(m['乱数'])]
    for i, (k, n, j) in enumerate(m['鍵']):
        if j < 0: ps[k][n] = d[f'a{i}']
        else: ps[k].setdefault(n, []).append(d[f'a{i}'])
    return [dict(P=G['P'], PR=G['R'], V=V, cfg=m['cfg'], p=p) for p in ps]
