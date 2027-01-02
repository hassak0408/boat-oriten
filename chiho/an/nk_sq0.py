"""地方：SQ1 の下ごしらえ（検証計画 SQ1）。過去の走りを1つずつ読む NN（zen_nn4.py）を、2012〜2019年（14場。2016年までは枝 old の昔の分）で学んで2020年を予想し、作りを選ぶ。2021年からは使わない。材料・名前・乱数（0の1つ）は nk_nn31.py の「名前・引き戻し1」と同じ。
見込みを STORE/data/exp/nk_sq0_pred_組.csv.gz に置く（くらべるのは chiho/work/sq0_eval.py）。使い方：python chiho/an/nk_sq0.py STORE 組の番号（chiho-exp で並べて動かす）"""
import glob, os, sys, subprocess, tempfile, time
import numpy as np, pandas as pd
try: import jax      # noqa: F401
except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax'], check=True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'jra'))
import zen, zen_feat as ZF, zen_nn3 as N3, zen_nn4 as N4
B = dict(N4.BEST); SETS = {1: {'走10': B, '走5': {**B, 'K': 5}}, 2: {'走10・大きい': {**B, 'rh': (192, 128)}, '走10・隠す3割': {**B, 'rdrop': .3}}, 3: {'走20': {**B, 'K': 20}, '走10・8回': {**B, 'epochs': 8}}}


def horse_ids(H, roots):
    """月ごとの出馬表から、馬の番号（馬名＋生年月日。分からない行は -1）を H の行の順で返す"""
    K = ['競馬場', '競走年月日', 'レース番号']; it = lambda v: pd.to_numeric(v, errors='coerce').fillna(-1).astype(int).astype(str); key = lambda X: X[K[0]].astype(str).str.strip() + '|' + X[K[1]].astype(str) + '|' + it(X[K[2]]) + '|' + it(X['馬番']); o = []
    for r in roots:
        for f in sorted(glob.glob(f'{r}/race/2*/*horselist*.csv.gz')):
            X = pd.read_csv(f, dtype=str, keep_default_na=False, usecols=K + ['馬番', '馬名', '生年月日'])
            if len(X): o.append(pd.Series((X['馬名'] + X['生年月日']).values, index=key(X)))
    L = pd.concat(o); L = L[~L.index.duplicated(keep='last')]; return pd.factorize(L.reindex(key(H).values).values)[0]


if __name__ == '__main__':
    store, k = sys.argv[1], int(sys.argv[2]); t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}秒]', *a, flush=True); old = os.environ.get('CHIHO_OLD') or '/tmp/old'
    if not os.path.exists(f'{old}/race'): zen.fetch(store, old, 'old')
    H, F, codes, CATS = ZF.build_all(store, tempfile.mkdtemp(), log=log, last='20201231', old=old); F = F['順']; H = H[(H['年'] <= 2020)].reset_index(drop=True); roots = [old, f'{store}/data_all']; log('年', sorted(H['年'].unique().tolist()), '頭', len(H), '名前の付かない行', N3.add_names(H, roots)); h = horse_ids(H, roots); log('馬の分からない行', round(float((h < 0).mean()), 5)); sq = N4.runs(H, h, max(c['K'] for c in SETS[k].values())); H['行'] = np.arange(len(H)); log('前の走りの数の平均', round(float((sq['prev'] >= 0).sum(1).mean()), 2), '1走の数', sq['R'].shape[1])
    tr, te = H[(H['年'] >= 2012) & (H['年'] < 2020)].reset_index(drop=True), H[H['年'] == 2020].copy(); del H; o = te[['まとまり'] + ZF.KEY + ['馬番', 'n', '勝', '3着内', '着']].copy()
    te['馬場c'] = float(codes['馬場c']['良']); te['天候c'] = float(codes['天候c']['晴']); te['同馬場走'] = te['良走'].astype('float32'); te['同馬場着率'] = te['良着率'].astype('float32'); FE = [c for c in F if tr[c].nunique(dropna=True) >= 2]; w = te['勝'].values == 1; os.makedirs(f'{store}/data/exp', exist_ok=True); log('学ぶ頭', len(tr), '予想する頭', len(te), '材料', len(FE))
    sq['B']['gi'][te['行'].values] = codes['馬場c']['良']      # 予想する行の今回の馬場は「良」とみなす（朝の一覧と同じ）。前の走りの馬場はそのまま
    for nm, c in SETS[k].items():
        o[f'p1_{nm}'], o[f'p3_{nm}'] = N4.predict(N4.fit(tr, FE, sq, seeds=(0,), log=log, **c), te, sq); log(nm, 'NNだけの1着の当て分け', round(float(-np.log(np.clip(o[f'p1_{nm}'].values[w], 1e-9, 1)).mean()), 4)); o.to_csv(f'{store}/data/exp/nk_sq0_pred_{k}.csv.gz', index=False, float_format='%.6g')
    log('できた', len(o))
