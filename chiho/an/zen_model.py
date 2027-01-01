"""地方の全部の場で学ぶモデル（検証計画 LD2）：3着内を直接学ぶモデルと、着差を学ぶモデル（LightGBM。葉63・葉の最小200・学びの速さ0.05・L2 1、レースの1割で早く止める、乱数3つの平均）。
順を学ぶモデルは jra/jsoft.py をそのまま使う。"""
import os, numpy as np, pandas as pd
P = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, lambda_l2=1.0, max_bin=255, verbose=-1, feature_pre_filter=False)


def margin(X):
    """着差（勝ち馬との差の秒、1000mあたり、0〜5で切る）"""
    return (pd.to_numeric(X['差'], errors='coerce') / pd.to_numeric(X['距離'], errors='coerce') * 1000).clip(0, 5)


def fit(X, F, cat, kind, seeds=(0, 1, 2), log=None):
    import lightgbm as lgb
    y = X['3着内'].astype(float) if kind == '3着内' else margin(X); ok = y.notna().values; Z = X.loc[ok, F]; y = y[ok].values
    g = X.loc[ok].groupby(['年月日', '場', 'R'], sort=False).ngroup().values; out = []
    obj = dict(objective='binary', metric='binary_logloss') if kind == '3着内' else dict(objective='regression', metric='l2')
    for sd in seeds:
        va = (np.random.default_rng(sd).random(g.max() + 1) < 0.1)[g]; ds = lambda m: lgb.Dataset(Z[m], label=y[m], categorical_feature=[c for c in cat if c in F])
        d = ds(~va); b = lgb.train(dict(P, seed=sd, num_threads=os.cpu_count() or 4, **obj), d, num_boost_round=2000, valid_sets=[lgb.Dataset(Z[va], label=y[va], reference=d, categorical_feature=[c for c in cat if c in F])], callbacks=[lgb.early_stopping(30, verbose=False)])
        out.append(b)
        if log: log('モデル', kind, '乱数', sd, '回数', b.best_iteration)
    return out


def predict(ms, X, F): return np.mean([b.predict(X[F], num_iteration=b.best_iteration) for b in ms], axis=0)
