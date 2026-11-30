# ZN6：地方の市場のずれの印（ZN1 の f）を強くした時（上位2%・1%）の、7番人気以下の複勝（検証計画 ZN6。決めごとは数える前に書いた：d2b43f7）
# zn3.py と同じデータ・同じ数え方。見る帯は 7番人気以下 × f の上位5%（くらべる相手）・上位2%（主に見る）・上位1%（数字だけ）だけ。
import glob, numpy as np, pandas as pd
rng = np.random.default_rng(1130)      # 乱数の種（日を単位の取り直し）
ST = '/home/claude/chiho-keiba'; K = ['競馬場', '競走年月日', 'レース番号']
Z = pd.concat([pd.read_csv(f, dtype={k: str for k in K}) for f in sorted(glob.glob(f'{ST}/data/exp/nk_z2_pred_*.csv.gz'))], ignore_index=True)
Z['馬番'] = pd.to_numeric(Z['馬番'], errors='coerce').astype('Int64'); Z['人気'] = pd.to_numeric(Z['人気'], errors='coerce')
Z = Z[Z['f'].notna() & Z['人気'].notna() & Z['馬番'].notna()]
q95, q98, q99 = Z['f'].quantile(0.95), Z['f'].quantile(0.98), Z['f'].quantile(0.99)
fuku, tan = {}, {}
for f in sorted(glob.glob(f'{ST}/data/race/202[1-6]*/*payback*.csv.gz')):
    P = pd.read_csv(f, dtype=str, keep_default_na=False)
    for _, r in P.iterrows():
        k = (r['競馬場'], r['競走年月日'], r['レース番号'])
        for i in (1, 2, 3):
            b = pd.to_numeric(r.get(f'複勝組番{i}', ''), errors='coerce'); y = pd.to_numeric(str(r.get(f'複勝払戻金{i}（円）', '')).replace(',', ''), errors='coerce')
            if b == b and y == y: fuku[k + (int(b),)] = float(y)
        b = pd.to_numeric(r.get('単勝組番', ''), errors='coerce'); y = pd.to_numeric(str(r.get('単勝払戻金（円）', '')).replace(',', ''), errors='coerce')
        if b == b and y == y: tan[k + (int(b),)] = float(y)
key = list(zip(Z['競馬場'], Z['競走年月日'], Z['レース番号'], Z['馬番'].astype(int)))
Z['複払'] = [fuku.get(k, 0.0) for k in key]; Z['単払'] = [tan.get(k, 0.0) for k in key]
has = set(k[:3] for k in fuku); Z = Z[[k[:3] in has for k in key]].copy()      # 払戻の表があるレースだけ
Z['期'] = np.where(Z['競走年月日'] <= '20231231', '2021〜23', '2024〜26')
base = Z[Z['人気'] >= 7]
print('頭', len(Z), 'レース', Z.groupby(K).ngroups, '／しきい 上位5%', round(float(q95), 3), '上位2%', round(float(q98), 3), '上位1%', round(float(q99), 3))
def boot_ci(S, col):
    d = S['競走年月日'].values; ds = np.sort(np.unique(d)); ix = np.searchsorted(ds, d); W = rng.poisson(1.0, (1000, len(ds)))
    r = (W @ np.bincount(ix, S[col].values, len(ds))) / (W @ np.bincount(ix, None, len(ds))); return np.percentile(r, [2.5, 97.5])
rows = []
for nm, thr in (('上位5%（くらべる相手）', q95), ('上位2%（主に見る）', q98), ('上位1%（数字だけ）', q99)):
    S = base[base['f'] >= thr]; out = [nm]
    for per in ('2021〜23', '2024〜26'):
        s = S[S['期'] == per]; b = base[base['期'] == per]
        out += [len(s), s['複払'].mean(), (s['複払'] > 0).mean() * 100, s['単払'].mean(), b['複払'].mean(), (b['複払'] > 0).mean() * 100]
    ci = boot_ci(S, '複払'); out += [len(S), S['複払'].mean()] + list(ci) + list(boot_ci(S, '単払')); rows.append(out)
T = pd.DataFrame(rows, columns=['帯', '頭1', '複回収1', '3着内率1', '単回収1', '全部の複回収1', '全部の3着内率1', '頭2', '複回収2', '3着内率2', '単回収2', '全部の複回収2', '全部の3着内率2', '頭', '複回収', '複の幅下', '複の幅上', '単の幅下', '単の幅上'])
pd.set_option('display.width', 250)
print(T.round(1).to_string(index=False))
m = T.iloc[1]
ok = m['複回収1'] >= 100 and m['複回収2'] >= 100 and m['複の幅下'] > 100
print('主に見る帯（7番人気以下×上位2%）：', '勝負になる帯' if ok else '勝負になる帯ではない', f"（{m['複回収1']:.1f}%・{m['複回収2']:.1f}%、合わせた95%幅 {m['複の幅下']:.1f}〜{m['複の幅上']:.1f}%）")
