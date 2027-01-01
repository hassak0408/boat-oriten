"""data/race/YYYYMM/ の3つのCSV（レース一覧・払戻・出馬表）を読んで、1つの表にまとめる。
データの置き場所は環境変数 CHIHO_DATA（非公開のリポジトリ chiho-keiba の data）。無ければ chiho/data。"""
import glob, gzip, os, pandas as pd

D = os.environ.get('CHIHO_DATA') or os.path.join(os.path.dirname(__file__), '..', 'data')   # データは非公開のリポジトリ（chiho-keiba の data）

def _read(kind, pat):
    fs = sorted(glob.glob(f'{D}/{kind}/*/*{pat}*.csv.gz'))
    if not fs: return pd.DataFrame()
    xs = [pd.read_csv(f, dtype=str, keep_default_na=False) for f in fs]
    xs = [x for x in xs if len(x)] or xs[:1]      # 0行の表（月の最初の日の、まだ結果の無い月など）はつながない。つなぐと新しい pandas では差・指数の列が数でなくなる（2027-01-01 の朝、外の場の一覧ができなかった）
    return pd.concat(xs, ignore_index=True)

def races():
    r = _read('race', 'racelist')
    r['頭数'] = pd.to_numeric(r['頭数'], errors='coerce')
    return r.drop_duplicates(['競馬場', '競走年月日', 'レース番号'])

def payback():
    return _read('race', 'payback')

def horses():
    h = _read('race', 'horselist')
    for c in ['馬番', '枠番', '着順', '人気', '齢', '負担重量', '馬体重']:
        h[c] = pd.to_numeric(h[c], errors='coerce')
    return h

def odds():
    o = _read('odds', 'odds')
    for c in ['オッズ', 'オッズ（最大）', '人気']:
        o[c] = pd.to_numeric(o[c], errors='coerce')
    return o
