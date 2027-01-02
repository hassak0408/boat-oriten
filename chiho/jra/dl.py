"""中央競馬の成績表（JRA公式サイトのPDF）を年ごとに落として読み、レースと馬の表（CSV、gzip）にして STORE/jra/data/年/ に置く。PDFそのものは残さない。
- 読み込みは10秒に1回まで。読み終わった日は index.json に記録し、次の回は飛ばす（その年の一覧のページだけは毎回読む）。
- 環境変数 LIMIT_MIN（分）を過ぎたら止めて、残りの数を出す（GITHUB_OUTPUT の left）。
- 2026年12月12日の分から、PDFの字の対応が壊れて、ふつうに読むとレースが0になる。そのときは字の形で読む（glyph.py。その日のレース結果のページ
  STORE/jra/ses/ と突き合わせるので、ped.py ses を先に動かす）。読めなかった日（レースが0）は済みにしない。
- 環境変数 STORE_BRANCH（置く枝。空なら main）・GAP_SEC（読み込みの間の秒。10より短くはしない）。昔の年（2015年まで）は枝 jra_old に置く（jra-dl-old.yml。毎朝の道具が取り出す分を増やさないため）
使い方：python chiho/jra/dl.py STORE 年 [年 ...]"""
import os, re, io, sys, csv, gzip, json, time, tempfile, subprocess, requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parse
BASE = 'https://www.jra.go.jp'
UA = 'Mozilla/5.0 (personal research; JRA race result PDFs, 1 request / 10s)'
GAP = max(10.0, float(os.environ.get('GAP_SEC') or 10)); BRANCH = os.environ.get('STORE_BRANCH') or 'main'
S = requests.Session(); S.headers.update({'User-Agent': UA, 'Accept-Language': 'ja'})
last = [0.0]
RC = ['年月日', '場', '回', '日目', 'R', 'レース名', '芝ダ', 'コース', '距離', '天候', '馬場', '条件', '年齢', '重量', '牝限', '格', '発走', '頭数', '上り3F', '賞金',
      '角', '払戻', '見出し', '注記', 'ラップ']
HC = ['年月日', '場', 'R', '行', '枠', '馬番', '馬名', '性', '齢', '毛色', '斤量', '騎手', '減量', '馬主', '調教師', '産地', '生産', 'ブリンカー', '馬体重', '増減',
      'タイム', '着差', '単勝オッズ', '人気', '状態', '着順']
GIT_ID = ['-c', 'user.name=github-actions[bot]', '-c', 'user.email=41898282+github-actions[bot]@users.noreply.github.com']


def get(url):
    for k in range(3):
        w = last[0] + GAP - time.time()
        if w > 0: time.sleep(w)
        last[0] = time.time()
        try:
            r = S.get(url, timeout=120)
            if r.status_code in (429, 500, 502, 503, 504): time.sleep(60 * (k + 1)); continue
            return r
        except requests.RequestException as e:
            print('通信エラー', type(e).__name__, flush=True); time.sleep(60)
    return None


def save(store, msg):
    def run(*a): return subprocess.run(['git', '-C', store] + GIT_ID + list(a), capture_output=True, text=True)
    run('add', 'jra')
    if run('diff', '--cached', '--quiet').returncode == 0: return
    run('commit', '-q', '-m', msg)
    for _ in range(5):
        if run('push', '-q', 'origin', f'HEAD:{BRANCH}').returncode == 0: print('保存した', flush=True); return
        run('fetch', '-q', '--depth', '20', 'origin', BRANCH); r = run('rebase', '-q', 'FETCH_HEAD')
        if r.returncode != 0: run('rebase', '--abort')
        time.sleep(5)
    print('保存できなかった', flush=True)


def write(path, head, rows):
    with gzip.open(path, 'wt', encoding='utf-8', newline='') as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)


STORE = ['']


def main():
    store = sys.argv[1]; years = sys.argv[2:]; STORE[0] = store
    limit = float(os.environ.get('LIMIT_MIN', '320')) * 60; mx = int(os.environ.get('MAX_FILES', '0') or 0)
    t0 = time.time(); last_save = time.time(); left = 0; n_done = 0
    for y in years:
        out = f'{store}/jra/data/{y}'; os.makedirs(out, exist_ok=True)
        ip = f'{out}/index.json'; idx = json.load(open(ip, encoding='utf-8')) if os.path.exists(ip) else {}
        r = get(f'{BASE}/datafile/seiseki/report/{y}.html')
        if r is None or r.status_code != 200: print(y, '一覧を読めない', getattr(r, 'status_code', None), flush=True); continue      # 年の初めは、その年の最初の成績が出るまで一覧のページが無い（404）。残りに数えると、次の回を動かし続けてしまう（2027-01-02 に見つけた）。次の朝の回で読む
        r.encoding = r.apparent_encoding or 'utf-8'
        names = sorted(set(re.findall(r'(%s-\d+[a-z]+\d+)\.pdf' % y, r.text)))
        redo = os.environ.get('REDO', '')      # 1：合わないレースがあった日を読み直す。all：いちばん新しい欄（今は「ラップ」）の無い日（前の読み取りの日）を読み直す

        def has_new(n):
            p = f'{out}/{n}_races.csv.gz'
            if not os.path.exists(p): return False
            with gzip.open(p, 'rt', encoding='utf-8') as fh: return RC[-1] in next(csv.reader([fh.readline()]))

        def mixed(n):      # 着順のある馬の騎手名に数字が混ざっている日（いちばん下の馬に払戻の字が混ざった読み違い。2026年12月）
            p = f'{out}/{n}_horses.csv.gz'
            if not os.path.exists(p): return False
            with gzip.open(p, 'rt', encoding='utf-8') as fh: return any(x['着順'] and re.search(r'[0-9]', x['騎手']) for x in csv.DictReader(fh))
        done = lambda n: ((idx.get(n, {}).get('済') and idx[n].get('レース', 1) > 0) or idx.get(n, {}).get('試した', 0) >= 5) and (redo != 'all' or has_new(n)) and not (redo == '1' and idx[n].get('合わないレース')) \
            and not (redo == 'lap' and idx[n].get('ラップが合わない')) and not (redo == 'maze' and mixed(n))      # lap：ラップの数が距離と合わないレースがあった日を読み直す。レースが0の日（読み取れなかった日）は済みにしない
        print(y, 'PDFの数', len(names), 'うち済み', sum(1 for n in names if done(n)), flush=True)
        for name in names:
            if done(name): continue
            if time.time() - t0 > limit or (mx and n_done >= mx): left += 1; continue
            p = get(f'{BASE}/datafile/seiseki/report/{y}/{name}.pdf')
            rec = {'済': False}
            if p is None or p.status_code != 200 or p.content[:4] != b'%PDF':
                rec['エラー'] = f'読めない {getattr(p, "status_code", None)}'; idx[name] = rec; continue
            k0 = idx.get(name, {}).get('試した', 0)
            idx[name] = process(name, p.content, out)
            if not idx[name]['済']:
                idx[name]['試した'] = k0 + 1; continue      # 読めない日は5回までやり直す
            n_done += 1
            json.dump(idx, open(ip, 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
            if time.time() - last_save > 1800: save(store, f'中央競馬の成績表（途中） {y}'); last_save = time.time()
        json.dump(idx, open(ip, 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    save(store, '中央競馬の成績表 ' + ' '.join(years))
    print('残り', left, flush=True)
    if os.environ.get('GITHUB_OUTPUT'):
        open(os.environ['GITHUB_OUTPUT'], 'a').write(f'left={left}\n')


def process(name, content, out):
    """1日分のPDFを読んで、レースと馬の表を書く。index.json に入れる記録を返す"""
    d = tempfile.mkdtemp(); path = os.path.join(d, name + '.pdf')
    try:
        open(path, 'wb').write(content)
        rs = parse.parse_pdf(path); shp = None
        if not rs and STORE[0]:      # 字の対応が壊れたPDF：字の形で読む
            try:
                import glyph
                rs, shp = glyph.parse_pdf(path, STORE[0], name)
            except Exception as e:
                shp = {'エラー': repr(e)[:200]}
            print(name, '形で読む', json.dumps(shp, ensure_ascii=False), flush=True)
        if STORE[0]:      # 読めなかったPDFは、手元で直すために私的な置き場に残す（読めたら消す）
            fp = os.path.join(STORE[0], 'jra', 'pdf_fail', name + '.pdf')
            if not rs: os.makedirs(os.path.dirname(fp), exist_ok=True); open(fp, 'wb').write(content)
            elif os.path.exists(fp): os.remove(fp)
    except Exception as e:
        return {'済': False, 'エラー': repr(e)[:200]}
    finally:
        try: os.remove(path); os.rmdir(d)
        except OSError: pass
    rows_r, rows_h, bad, lapbad = [], [], [], []
    for x in rs:
        rows_r.append([x.get(c) if c not in ('角', '払戻', 'ラップ') else json.dumps(x.get(c), ensure_ascii=False) for c in RC])
        for h in x['馬']:
            rows_h.append([x['年月日'], x['場'], x['R']] + [h.get(c) for c in HC[3:]])
        n_ok = len([h for h in x['馬'] if h['状態'] not in ('出走取消', '取消', '競走除外', '除外')])
        if x['頭数'] != n_ok or '読めない' in x['払戻'] or not x['払戻']: bad.append(x['R'])
        if x.get('芝ダ') in ('芝', 'ダート') and x.get('距離') and len(x.get('ラップ') or []) != -(-int(x['距離']) // 200): lapbad.append(x['R'])
    write(f'{out}/{name}_races.csv.gz', RC, rows_r); write(f'{out}/{name}_horses.csv.gz', HC, rows_h)
    print(name, 'レース', len(rs), '頭', len(rows_h), '合わない', bad, 'ラップが合わない', lapbad, flush=True)
    if not rs: return {'済': False, 'エラー': 'レースを1つも読めない（PDFの形が変わった？）', 'バイト': len(content), **({'形で読んだ': shp} if shp else {})}
    if shp: return {'済': True, '形で読んだ': shp, 'レース': len(rs), '頭': len(rows_h), '合わないレース': bad, 'ラップが合わない': lapbad, 'バイト': len(content)}
    return {'済': True, 'レース': len(rs), '頭': len(rows_h), '合わないレース': bad, 'ラップが合わない': lapbad, 'バイト': len(content)}


if __name__ == '__main__':
    main()
