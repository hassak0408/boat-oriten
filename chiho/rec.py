"""地方競馬の毎日の記録（盛岡・水沢・園田・姫路・笠松）。データは STORE（非公開のリポジトリ）にだけ置く。
- 当日のレース情報（レース一覧・出馬表・払戻）を30分ごとに読み、対象の場の分を STORE/data/daily/YYYYMMDD/ に置く。
  その日最初に読んだ分（朝の出馬表）は race_*_am.csv.gz として残し、あとは race_*.csv.gz を上書きする（最後の回が結果入り）。
- 当日のオッズ（中間オッズ）は、発走の16分前〜1分後のレースがある時だけ5分ごとに読み、そのレースの分だけを
  ファイルの作成時刻・発走まで分つきで odds_snap.csv.gz に足していく。
  残す賭式は 単勝・複勝・枠複・馬複・馬単・ワイド・3連複（3連単は量が多いので残さない）。
- 2026-11-28 から、5場の外の場（ばんえいを除く）の中間オッズも、同じ読み込み（全部の場が1つのファイルに入っている）から、
  発走の16分前〜1分後の分だけ odds_snap_other.csv.gz に足す（はっさくさんの「頼む」。研究の記録だけで、読み込みの回数は増えない）。
  レース情報のファイル（race_*.csv.gz）は今までどおり5場の分だけ。外の場の発走予定はレース一覧の全部の行から作る。
- サイトへの読み込みは、どれも2分以上あける（説明書の目安：当日ファイルは約2分に1回まで）。
- 30分ごとと最後に STORE へ保存する。最終レースの20分後に結果入りのレース情報を読んで終わる。
- 2026-11-29 から、外の場の出馬表も race_horselist_other.csv.gz に置く（取消を外すため。同じ読み込みの中にある）。
使い方：python chiho/rec.py STORE 最大の分 [--once | --other-hl]
  --other-hl：全部の場（ばんえいを除く）の出馬表だけを1回読んで STORE/data/daily/日付/race_horselist_now.csv.gz に置いて保存する（取消を見るため。記録の回のファイルには触らない）
  --once：1回だけ両方を読み、STORE/data/daily_test/ に置いて保存する（試し用。オッズは全レースの分）"""
import os, io, sys, csv, gzip, json, time, zipfile, subprocess, datetime as dt, re
import requests

BASE = 'https://www.keiba.go.jp/KeibaWeb/DataDownload/'
TRACKS = ['盛岡', '水沢', '園田', '姫路', '笠松']
EXCLUDE_OTHER = ('帯広',)     # ばんえいは別の競技なので、外の場のオッズにも残さない
SCHED_OTHER = {}              # 5場の外の場の今日の発走予定 {(場, 日付, R): 時刻}
KEEP_BETS = ('単勝', '複勝', '枠複', '馬複', '馬単', 'ワイド', '３連複', '3連複')
UA = 'Mozilla/5.0 (personal research; daily files, odds every 5 min only around post time, race info every 30 min)'
JST = dt.timezone(dt.timedelta(hours=9))
END = os.environ.get('END', '21:40')          # この時刻を過ぎたら終わる
ODDS_EVERY, RACE_EVERY, SAVE_EVERY, MIN_GAP, RETRY = 300, 1800, 1800, 120, 600
WIN_BEFORE, WIN_AFTER, AFTER_LAST = 16, 1, 20  # オッズを残す範囲（発走の何分前〜何分後）、最終レースの何分後に終わるか

S = requests.Session(); S.headers.update({'User-Agent': UA, 'Accept-Language': 'ja'})
last_req = [0.0]


def now():
    return dt.datetime.now(JST)


def get(url):
    w = last_req[0] + MIN_GAP - time.time()
    if w > 0: time.sleep(w)
    last_req[0] = time.time()
    try:
        r = S.get(url, timeout=120)
    except requests.RequestException as e:
        print('通信エラー', type(e).__name__, flush=True); return None, None
    if r.status_code != 200 or not r.content.startswith(b'PK'):
        print('読めなかった', r.status_code, r.content[:120], flush=True); return None, None
    m = re.search(r'_(\d{9,11})_', r.headers.get('Content-Disposition', ''))
    ts = dt.datetime.fromtimestamp(int(m.group(1)), JST) if m else now()
    return zipfile.ZipFile(io.BytesIO(r.content)), ts


def read_csvs(zf):
    out = []
    for name in zf.namelist():
        if not name.lower().endswith('.csv'): continue
        b = zf.read(name)
        for enc in ('utf-8-sig', 'cp932'):
            try: text = b.decode(enc); break
            except UnicodeDecodeError: continue
        else:
            text = b.decode('cp932', 'replace')
        rows = list(csv.reader(io.StringIO(text)))
        if rows: out.append((os.path.basename(name), rows))
    return out


def kind_of(name, head):
    h = set(head)
    if '発走時刻' in h: return 'racelist'
    if '単勝組番' in h or any('払戻' in c for c in head): return 'payback'
    if '馬名' in h: return 'horselist'
    if '賭式' in h: return 'odds'
    return re.sub(r'[^0-9A-Za-z]+', '_', name).strip('_') or 'other'


def keep_tracks(rows):
    head, body = rows[0], rows[1:]
    i = head.index('競馬場') if '競馬場' in head else None
    return head, [x for x in body if i is None or (len(x) > i and any(t in x[i] for t in TRACKS))]


def write_gz(path, head, body):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, 'wt', encoding='utf-8', newline='') as f:
        w = csv.writer(f); w.writerow(head); w.writerows(body)


def write_other_hl(day_dir, rows, fname='race_horselist_other.csv.gz', five=False):
    """5場の外の場（ばんえいを除く）の出馬表も置く（同じ読み込みの中にある。読み込みの回数は増えない）。
    取消の馬は、馬体重が出たとき「－」になる（発走の50分前ごろ）。ページから取消の馬を外すのに使う（2026-11-29 の「高知とか馬違うくね?」から）。"""
    if not rows or '競馬場' not in rows[0]: return 0
    i = rows[0].index('競馬場')
    oth = [x for x in rows[1:] if len(x) > i and (five or not any(t in x[i] for t in TRACKS)) and not any(e in x[i] for e in EXCLUDE_OTHER)]
    write_gz(f'{day_dir}/{fname}', rows[0], oth); return len(oth)


def fetch_race(day_dir, day):
    """当日のレース情報を読んで置く。発走予定 {(場, 日付, R): 時刻}（今日の分）を返す。読めなければ None。"""
    zf, ts = get(BASE + 'RaceDataDownload?type=daily')
    if zf is None: return None
    sched, info = {}, {}
    files = read_csvs(zf)
    # 朝早いと、まだ前の日の分が置かれていることがある。どの場にも今日の日付のレースが無ければ「まだ」として何も置かず、あとでもう一度読む
    fresh = None
    for name, rows in files:
        if rows and '発走時刻' in rows[0] and '競走年月日' in rows[0]:
            i = rows[0].index('競走年月日'); fresh = any(len(x) > i and x[i] == day for x in rows[1:])
    if fresh is False:
        print(now().strftime('%H:%M'), 'レース情報がまだ今日の分でない（あとでもう一度）', flush=True); return None
    for name, rows in files:
        head, body = keep_tracks(rows)
        kind = kind_of(name, head)
        info[kind] = {'元の名前': name, '行': len(body), '全体の行': len(rows) - 1}
        if kind == 'racelist' and '競馬場' in rows[0]:   # どの場の分が入っていたか（対象の場の名前の書き方の確かめ）
            ic = rows[0].index('競馬場'); cnt = {}
            for x in rows[1:]:
                if len(x) > ic: cnt[x[ic]] = cnt.get(x[ic], 0) + 1
            info[kind]['場ごとのレース'] = cnt
        write_gz(f'{day_dir}/race_{kind}.csv.gz', head, body)
        if kind == 'horselist': write_other_hl(day_dir, rows)
        if not os.path.exists(f'{day_dir}/race_{kind}_am.csv.gz'):
            write_gz(f'{day_dir}/race_{kind}_am.csv.gz', head, body)
        if kind == 'racelist' and '競馬場' in rows[0]:
            h0 = rows[0]; jh, jr, jt, jd = h0.index('競馬場'), h0.index('レース番号'), h0.index('発走時刻'), h0.index('競走年月日')
            SCHED_OTHER.clear()
            for x in rows[1:]:
                try:
                    if x[jd] != day or any(t in x[jh] for t in TRACKS) or any(e in x[jh] for e in EXCLUDE_OTHER): continue
                    hhmm = int(re.sub(r'\D', '', x[jt])); d = dt.datetime.strptime(x[jd], '%Y%m%d').replace(tzinfo=JST)
                    SCHED_OTHER[(x[jh], x[jd], x[jr])] = d.replace(hour=hhmm // 100, minute=hhmm % 100)
                except (ValueError, IndexError):
                    pass
        if kind == 'racelist':
            ih, ir, it, idt = head.index('競馬場'), head.index('レース番号'), head.index('発走時刻'), head.index('競走年月日')
            for x in body:
                try:
                    if x[idt] != day: continue
                    hhmm = int(re.sub(r'\D', '', x[it])); d = dt.datetime.strptime(x[idt], '%Y%m%d').replace(tzinfo=JST)
                    sched[(x[ih], x[idt], x[ir])] = d.replace(hour=hhmm // 100, minute=hhmm % 100)
                except (ValueError, IndexError):
                    pass
    meta = {'取得': ts.isoformat(), '読んだ時刻': now().isoformat(), '今日のレース': len(sched), '外の場の今日のレース': len(SCHED_OTHER), 'ファイル': info}
    json.dump(meta, open(f'{day_dir}/race_meta.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(now().strftime('%H:%M'), 'レース情報', ts.strftime('%H:%M:%S'), '今日のレース', len(sched), '外の場', len(SCHED_OTHER),
          {k: v['行'] for k, v in info.items()}, flush=True)
    return sched


def fetch_odds(day_dir, sched, force=False):
    """発走の16分前〜1分後のレースがあれば中間オッズを読み、その分を足す。読み込みをしたら True。"""
    t = now()
    active = {k for k, post in sched.items() if -WIN_AFTER <= (post - t).total_seconds() / 60 <= WIN_BEFORE}
    active_o = {k for k, post in SCHED_OTHER.items() if -WIN_AFTER <= (post - t).total_seconds() / 60 <= WIN_BEFORE}
    if not active and not active_o and not force: return False
    zf, ts = get(BASE + 'OddsDataDownload?type=daily')
    if zf is None: return True
    n, seen, n_o = 0, {}, 0
    for name, rows in read_csvs(zf):
        if rows and '賭式' in rows[0] and '競馬場' in rows[0] and (active_o or force):     # 5場の外の場の分（研究の記録）
            h0 = rows[0]; jh, jr, jd, jb = h0.index('競馬場'), h0.index('レース番号'), h0.index('競走年月日'), h0.index('賭式')
            po = f'{day_dir}/odds_snap_other.csv.gz'; new_o = not os.path.exists(po)
            with gzip.open(po, 'at', encoding='utf-8', newline='') as f:
                w = csv.writer(f)
                if new_o: w.writerow(['取得', '発走まで分'] + h0)
                for x in rows[1:]:
                    if len(x) <= max(jh, jr, jd, jb): continue
                    k = (x[jh], x[jd], x[jr])
                    if any(tt in x[jh] for tt in TRACKS) or any(e in x[jh] for e in EXCLUDE_OTHER): continue
                    if not force and k not in active_o: continue
                    if not any(b == x[jb].strip() for b in KEEP_BETS): continue
                    post = SCHED_OTHER.get(k)
                    w.writerow([ts.strftime('%Y-%m-%d %H:%M:%S'), round((post - ts).total_seconds() / 60, 1) if post else ''] + x); n_o += 1
        head, body = keep_tracks(rows)
        if '賭式' not in head:
            print('オッズの見出しが違う', name, head[:12], flush=True); continue
        ih, ir, idt, ib = head.index('競馬場'), head.index('レース番号'), head.index('競走年月日'), head.index('賭式')
        path = f'{day_dir}/odds_snap.csv.gz'
        if os.path.exists(path):
            with gzip.open(path, 'rt', encoding='utf-8') as f:
                old = next(csv.reader(f), None)
            if old and old[2:] != head:          # 見出しが前と違えば別のファイルにする
                path = f'{day_dir}/odds_snap_{len(head)}.csv.gz'
        new = not os.path.exists(path)
        with gzip.open(path, 'at', encoding='utf-8', newline='') as f:
            w = csv.writer(f)
            if new: w.writerow(['取得', '発走まで分'] + head)
            for x in body:
                k = (x[ih], x[idt], x[ir])
                if not force and k not in active: continue
                if not any(b == x[ib].strip() for b in KEEP_BETS): continue
                post = sched.get(k)
                mins = round((post - ts).total_seconds() / 60, 1) if post else ''
                w.writerow([ts.strftime('%Y-%m-%d %H:%M:%S'), mins] + x); n += 1
                seen[x[ib]] = seen.get(x[ib], 0) + 1
    print(now().strftime('%H:%M'), 'オッズ', ts.strftime('%H:%M:%S'), '対象のレース', len(active), '行', n, seen, '／外の場のレース', len(active_o), '行', n_o, flush=True)
    return True


GIT_ID = ['-c', 'user.name=github-actions[bot]', '-c', 'user.email=41898282+github-actions[bot]@users.noreply.github.com']


def save(store, rel, msg):
    # 名前の設定は commit だけでなく rebase にも要る（2026-10-25：無かったため、ほかの仕組みが先に保存すると rebase が失敗し、10時すぎから保存できなかった）
    def run(*a): return subprocess.run(['git', '-C', store] + GIT_ID + list(a), capture_output=True, text=True)
    if not os.path.exists(f'{store}/{rel}'): return True
    run('add', rel)
    if run('diff', '--cached', '--quiet').returncode == 0: return True
    run('commit', '-q', '-m', msg)
    for _ in range(5):
        r = run('push', '-q', 'origin', 'HEAD:main')
        if r.returncode == 0:
            print(now().strftime('%H:%M'), '保存した', flush=True); return True
        print('push できなかった', r.stderr[-300:], flush=True)
        run('fetch', '-q', '--depth', '20', 'origin', 'main'); r = run('rebase', '-q', 'origin/main')
        if r.returncode != 0:
            print('rebase できなかった', r.stderr[-300:], flush=True); run('rebase', '--abort')
        time.sleep(5)
    print('保存できなかった', flush=True); return False


def output(**kv):
    print(' '.join(f'{k}={v}' for k, v in kv.items()), flush=True)
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'], 'a') as f:
            for k, v in kv.items(): f.write(f'{k}={v}\n')


def start_pick(day):
    """朝の出馬表を置いたら、来そうな馬の一覧（chiho-pick）をすぐ動かす（定時は何時間も遅れることがあるので、待たない）。GitHub の中で動いているときだけ。"""
    if not (os.environ.get('GH_TOKEN') and os.environ.get('GH_REPO')): return
    try:
        import subprocess
        r = subprocess.run(['gh', 'workflow', 'run', 'chiho-pick.yml', '-R', os.environ['GH_REPO'], '-f', f'day={day}'], capture_output=True, text=True, timeout=60)
        print('一覧作りを動かした' if r.returncode == 0 else '一覧作りを動かせなかった ' + r.stderr[:200], flush=True)
    except Exception as e:      # 記録は止めない
        print('一覧作りを動かせなかった', e, flush=True)


def main():
    store, minutes = sys.argv[1], float(sys.argv[2]); once = '--once' in sys.argv
    t0 = time.time(); day = now().strftime('%Y%m%d')
    rel = f'data/daily_test/{day}_{now():%H%M}' if once else f'data/daily/{day}'
    day_dir = f'{store}/{rel}'; os.makedirs(day_dir, exist_ok=True)
    if '--other-hl' in sys.argv:      # 全部の場（ばんえいを除く）の出馬表だけを1回読んで race_horselist_now.csv.gz に置く。
        # 記録の回（chiho-rec）が書くファイルとは名前を分けてある（同じファイルを両方が書くと、あとの保存の rebase がぶつかって止まる）
        zf, ts = get(BASE + 'RaceDataDownload?type=daily'); n = 0
        if zf is not None:
            for name, rows in read_csvs(zf):
                if rows and kind_of(name, rows[0]) == 'horselist': n = write_other_hl(day_dir, rows, 'race_horselist_now.csv.gz', five=True)
            print(now().strftime('%H:%M'), '出馬表（今）', ts.strftime('%H:%M:%S'), '行', n, flush=True)
            if n: save(store, f'{rel}/race_horselist_now.csv.gz', f'出馬表（今） {day}（{ts:%H:%M}）')
        output(left=0, ymd=day); return
    if once:
        sched = fetch_race(day_dir, day)
        fetch_odds(day_dir, sched or {}, force=True)
        save(store, rel, f'毎日の記録の試し {day}')
        output(left=0, ymd=day); return
    eh, em = map(int, END.split(':')); end = now().replace(hour=eh, minute=em, second=0, microsecond=0)
    sched, last_race, last_odds, last_save, finished = None, -1e9, -1e9, time.time(), False
    had_am = os.path.exists(f'{day_dir}/race_horselist_am.csv.gz')
    while time.time() - t0 < minutes * 60 and now() < end:
        if sched is None or time.time() - last_race >= RACE_EVERY:
            first = sched is None
            s = fetch_race(day_dir, day); last_race = time.time()
            if s is not None: sched = s
            elif sched is None: last_race = time.time() - RACE_EVERY + RETRY   # 読めなければ10分後にもう一度
            if sched == {} and not SCHED_OTHER:
                print('今日は対象の場のレースが無い', flush=True); finished = True; break
            if first and sched:          # 朝の出馬表はすぐ保存する（来そうな馬の一覧が使う）
                save(store, rel, f'毎日の記録 {day}（朝の出馬表）'); last_save = time.time()
                if not had_am: start_pick(day)      # この回で初めて朝の出馬表を置いたときだけ
        allp = dict(sched or {}); allp.update(SCHED_OTHER)        # 5場と外の場の発走予定（終わりとオッズは全部で見る）
        if allp:
            if now() > max(allp.values()) + dt.timedelta(minutes=AFTER_LAST):
                fetch_race(day_dir, day); finished = True; break     # 結果入りを読んで終わる
            if time.time() - last_odds >= ODDS_EVERY and fetch_odds(day_dir, sched or {}):
                last_odds = time.time()
        if time.time() - last_save >= SAVE_EVERY:
            save(store, rel, f'毎日の記録 {day}（途中）'); last_save = time.time()
        time.sleep(15)
    if not finished and now() >= end and (sched or SCHED_OTHER):
        fetch_race(day_dir, day)
    save(store, rel, f'毎日の記録 {day}')
    if finished or now() >= end:
        left = 0
    else:
        allp = dict(sched or {}); allp.update(SCHED_OTHER)
        left = max(1, sum(1 for p in allp.values() if p > now()))
    output(left=left, ymd=day)


if __name__ == '__main__':
    main()
