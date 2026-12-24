"""能力検査（能検）の結果を、岩手（盛岡・水沢）と笠松の公式サイトから集めて、非公開の置き場の abl/raw/ に置く（検証計画 AB1）。
兵庫（園田・姫路）は、サイトの決まりが無断の複製を禁じているので取らない。
- 場ごとに robots.txt を読み、取ってよいページだけ取る（robots.txt が読めない・通信できないときは、その場は取らない）。
- 読み込みは10秒に1回まで（robots.txt の Crawl-delay がもっと長ければそれに従う）。
- 一覧のページは毎回読み直す。結果のページ・PDF は、まだ持っていないものだけ取る。
使い方: python chiho/abl/abl.py <store> [iwate] [kasamatsu]
"""
import os, sys, time, re, json, urllib.parse, urllib.robotparser
from html.parser import HTMLParser
import requests

UA = 'Mozilla/5.0 (personal research; horse ability test results, 1 request / 10s)'
S = requests.Session(); S.headers.update({'User-Agent': UA, 'Accept-Language': 'ja'})
WAIT = [10.0]
LIMIT_MIN = float(os.environ.get('LIMIT_MIN', '280'))
T0 = time.time()
LAST = [0.0]

SITES = {
    'iwate': {'base': 'https://www.iwatekeiba.or.jp', 'start': ['https://www.iwatekeiba.or.jp/race-data/noken/']},
    'kasamatsu': {'base': 'https://www.kasamatsu-keiba.com', 'start': ['https://www.kasamatsu-keiba.com/']},
}


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.out = []; self._href = None; self._txt = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self._href = dict(attrs).get('href'); self._txt = []

    def handle_data(self, data):
        if self._href is not None: self._txt.append(data)

    def handle_endtag(self, tag):
        if tag == 'a' and self._href is not None:
            self.out.append((self._href, re.sub(r'\s+', ' ', ''.join(self._txt)).strip())); self._href = None


def links(html, base):
    p = Links()
    try: p.feed(html)
    except Exception: pass
    out = []
    for h, t in p.out:
        if not h or h.startswith(('mailto:', 'javascript:', '#')): continue
        out.append((urllib.parse.urljoin(base, h).split('#')[0], t))
    return out


def timeup():
    return (time.time() - T0) / 60 > LIMIT_MIN


def get(url):
    w = WAIT[0] - (time.time() - LAST[0])
    if w > 0: time.sleep(w)
    for k in range(3):
        try:
            r = S.get(url, timeout=60)
            LAST[0] = time.time()
            if r.status_code in (429, 500, 502, 503, 504):
                print('HTTP', r.status_code, url, flush=True); time.sleep(60 * (k + 1)); continue
            return r
        except requests.RequestException as e:
            LAST[0] = time.time()
            print('通信エラー', type(e).__name__, url, flush=True); time.sleep(60)
    return None


def robots(site, base, outdir):
    r = get(base + '/robots.txt')
    if r is None:
        print(site, 'robots.txt が読めない → この場は取らない', flush=True); return None
    rp = urllib.robotparser.RobotFileParser()
    if r.status_code in (401, 403):
        print(site, 'robots.txt が', r.status_code, '→ この場は取らない', flush=True); return None
    if r.status_code >= 400:
        rp.parse([])  # robots.txt が無い（404 など）＝決まりなし
        txt = ''
    else:
        txt = r.text; rp.parse(txt.splitlines())
    with open(os.path.join(outdir, 'robots.txt'), 'w', encoding='utf-8') as f: f.write(f'# HTTP {r.status_code}\n' + txt)
    cd = rp.crawl_delay(UA)
    if cd: WAIT[0] = max(WAIT[0], float(cd))
    return rp


def fname(url, base):
    p = urllib.parse.urlparse(url)
    s = (p.path.strip('/') or 'top') + (('_' + p.query) if p.query else '')
    s = re.sub(r'[^0-9A-Za-z._-]+', '_', s)
    return s[:180]


def save(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f: f.write(content)


def run_site(site, store):
    cfg = SITES[site]; base = cfg['base']; host = urllib.parse.urlparse(base).netloc
    outdir = os.path.join(store, 'abl', 'raw', site); os.makedirs(outdir, exist_ok=True)
    idx_path = os.path.join(outdir, 'index.json')
    idx = json.load(open(idx_path, encoding='utf-8')) if os.path.exists(idx_path) else {}
    rep = {'site': site, 'lists': 0, 'new': 0, 'skip_robots': 0, 'fail': 0}
    rp = robots(site, base, outdir)
    if rp is None:
        rep['error'] = 'robots'; return rep
    ok = lambda u: rp.can_fetch(UA, u)

    # 一覧（と、笠松は能力審査の載る所を探す）
    targets = []   # 取る結果のページ・PDF
    seen = set(); queue = [(u, 0) for u in cfg['start']]; n_list = 0; n_other = 0
    while queue and n_list < 40 and not timeup():
        u, dep = queue.pop(0)
        if u in seen: continue
        seen.add(u)
        if not ok(u):
            rep['skip_robots'] += 1; print('robots で禁止', u, flush=True); continue
        r = get(u)
        if r is None or r.status_code != 200 or 'html' not in r.headers.get('Content-Type', ''):
            rep['fail'] += 1; print('一覧が読めない', u, getattr(r, 'status_code', None), flush=True); continue
        n_list += 1
        r.encoding = r.apparent_encoding if not r.encoding or r.encoding.lower() == 'iso-8859-1' else r.encoding
        html = r.text
        save(os.path.join(outdir, 'list', fname(u, base) + '.html'), html.encode('utf-8'))
        for h, t in links(html, u):
            if urllib.parse.urlparse(h).netloc != host: continue
            path = urllib.parse.urlparse(h).path
            if site == 'iwate':
                if '能力検査' in t and ('結果' in t or '成績' in t): targets.append((h, t))
                elif re.match(r'^/(news|dir/news)/', path): n_other += 1
            else:
                if re.search(r'/resources/pdfs/ability/', path) and path.lower().endswith('.pdf'):
                    targets.append((h, t))
                elif path.lower().endswith('.pdf') or h in seen:
                    continue
                elif 'ability' in h.lower() or '能力' in t:
                    queue.append((h, dep + 1))
                elif dep == 0 and any(k in t for k in ('レース情報', 'データ', '成績', '番組')):
                    queue.append((h, dep + 1))
    rep['lists'] = n_list
    if site == 'iwate': rep['news_links_without_title'] = n_other   # 見出しに「能力検査」が無いお知らせへのリンク（取らない。数だけ）

    # 結果のページ・PDF（まだ持っていないものだけ）
    uniq = []
    for h, t in targets:
        if h not in [x for x, _ in uniq]: uniq.append((h, t))
    rep['targets'] = len(uniq)
    for h, t in uniq:
        if timeup(): rep['left'] = rep.get('left', 0) + 1; continue
        if h in idx and idx[h].get('code') in (200, 404): continue      # 404 だったページは取り直さない
        if not ok(h):
            rep['skip_robots'] += 1; continue
        r = get(h)
        if r is None:
            rep['fail'] += 1; continue
        fn = fname(h, base)
        if not fn.lower().endswith(('.pdf', '.html')): fn += '.html'
        if r.status_code == 200:
            save(os.path.join(outdir, 'pages', fn), r.content); rep['new'] += 1
        else:
            rep['fail'] += 1
        idx[h] = {'file': fn, 'text': t, 'code': r.status_code, 'ctype': r.headers.get('Content-Type'), 'got': time.strftime('%Y-%m-%d %H:%M:%S')}
        if rep['new'] % 20 == 0:
            json.dump(idx, open(idx_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
            print(site, '取った', rep['new'], '/', len(uniq), flush=True)
    json.dump(idx, open(idx_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    rep['have'] = sum(1 for v in idx.values() if v.get('code') == 200)
    return rep


def main():
    store = sys.argv[1]
    sites = [s for s in sys.argv[2:] if s] or ['iwate', 'kasamatsu']
    rp_path = os.path.join(store, 'abl', 'report.json')
    if not sys.argv[2:] and not os.environ.get('ABL_FORCE') and os.path.exists(rp_path):      # 朝の chiho-pick は続けて2回動くことがあるので、6時間以内にきちんと読めていれば、もう読みに行かない
        try: old = json.load(open(rp_path, encoding='utf-8'))
        except Exception: old = {}
        ts = old.get('ts')
        if ts and time.time() - ts < 6 * 3600 and old.get('ok'):
            print('6時間以内に読んだので、今回は読みに行かない（前回', old.get('when'), '）', flush=True); return
    reps = []
    for s in sites:
        if s not in SITES:
            print('知らない場', s); continue
        WAIT[0] = 10.0
        rep = run_site(s, store); reps.append(rep); print(json.dumps(rep, ensure_ascii=False), flush=True)
    os.makedirs(os.path.join(store, 'abl'), exist_ok=True)
    left = sum(r.get('left', 0) for r in reps)
    ok = left == 0 and all('error' not in r and r.get('lists', 0) > 0 and r.get('targets', 0) > 0 for r in reps)      # 一覧が読めて、取り残しが無い
    json.dump({'when': time.strftime('%Y-%m-%d %H:%M:%S'), 'ts': int(time.time()), 'ok': ok, 'sites': reps}, open(rp_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'], 'a') as f: f.write(f'left={left}\n')


if __name__ == '__main__':
    main()
