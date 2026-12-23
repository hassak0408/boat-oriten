"""abl/raw/ の能力検査の結果（岩手のページ・笠松のPDF）を読み、1頭1行の表にして abl/abl.csv.gz に置く（検証計画 AB1）。
列：組合, 場, 日付, 回, 区分, 距離, 馬名, 性, 年齢, 厩舎, 騎乗者, 馬体重, タイム秒, 合否, 理由, 受検理由, 出典
使い方: python chiho/abl/parse_abl.py <store>
"""
import os, sys, re, json, glob, unicodedata
from html.parser import HTMLParser
import pandas as pd


def nz(s):
    return unicodedata.normalize('NFKC', str(s or '')).strip()


def sec(t):
    """'1:25.3' '1.26.8' '53.8' '0,50.0' → 秒。読めなければ None"""
    t = nz(t).replace('：', ':').replace(',', '.').replace(':', '.')
    m = re.fullmatch(r'(?:(\d)\.)?(\d{1,2})\.(\d)', t)
    if not m: return None
    mi = int(m.group(1) or 0); s = int(m.group(2)); d = int(m.group(3))
    v = mi * 60 + s + d / 10
    return v if 20 <= v <= 200 else None


class Doc(HTMLParser):
    """本文の流れを、文の塊（見出し・段落）と表に分けて順に並べる"""
    BLOCK = {'h1', 'h2', 'h3', 'h4', 'h5', 'p', 'div', 'li', 'dt', 'dd', 'section', 'article', 'br', 'strong', 'b'}

    def __init__(self):
        super().__init__(); self.items = []; self.buf = []; self.table = None; self.row = None; self.cell = None; self.title = ''; self._in_title = False

    def flush(self):
        t = nz(' '.join(self.buf)); self.buf = []
        if t: self.items.append(('text', t))

    def handle_starttag(self, tag, attrs):
        if tag == 'title': self._in_title = True
        if tag == 'table':
            self.flush(); self.table = []
        elif tag == 'tr' and self.table is not None:
            self.row = []
        elif tag in ('td', 'th') and self.row is not None:
            self.cell = []
        elif tag in self.BLOCK and self.table is None:
            self.flush()

    def handle_endtag(self, tag):
        if tag == 'title': self._in_title = False
        if tag in ('td', 'th') and self.cell is not None and self.row is not None:
            self.row.append(nz(' '.join(self.cell))); self.cell = None
        elif tag == 'tr' and self.row is not None and self.table is not None:
            if any(self.row): self.table.append(self.row)
            self.row = None
        elif tag == 'table' and self.table is not None:
            self.items.append(('table', self.table)); self.table = None
        elif tag in self.BLOCK and self.table is None:
            self.flush()

    def handle_data(self, data):
        if self._in_title: self.title += data
        if self.cell is not None: self.cell.append(data)
        elif self.table is None: self.buf.append(data)


def wareki_year(era, y):
    y = 1 if y in ('元',) else int(y)
    return {'平成': 1988, '令和': 2018}[era] + y


def page_date(title, body, url, listdate=None):
    """能検の日。見出しの「…能力検査結果/12月18日」の月日を使い、年は URL の日付（/news/YYMMDD・/YYYY/MM/DD/）か一覧の日付に一番近いものにする。
    （岩手は3月に始まる開催の年度を「令和8年度」のように書くので、年度から年を決めると3月がずれる）"""
    t = nz(title + ' ' + body[:300])
    ref = None
    u = re.search(r'/news/(\d\d)(\d\d)(\d\d)', url)
    u2 = re.search(r'/(20\d\d)/(\d\d)/(\d\d)/', url)
    try:
        if u: ref = pd.Timestamp(2000 + int(u.group(1)), int(u.group(2)), int(u.group(3)))
        elif u2: ref = pd.Timestamp(int(u2.group(1)), int(u2.group(2)), int(u2.group(3)))
        elif listdate: ref = pd.Timestamp(listdate)
    except ValueError:
        ref = None
    md = re.search(r'(\d{1,2})月(\d{1,2})日', t)
    if md and ref is not None:
        mo, d = int(md.group(1)), int(md.group(2))
        best = None
        for y in (ref.year - 1, ref.year, ref.year + 1):
            try: c = pd.Timestamp(y, mo, d)
            except ValueError: continue
            if best is None or abs((c - ref).days) < abs((best - ref).days): best = c
        if best is not None: return best.strftime('%Y%m%d')
    if md:
        m = re.search(r'(平成|令和)(\d+|元)年度', t)
        if m:
            fy = wareki_year(m.group(1), m.group(2)); mo, d = int(md.group(1)), int(md.group(2))
            return f'{fy + 1 if mo <= 2 else fy:04d}{mo:02d}{d:02d}'
    if ref is not None: return ref.strftime('%Y%m%d')
    return None


def parse_iwate(store):
    d = os.path.join(store, 'abl', 'raw', 'iwate')
    idx = json.load(open(os.path.join(d, 'index.json'), encoding='utf-8')) if os.path.exists(os.path.join(d, 'index.json')) else {}
    rows = []; bad = []
    listdate = {}
    for lp in glob.glob(os.path.join(d, 'list', '*.html')):
        for m in re.finditer(r'(\d{4})\.(\d{2})\.(\d{2})[\s\u3000]*<a href="([^"]+)"', open(lp, encoding='utf-8', errors='ignore').read()):
            listdate[m.group(4)] = f'{m.group(1)}-{m.group(2)}-{m.group(3)}'
    for url, v in idx.items():
        if v.get('code') != 200 or 'race-data/noken' in url: continue
        p = os.path.join(d, 'pages', v['file'])
        if not os.path.exists(p): continue
        raw = open(p, 'rb').read()
        html = None
        for enc in ('utf-8', 'cp932', 'euc-jp'):
            try: html = raw.decode(enc); break
            except UnicodeDecodeError: pass
        if html is None: bad.append((url, 'enc')); continue
        doc = Doc(); doc.feed(html); doc.flush()
        body = ' '.join(x[1] for x in doc.items if x[0] == 'text')
        title = v.get('text', '') + ' ' + doc.title
        day = page_date(title, body, url, listdate.get(url))
        kai = re.search(r'第(\d+)回(水沢|盛岡)', nz(title))
        head = ''; notes = ' '.join(x[1] for x in doc.items if x[0] == 'text' and ('不合格' in x[1] or '※' in x[1]))
        n0 = len(rows)
        for kind, x in doc.items:
            if kind == 'text':
                if re.search(r'(水沢|盛岡).{0,4}\d+R', x): head = x
                continue
            tab = x
            hdr = None
            for i, r in enumerate(tab):
                if any('出走馬' in c or '馬名' in c for c in r): hdr = i; break
            if hdr is None: continue
            cols = tab[hdr]
            def ci(*names):
                for j, c in enumerate(cols):
                    if any(n in c for n in names): return j
                return None
            j_name, j_age, j_tr, j_jk, j_w, j_t, j_ok = ci('出走馬', '馬名'), ci('年齢', '齢'), ci('厩舎', '調教師'), ci('騎乗', '騎手'), ci('馬体重', '体重'), ci('タイム'), ci('合否')
            h = nz(head)
            mv = re.search(r'(水沢|盛岡)', h); mdist = re.search(r'(\d{3,4})\s*m', h.replace('ｍ', 'm'))
            mk = re.search(r'[（(]([^）)]+)[）)]', h)
            for r in tab[hdr + 1:]:
                def g(j): return r[j] if j is not None and j < len(r) else ''
                name = nz(g(j_name)).replace(' ', '')
                if not name or name in ('出走馬',): continue
                if len(r) == len(cols) + 1 and j_name is not None:   # 先頭に番号の列があるのに見出しが空のとき
                    pass
                age = nz(g(j_age)); ms = re.match(r'(牡|牝|セ|騸|せん)?\s*(\d+)', age)
                ok = nz(g(j_ok))
                rows.append({'組合': '岩手', '場': mv.group(1) if mv else None, '日付': day, '回': int(kai.group(1)) if kai else None,
                             '区分': mk.group(1) if mk else None, '距離': int(mdist.group(1)) if mdist else None,
                             '馬名': name, '性': ms.group(1) if ms else None, '年齢': int(ms.group(2)) if ms else None,
                             '厩舎': nz(g(j_tr)).replace(' ', ''), '騎乗者': nz(g(j_jk)).replace(' ', ''),
                             '馬体重': pd.to_numeric(nz(g(j_w)), errors='coerce'), 'タイム秒': sec(g(j_t)), '合否': ok,
                             '理由': (re.search(re.escape(name) + r'\s*[/／]\s*不合格\s*[：:]\s*([^※]+)', nz(notes).replace(' ', '')) or [None, None])[1] if '不合格' in ok else None,
                             '受検理由': None, '出典': url})
        if len(rows) == n0: bad.append((url, 'no rows'))
    return rows, bad


def parse_kasamatsu(store):
    """笠松の能力審査の成績表（PDF）。表の読み取りは pdfplumber。読めない行は数えて出す"""
    import pdfplumber
    d = os.path.join(store, 'abl', 'raw', 'kasamatsu')
    idx = json.load(open(os.path.join(d, 'index.json'), encoding='utf-8')) if os.path.exists(os.path.join(d, 'index.json')) else {}
    rows = []; bad = []
    for url, v in idx.items():
        if v.get('code') != 200 or not v['file'].lower().endswith('.pdf'): continue
        p = os.path.join(d, 'pages', v['file'])
        try:
            pdf = pdfplumber.open(p)
        except Exception as e:
            bad.append((url, 'open ' + type(e).__name__)); continue
        n0 = len(rows)
        for page in pdf.pages:
            text = nz(page.extract_text() or '')
            if '成績表' not in text: continue   # 番組表だけ（結果の無い）ページは飛ばす
            md = re.search(r'実施日\s*(令和|平成)\s*(\d+|元)\s*年\s*(\d+)\s*月\s*(\d+)\s*日', text)
            day = None
            if md:
                y = wareki_year(md.group(1), md.group(2)); day = f'{y:04d}{int(md.group(3)):02d}{int(md.group(4)):02d}'
            kai = re.search(r'第\s*(\d+)\s*回?\s*能力審査', text)
            for tab in page.extract_tables() or []:
                hdr = None
                for i, r in enumerate(tab):
                    rr = [nz(c).replace(' ', '') for c in r]
                    if any('馬名' in c for c in rr): hdr = i; cols = rr; break
                if hdr is None: continue
                def ci(*names):
                    for j, c in enumerate(cols):
                        if any(n in c for n in names): return j
                    return None
                j = {k: ci(*n) for k, n in {'name': ('馬名',), 'sa': ('性齢', '性'), 'cls': ('階級',), 'jk': ('騎手',), 'tr': ('調教師',),
                                            'w': ('馬体重',), 't': ('タイム',), 'rank': ('着順',), 'ok': ('合否',), 'why': ('受検理由',), 'dist': ('距離',)}.items()}
                dist = None
                for r in tab[hdr + 1:]:
                    rr = [nz(c) for c in r]
                    def g(k):
                        x = j.get(k); return rr[x] if x is not None and x < len(rr) else ''
                    if g('dist'):
                        m = re.search(r'([\d,]{3,5})', g('dist'))
                        if m: dist = int(m.group(1).replace(',', ''))
                    name = g('name').replace(' ', '').replace('\n', '')
                    if not name or '馬名' in name: continue
                    sa = g('sa').replace('\n', '')
                    ms = re.match(r'(牡|牝|セン|セ|騸)?\s*(\d+)', sa)
                    ok = g('ok').replace('\n', '')
                    rows.append({'組合': '笠松', '場': '笠松', '日付': day, '回': int(kai.group(1)) if kai else None, '区分': '能力審査', '距離': dist,
                                 '馬名': name, '性': ms.group(1) if ms else None, '年齢': int(ms.group(2)) if ms else None,
                                 '厩舎': g('tr').replace(' ', '').replace('\n', ''), '騎乗者': g('jk').replace(' ', '').replace('\n', ''),
                                 '馬体重': pd.to_numeric(g('w'), errors='coerce'), 'タイム秒': sec(g('t')),
                                 '合否': '合格' if '合格' in ok and '不合格' not in ok else ('不合格' if '不合格' in ok else ok),
                                 '理由': (re.search(r'[（(]([^）)]+)[）)]', ok) or [None, None])[1], '受検理由': g('why').replace('\n', ''), '出典': url})
        if len(rows) == n0: bad.append((url, 'no rows'))
    return rows, bad


def main():
    store = sys.argv[1]
    out = []; rep = {}
    r, b = parse_iwate(store); out += r; rep['iwate'] = {'rows': len(r), 'bad': b[:30], 'n_bad': len(b)}
    try:
        r, b = parse_kasamatsu(store); out += r; rep['kasamatsu'] = {'rows': len(r), 'bad': b[:30], 'n_bad': len(b)}
    except ImportError:
        rep['kasamatsu'] = 'pdfplumber なし'
    df = pd.DataFrame(out)
    if len(df):
        df = df.sort_values(['組合', '日付', '場', '距離', 'タイム秒'], na_position='last')
        df.to_csv(os.path.join(store, 'abl', 'abl.csv.gz'), index=False)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if len(df):
        print(df.groupby('組合').agg(n=('馬名', 'size'), 日付なし=('日付', lambda s: s.isna().sum()), タイムなし=('タイム秒', lambda s: s.isna().sum()),
                                     最初=('日付', 'min'), 最後=('日付', 'max')).to_string())


if __name__ == '__main__':
    main()
