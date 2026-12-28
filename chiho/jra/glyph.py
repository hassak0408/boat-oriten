"""成績表PDFの字を、字の形から読む。
2026年12月12日の分から、JRAの成績表PDFの作り方が変わり（作成ソフト DIGI/EW）、字のほとんどが EdiF という小さなフォント
（1つに最大256字）に入って、その「字の番号→字」の表（ToUnicode）が全部〓になった。ふつうに読むと字が出ない（parse.py でレースが0）。
- 同じ字は同じ形（輪郭）なので、形で字を決める。形→字は次の順に決める：
  1) その日のレース結果のページ（STORE/jra/ses/。ped.py が読む HTML）と、PDFの表の行を、着順の順に突き合わせる
     （枠・馬番・馬名・性齢・騎手・調教師・タイム・馬体重・増減）。
  2) 前に覚えた形（STORE/jra/glyph/learned.json）。
  3) 古いPDF（字の番号が分かる）から作った形の見本（STORE/jra/glyph/ref.npz）と比べて、よく似ているもの。
  4) どれでもない字は〓。丸数字・㈱などは前の読み方と同じく〓にする。
- 新しいPDFには、切り抜き（W n）で隠れた字の写しが入っている。切り抜きの外の字は拾わない（clip_on）。
- 読んだあと、レース結果のページと比べる（馬番ごとの馬名・着順）。合わなければ使わない。
使い方：
  python chiho/jra/glyph.py ref STORE PDF ...      古いPDFから形の見本を作る（STORE/jra/glyph/ref.npz）
  python chiho/jra/glyph.py test STORE PDF         読んでみて、レース結果のページと比べる（ファイル名は 年-回場日.pdf）"""
import os, re, io, sys, json, gzip, hashlib, collections
import numpy as np
import pypdf
import pdfplumber
import pdfminer.pdffont as pf
import pdfminer.pdfinterp as pi
import pdfminer.converter as cv
from pdfminer.utils import apply_matrix_pt
from fontTools.cffLib import CFFFontSet
from fontTools.pens.recordingPen import RecordingPen

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parse

SZ = 48
TH, MARGIN = 0.96, 0.02           # 見本と比べるときの似ている度合い（コサイン）と、2番目（別の字）との差
TH2, MARGIN2 = 0.88, 0.10         # 少し似ていなくても、2番目との差が大きいときは使う（ひらがななど。書体の太さが少しちがう）
SURE, SURE_MARGIN = 0.97, 0.10    # 見本とほぼ同じ形（ほぼ確か）。覚えた字がこれと食い違うときは見本をとる（12/21）
BLANK = re.compile(r'[\u2460-\u24ff\u3200-\u33ff\u00bc-\u00be\u2150-\u215f]')     # 丸数字・㈱・分数（½ など）：前の読み方と同じく〓


# ---------------- 字の形 ----------------
def shape_of(cs):
    pen = RecordingPen(); cs.draw(pen)
    return tuple((op, tuple((round(x), round(y)) for x, y in pts)) for op, pts in pen.value)


def hkey(shape):
    return hashlib.sha1(repr(shape).encode()).hexdigest()[:20]


def cff_of(ff):
    c = CFFFontSet(); c.decompile(io.BytesIO(ff.get_object().get_data()), None)
    return c[c.fontNames[0]]


def edif_shapes(path):
    """{(フォント名, 字の番号): 形}（EdiF のフォントだけ）"""
    r = pypdf.PdfReader(path); out = {}; seen = set()
    for pg in r.pages:
        res = pg.get('/Resources')
        if not res or '/Font' not in res: continue
        fonts = [v.get_object() for v in res['/Font'].values()]
        xo = res.get('/XObject')      # 中の小さな図（Form）のフォントも見る
        if xo:
            for v in xo.values():
                v = v.get_object(); rr = v.get('/Resources')
                if rr and '/Font' in rr.get_object(): fonts += [w.get_object() for w in rr.get_object()['/Font'].values()]
        for f in fonts:
            name = str(f.get('/BaseFont', ''))[1:]
            if name in seen or 'EdiF' not in name or f.get('/Subtype') not in ('/Type1', '/Type0'): continue
            seen.add(name)
            if f['/Subtype'] == '/Type0':      # 12/26 中山7日目の5R：同じ EdiF のフォントが、2バイトの番号（CID）で入っていた。字の番号＝CID
                d = f['/DescendantFonts'][0].get_object(); fd = d.get('/FontDescriptor'); ff = fd.get_object().get('/FontFile3') if fd else None
                if ff is None: continue
                top = cff_of(ff); csets = top.CharStrings
                for gid, g in enumerate(top.charset):
                    if gid == 0: continue
                    try: out[(name, int(g[3:]) if g.startswith('cid') else gid)] = shape_of(csets[g])
                    except Exception: pass
                continue
            fd = f.get('/FontDescriptor'); ff = fd.get_object().get('/FontFile3') if fd else None
            if ff is None: continue
            top = cff_of(ff); csets = top.CharStrings
            enc = f.get('/Encoding'); enc = enc.get_object() if enc is not None else None
            if not (isinstance(enc, dict) and '/Differences' in enc): continue
            c = 0
            for x in enc['/Differences']:
                if isinstance(x, int): c = x; continue
                g = str(x)[1:]
                if g in csets:
                    try: out[(name, c)] = shape_of(csets[g])
                    except Exception: pass
                c += 1
    return out


def cid_shapes(path):
    """古いPDF：{形: 字}（CID のフォント。字の番号から字が分かる）"""
    from pdfminer.cmapdb import CMapDB
    U = CMapDB.get_unicode_map('Adobe-Japan1', False).cid2unichr
    r = pypdf.PdfReader(path); out = {}
    for pg in r.pages:
        res = pg.get('/Resources')
        if not res or '/Font' not in res: continue
        for v in res['/Font'].values():
            f = v.get_object()
            if f.get('/Subtype') != '/Type0': continue
            d = f['/DescendantFonts'][0].get_object(); fd = d.get('/FontDescriptor')
            ff = fd.get_object().get('/FontFile3') if fd else None
            if ff is None: continue
            try: top = cff_of(ff)
            except Exception: continue
            for g in top.charset:
                if not g.startswith('cid'): continue
                cid = int(g[3:])
                ch = str(cid - 9872) if 9872 <= cid <= 9881 else U.get(cid)
                if not ch: continue
                try: s = shape_of(top.CharStrings[g])
                except Exception: continue
                if s: out.setdefault(s, ch)
    return out


def raster(shape, size=SZ):
    """形を size×size の 0/1 に描く（字の枠 x -150〜1150・y -250〜1050。重なりは nonzero で塗る）"""
    segs = []; cur = None; start = None
    for op, pts in shape:
        if op == 'moveTo': cur = start = pts[0]
        elif op == 'lineTo': segs.append((cur, pts[0])); cur = pts[0]
        elif op == 'curveTo':
            p0, p1, p2, p3 = cur, pts[0], pts[1], pts[2]; prev = p0
            for k in range(1, 9):
                t = k / 8.0; mt = 1 - t
                q = (mt ** 3 * p0[0] + 3 * mt * mt * t * p1[0] + 3 * mt * t * t * p2[0] + t ** 3 * p3[0],
                     mt ** 3 * p0[1] + 3 * mt * mt * t * p1[1] + 3 * mt * t * t * p2[1] + t ** 3 * p3[1])
                segs.append((prev, q)); prev = q
            cur = p3
        elif op == 'qCurveTo':
            for p in pts: segs.append((cur, p)); cur = p
        elif op in ('closePath', 'endPath'):
            if cur is not None and start is not None and cur != start: segs.append((cur, start))
            cur = start
    img = np.zeros((size, size), np.float32)
    if not segs: return img
    S = np.array([[a[0], a[1], b[0], b[1]] for a, b in segs], float)
    sc = size / 1300.0
    x0 = (S[:, 0] + 150) * sc; y0 = (1050 - S[:, 1]) * sc; x1 = (S[:, 2] + 150) * sc; y1 = (1050 - S[:, 3]) * sc
    yc = np.arange(size) + 0.5; xc = np.arange(size) + 0.5
    lo = np.minimum(y0, y1)[:, None]; hi = np.maximum(y0, y1)[:, None]
    cross = (yc[None, :] >= lo) & (yc[None, :] < hi) & (np.abs(y1 - y0)[:, None] > 1e-9)
    dy = np.where(np.abs(y1 - y0) > 1e-9, y1 - y0, 1.0)
    xi = x0[:, None] + (yc[None, :] - y0[:, None]) * ((x1 - x0) / dy)[:, None]
    d = np.where(y1 > y0, 1, -1)[:, None] * cross
    wind = ((xi[:, :, None] < xc[None, None, :]) * d[:, :, None]).sum(0)
    img[wind != 0] = 1.0
    return img


# ---------------- pdfminer の手直し（切り抜き・字の読み替え） ----------------
_saved = {}


def _bbox(path, ctm):
    pts = []
    for seg in path:
        xs = seg[1:]
        for k in range(0, len(xs) - 1, 2): pts.append(apply_matrix_pt(ctm, (xs[k], xs[k + 1])))
    if not pts: return None
    return (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))


def _inter(a, b):
    if a is None: return b
    if b is None: return a
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def patch(fn):
    """fn(フォント名, 字の番号) → 字（None ならふつうに読む）。切り抜きの外の字は拾わない"""
    unpatch()
    I = pi.PDFPageInterpreter; A = cv.PDFLayoutAnalyzer
    _saved.update(init_state=I.init_state, do_q=I.do_q, do_Q=I.do_Q, do_W=I.do_W, do_W_a=I.do_W_a, do_n=I.do_n, do_Do=I.do_Do,
                  render_char=A.render_char, begin_page=A.begin_page, to_unichr=pf.PDFSimpleFont.to_unichr, to_unichr_cid=pf.PDFCIDFont.to_unichr)

    def init_state(self, ctm):
        _saved['init_state'](self, ctm)
        self._clip = getattr(self.device, '_clip', None); self._clips = []; self._wpend = False

    def do_q(self):
        self._clips.append(self._clip); return _saved['do_q'](self)

    def do_Q(self):
        if self._clips: self._clip = self._clips.pop()
        self.device._clip = self._clip
        return _saved['do_Q'](self)

    def do_W(self): self._wpend = True

    def do_W_a(self): self._wpend = True

    def do_n(self):
        if self._wpend:
            self._clip = _inter(self._clip, _bbox(self.curpath, self.ctm)); self.device._clip = self._clip; self._wpend = False
        return _saved['do_n'](self)

    def do_Do(self, xobjid):
        r = _saved['do_Do'](self, xobjid); self.device._clip = self._clip; return r

    def render_char(self, matrix, font, fontsize, scaling, rise, cid, ncs, graphicstate):
        clip = getattr(self, '_clip', None)
        n0 = len(self.cur_item._objs)
        adv = _saved['render_char'](self, matrix, font, fontsize, scaling, rise, cid, ncs, graphicstate)
        if clip is not None and len(self.cur_item._objs) > n0:
            o = self.cur_item._objs[-1]; cx = (o.x0 + o.x1) / 2; cy = (o.y0 + o.y1) / 2
            if not (clip[0] - 0.5 <= cx <= clip[2] + 0.5 and clip[1] - 0.5 <= cy <= clip[3] + 0.5): self.cur_item._objs.pop()
        return adv

    def begin_page(self, page, ctm):
        self._clip = None; return _saved['begin_page'](self, page, ctm)

    def to_unichr(self, cid):
        name = str(getattr(self, 'fontname', '') or '')
        if 'EdiF' in name:
            um = getattr(self, 'unicode_map', None)      # 字の対応（ToUnicode）がちゃんとある字はそのまま。無い字は、エンコーディングの字（でたらめ）を使わない
            if um is not None:
                try:
                    o = um.get_unichr(cid)
                    if o and '\ufffd' not in o: return o
                except KeyError: pass
            ch = fn(name, cid)
            if ch is not None: return ch
        return _saved['to_unichr'](self, cid)

    def to_unichr_cid(self, cid):      # EdiF が2バイトの番号で入っているとき（12/26 中山）。字の対応（ToUnicode）が全部でたらめ（U+FFFD）
        name = str(getattr(self, 'fontname', '') or getattr(self, 'basefont', '') or '')
        if 'EdiF' in name:
            try:
                o = _saved['to_unichr_cid'](self, cid)
                if o and '\ufffd' not in o: return o
            except Exception: pass
            ch = fn(name, cid)
            if ch is not None: return ch
        return _saved['to_unichr_cid'](self, cid)

    I.init_state = init_state; I.do_q = do_q; I.do_Q = do_Q; I.do_W = do_W; I.do_W_a = do_W_a; I.do_n = do_n; I.do_Do = do_Do
    A.render_char = render_char; A.begin_page = begin_page; pf.PDFSimpleFont.to_unichr = to_unichr; pf.PDFCIDFont.to_unichr = to_unichr_cid


def unpatch():
    if not _saved: return
    I = pi.PDFPageInterpreter; A = cv.PDFLayoutAnalyzer
    for k in ('init_state', 'do_q', 'do_Q', 'do_W', 'do_W_a', 'do_n', 'do_Do'): setattr(I, k, _saved[k])
    A.render_char = _saved['render_char']; A.begin_page = _saved['begin_page']; pf.PDFSimpleFont.to_unichr = _saved['to_unichr']; pf.PDFCIDFont.to_unichr = _saved['to_unichr_cid']
    _saved.clear()


# ---------------- 突き合わせて覚える ----------------
PUA0 = 0xF0000


def blocks(path, shapes):
    """ページの半分ごとの字（EdiF の字は「字の番号の印」（私用の字）にする）。返り値：[(字のリスト)], 印→(フォント名, 番号)"""
    ids = {}; back = {}

    def fn(name, cid):
        if 'EdiF' not in name: return None
        k = (name, cid)
        if k not in ids:
            ids[k] = len(ids); back[chr(PUA0 + ids[k])] = k
        return chr(PUA0 + ids[k])
    patch(fn)
    try:
        out = []
        with pdfplumber.open(path) as pdf:
            for p in pdf.pages:
                W = p.width
                for a, b in ((0, W / 2), (W / 2, W)):
                    out.append([c for c in p.chars if a <= c['x0'] < b])
        return out, back
    finally:
        unpatch()


def is_pua(ch):
    return len(ch) == 1 and ord(ch) >= PUA0


def rows_of(chars, back, shapes):
    """表の馬の行：[(top, {欄: [字...]})]（空白の字は除く）。xref も返す"""
    if not chars: return [], None
    L = parse.lines_of(chars)
    blank = lambda c: (c['text'].strip() == '') or (is_pua(c['text']) and not shapes.get(back.get(c['text'])))
    head = next((t for t, cs in L if '枠' in {c['text'] for c in cs}), None)      # 表の見出し（2〜4行に分かれる。ページの右半分には無い）
    head = -1 if head is None else head + 9
    x0 = min(c['x0'] for c in chars)
    cand = []
    for t, cs in L:
        if t <= head: continue
        cs2 = [c for c in cs if not blank(c)]
        if len(cs2) < 6: continue
        f = cs2[0]
        if f['x0'] - x0 < 18 and (is_pua(f['text']) or f['text'].isdigit()): cand.append((t, f['x0'], cs2))
    if not cand: return [], None
    xref = sorted(x for _, x, _ in cand)[len(cand) // 2]

    def horse_line(cs):      # 馬の行：性（1字）・齢・馬名・騎手の欄に字がある
        n = collections.Counter()
        for c in cs:
            dx = c['x0'] - xref
            for name, a, b in parse.COLS:
                if a <= dx < b: n[name] += 1; break
        return n['性'] == 1 and 1 <= n['齢'] <= 2 and n['馬名'] >= 2 and n['騎手'] >= 2
    tops = [t for t, x, cs in cand if abs(x - xref) < 4 and horse_line(cs)]
    rows = []
    for i, t in enumerate(tops):
        lo = t - 3.2; hi = min(tops[i + 1] - 3.2, t + 8) if i + 1 < len(tops) else t + 8
        col = collections.defaultdict(list)
        for c in chars:
            if not (lo <= c['top'] < hi) or blank(c): continue
            dx = c['x0'] - xref
            for name, a, b in parse.COLS:
                if a <= dx < b: col[name].append(c); break
        rows.append((t, {k: [c['text'] for c in sorted(v, key=lambda c: (round(c['top'] / 3), c['x0']))] for k, v in col.items()}))
    return rows, xref


HOMO = str.maketrans({'口': 'ロ', '力': 'カ', '工': 'エ', '二': 'ニ', '一': 'ー', 'へ': 'ヘ', '卜': 'ト', '夕': 'タ', '八': 'ハ', '−': '-', '―': '-', '－': '-'})


def canon(ch):
    """似た形の字（カタカナと漢字、全角と半角など）を同じにそろえる"""
    return parse.z2h(ch or '').translate(HOMO)


def _lev(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1): q.append(min(p[j] + 1, q[j - 1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


def name_ok(got, want):
    """PDFの馬名がレース結果のページの馬名と同じ馬か。後ろに表の外の字や「(船橋)」が付いたもの・字が2つまでちがうものも同じとみる"""
    g, w = parse.z2h(got or ''), parse.z2h(want or '')
    if not w: return False
    return g == w or g.startswith(w) or (len(w) >= 4 and _lev(g[:len(w) + 2], w) <= 2)


def align_races(rs, S, info):
    """レース番号の字の読み違い（障害のレースのあとでずれる。12/19・20 の中山・阪神）を、馬名の重なりでレース結果のページのRに合わせる。
    同じRに2つ当たったら重なりの多い方を残す。Rに無い馬番の行・同じ馬番の2つめの行は外す"""
    if not S: return rs
    nfix = collections.Counter(); best = {}
    for i, r in enumerate(rs):
        sc = []
        for R, hs in S.items():
            ov = sum(any(name_ok(h['馬名'], s['馬名']) for s in hs) for h in r['馬'])
            sc.append((ov, R))
        ov, R = max(sc)
        if ov >= max(3, 0.6 * len(r['馬'])) and (R not in best or ov > best[R][0]): best[R] = (ov, i)
    keep = []
    for R, (ov, i) in sorted(best.items()):
        r = rs[i]
        if r['R'] != R: r['R'] = R; nfix['R'] += 1
        by = {int(h['馬番']): h for h in S[R] if h['馬番'].isdigit()}
        nums = {h['馬番'] for h in r['馬']}
        for h in r['馬']:      # 馬番の後ろに表の外の字が付いた行（12/20 阪神：4→47 など）は、馬名で結果のページの抜けた馬に合わせる
            if h['馬番'] in by: continue
            c = [k for k, s in by.items() if k not in nums and name_ok(h['馬名'], s['馬名'])]
            if len(c) == 1: h['馬番'] = c[0]; nums.add(c[0]); nfix['馬番'] += 1
        seen = {}
        for h in r['馬']:
            s = by.get(h['馬番'])
            if s is None: nfix['結果に無い行'] += 1; continue
            if h['馬番'] in seen:
                if not name_ok(seen[h['馬番']]['馬名'], s['馬名']) and name_ok(h['馬名'], s['馬名']): seen[h['馬番']] = h
                nfix['同じ馬番の行'] += 1; continue
            seen[h['馬番']] = h
        r['馬'] = list(seen.values()); keep.append(r)
    nfix['外したレース'] = len(rs) - len(keep)
    info['レースの合わせ'] = {k: v for k, v in nfix.items() if v}
    return keep


def ses_rows(store, name):
    p = f'{store}/jra/ses/{name[:4]}/{name}.csv.gz'
    if not os.path.exists(p): return None
    import pandas as pd
    S = pd.read_csv(p, dtype=str).fillna('')
    S['_R'] = S['R'].astype(int)
    S['_k'] = pd.to_numeric(S['着順'], errors='coerce').fillna(99)
    return {r: g.sort_values('_k', kind='stable').to_dict('records') for r, g in S.groupby('_R')}


def expected(h):
    """レース結果のページの1頭から、PDFの欄に書いてあるはずの字（空白なし）"""
    e = {}
    if h['枠'].isdigit(): e['枠'] = str(int(h['枠']))
    if h['馬番'].isdigit(): e['馬番'] = str(int(h['馬番']))
    if h['馬名']: e['馬名'] = h['馬名']
    if h['性齢'][:1] in '牡牝セ' and h['性齢'][1:].isdigit(): e['性'] = h['性齢'][:1]; e['齢'] = h['性齢'][1:]
    j = re.sub(r'\s', '', h['騎手'])
    if j and not re.search(parse.MARK, j): e['騎手'] = j
    t = re.sub(r'\s', '', h['調教師'])
    if t: e['調教師'] = t
    if re.fullmatch(r'\d:\d\d\.\d|\d\d\.\d', h['タイム']): e['タイム'] = h['タイム']
    if h['馬体重'].isdigit(): e['馬体重'] = h['馬体重']
    if re.fullmatch(r'[+-]\d+', h['増減']): e['増減'] = h['増減']
    return e


def learn(path, store, name, shapes):
    """PDFの表とレース結果のページを突き合わせて、{(フォント名, 番号): 字} と記録を返す"""
    S = ses_rows(store, name)
    if not S: return {}, {'エラー': 'レース結果のページ（jra/ses）がまだ無い'}
    B, back = blocks(path, shapes)
    votes = collections.defaultdict(collections.Counter)
    used = 0; R = 0; nrow = 0; marks = []
    for chars in B:
        rows, xref = rows_of(chars, back, shapes)
        if not rows: continue
        R += 1
        hs = S.get(R)
        if not hs: continue
        # 表の前の行（条件の行など）がまぎれることがあるので、馬名の長さが一番合う位置からとる
        best = max(range(min(4, len(rows)) or 1), key=lambda o: sum(1 for (t, col), h in zip(rows[o:], hs) if len(col.get('馬名', [])) == len(h['馬名'])))
        rows = rows[best:best + len(hs)]
        ok = sum(1 for (t, col), h in zip(rows, hs) if len(col.get('馬名', [])) == len(h['馬名']))
        if ok < 0.7 * len(hs): continue      # 行の並びが合わない
        used += 1
        for (t, col), h in zip(rows, hs):
            nrow += 1
            j = re.sub(r'\s', '', h['騎手'])
            if re.search(parse.MARK, j): marks.append((col.get('騎手', []), j))
            for k, s in expected(h).items():
                toks = col.get(k, [])
                if len(toks) != len(s): continue
                if any((not is_pua(a)) and a != b for a, b in zip(toks, s)): continue
                for a, b in zip(toks, s):
                    if is_pua(a): votes[back[a]][b] += 1
    def decide(votes):
        tab = {}
        for k, c in votes.items():
            ch, n = c.most_common(1)[0]
            if n >= 0.75 * sum(c.values()): tab[k] = ch
        return tab
    tab = decide(votes)
    # 減量の印（▲△☆◇★）：名前の前か後ろにつく。読めている字と食い違わない並びが1つだけのとき、その並びで覚える（2回くり返す）
    for _ in range(2):
        add = collections.defaultdict(collections.Counter)
        for toks, j in marks:
            name = re.sub(parse.MARK, '', j); mk = ''.join(re.findall(parse.MARK, j))[:1]
            if len(toks) != len(name) + 1 or not mk: continue

            def fits(v):
                for a, b in zip(toks, v):
                    if not is_pua(a):
                        if a != b: return False
                    elif back[a] in tab and tab[back[a]] != b: return False
                return True
            vs = [v for v in (mk + name, name + mk) if fits(v)]
            if len(vs) != 1: continue
            for a, b in zip(toks, vs[0]):
                if is_pua(a): add[back[a]][b] += 1
        for k, c in add.items(): votes[k].update(c)
        tab = decide(votes)
    return tab, {'表のブロック': R, '使ったブロック': used, '行': nrow, '覚えた字': len(tab)}


# ---------------- 字の表を作って読む ----------------
def load_learned(store):
    p = f'{store}/jra/glyph/learned.json'
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else {}


def save_learned(store, d):
    os.makedirs(f'{store}/jra/glyph', exist_ok=True)
    json.dump(d, open(f'{store}/jra/glyph/learned.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=0, sort_keys=True)


def ref_matcher(store):
    """形 → (見本の字（よく似ているときだけ。ほかは None）, ほぼ確かか)"""
    refp = f'{store}/jra/glyph/ref.npz'
    if not os.path.exists(refp): return lambda s: (None, False)
    ref = np.load(refp); RV = ref['V'].astype(np.float32); RV /= np.maximum(np.linalg.norm(RV, axis=1, keepdims=True), 1e-6); RC = ref['chars']
    cache = {}

    def f(s):
        h = hkey(s)
        if h not in cache:
            v = raster(s).reshape(-1); v /= max(np.linalg.norm(v), 1e-6)
            sim = RV @ v; o = np.argsort(-sim)[:6]
            alt = [j for j in o[1:] if RC[j] != RC[o[0]]]
            b1 = float(sim[o[0]]); b2 = float(sim[alt[0]]) if alt else 0.0
            cache[h] = (str(RC[o[0]]) if ((b1 >= TH and b1 - b2 >= MARGIN) or (b1 >= TH2 and b1 - b2 >= MARGIN2)) else None, b1 >= SURE and b1 - b2 >= SURE_MARGIN)
        return cache[h]
    return f


def simple_table(path, store):
    """突き合わせる表の無いPDF（発売票数など）：覚えた形・見本だけで {(フォント名, 番号): 字}。
    読めない字・丸数字は1つずつちがう (cid:N)（N は 100000 から）にする（hyo.py が丸数字の馬番を単勝の並びから決めるため）"""
    shapes = edif_shapes(path); learned = load_learned(store); rm = ref_matcher(store)
    out = {}; n = 0; src = collections.Counter()
    for k, s in shapes.items():
        if not s: out[k] = ' '; continue
        ch = learned.get(hkey(s)); rc, sure = rm(s)
        if ch is not None and sure and canon(rc) != canon(ch): ch = None; src['見本と食い違って捨てた'] += 1      # 「（」を「8」・「）」を「コ」と覚え違えていて、12/20 から発売票数が1レースも読めなかった（12/28）
        if ch is not None: src['前の日'] += 1
        else:
            ch = rc
            if ch is not None: src['見本'] += 1
        if ch is None or BLANK.search(ch):
            ch = f'(cid:{100000 + n})'; n += 1; src['読めない・丸数字'] += 1
        out[k] = ch
    return out, dict(src)


def full_table(path, store, name):
    """{(フォント名, 番号): 字} と記録。覚えた形（その日・前の日）→ 見本と比べる → 〓"""
    shapes = edif_shapes(path)
    tab, info = learn(path, store, name, shapes)
    learned = load_learned(store)
    refp = f'{store}/jra/glyph/ref.npz'
    ref = np.load(refp) if os.path.exists(refp) else None
    if ref is not None:
        RV = ref['V'].astype(np.float32); RV /= np.maximum(np.linalg.norm(RV, axis=1, keepdims=True), 1e-6); RC = ref['chars']
    today = collections.defaultdict(collections.Counter)      # その日に覚えた字を形で引けるようにする（同じ形の字が別のフォントにも入っている）
    for k, ch in tab.items():
        if shapes.get(k): today[hkey(shapes[k])][ch] += 1
    today = {h: c.most_common(1)[0][0] for h, c in today.items() if len(c) == 1}
    out = {}; src = collections.Counter(); cache = {}
    def refm(h, s):
        if ref is None: return None
        if h not in cache:
            v = raster(s).reshape(-1); v /= max(np.linalg.norm(v), 1e-6)
            sim = RV @ v; o = np.argsort(-sim)[:6]
            alt = [j for j in o[1:] if RC[j] != RC[o[0]]]
            cache[h] = (str(RC[o[0]]), float(sim[o[0]]), float(sim[alt[0]]) if alt else 0.0)
        return cache[h]
    def sure(m): return m is not None and m[1] >= SURE and m[1] - m[2] >= SURE_MARGIN
    def acc(m): return m is not None and ((m[1] >= TH and m[1] - m[2] >= MARGIN) or (m[1] >= TH2 and m[1] - m[2] >= MARGIN2))
    for k, s in shapes.items():
        if not s: out[k] = ' '; src['空白'] += 1; continue
        h = hkey(s); m = refm(h, s)
        # 覚えた字が、見本とほぼ同じ形（ほぼ確か）の字と食い違うときは見本をとる（12/20 阪神：注の行を馬の行と取り違えて、「更」を「エ」と覚えた）
        for nm_, d in (('その日', tab.get(k)), ('その日（同じ形）', today.get(h)), ('前の日', learned.get(h))):
            if d is None: continue
            if sure(m) and canon(m[0]) != canon(d): src['見本と食い違って捨てた'] += 1; d = None; break
            out[k] = d; src[nm_] += 1; break
        if k in out: continue
        if m is not None:
            ch, b1, b2 = m
            if (b1 >= TH and b1 - b2 >= MARGIN) or (b1 >= TH2 and b1 - b2 >= MARGIN2): out[k] = ch; src['見本'] += 1; continue
        out[k] = '〓'; src['読めない'] += 1
    for k, ch in out.items():
        if BLANK.search(ch): out[k] = '〓'
    # その日に覚えた字のうち、見本とほぼ確かに食い違うものは「覚えた形」に足さない（12/20 阪神の26の形を2回覚え違えた）
    tab = {k: ch for k, ch in tab.items() if not (shapes.get(k) and acc(refm(hkey(shapes[k]), shapes[k])) and canon(refm(hkey(shapes[k]), shapes[k])[0]) != canon(ch))}
    info['字の出どころ'] = dict(src)
    return out, shapes, tab, info


def fix_races(rs, S, store, info):
    """形で読んだあとの手直し：日付はレース結果のページ、レースの条件は出馬表（読めない字が混じると条件を読み違えるため）。外国の騎手の頭の字の並び"""
    import pandas as pd
    nfix = collections.Counter()
    card = None
    for r in rs:
        hs = S.get(r['R'])
        if hs and hs[0].get('年月日') and r['年月日'] != hs[0]['年月日']: r['年月日'] = hs[0]['年月日']; nfix['日付'] += 1
        if hs and not str(r.get('頭数') or '').isdigit():      # 「16頭」の字が読めなかったとき：結果のページの頭数（取消・除外を除く）
            r['頭数'] = sum(1 for h in hs if h['着順'] not in ('取消', '除外', '出走取消', '競走除外')); nfix['頭数'] += 1
        if card is None:
            p = f"{store}/jra/card/{r['年月日']}.csv.gz"
            card = pd.read_csv(p, dtype=str).fillna('') if os.path.exists(p) else pd.DataFrame()
        c = card[(card['場'] == r['場']) & (card['R'] == str(r['R']))] if len(card) else card
        if len(c):
            c = c.iloc[0]
            for k in ('条件', '年齢', '重量', '格'):
                if c[k] != '' and str(r.get(k, '')) != c[k]: r[k] = c[k]; nfix[k] += 1
            if c['牝限'] in ('0', '1') and int(r.get('牝限') or 0) != int(c['牝限']): r['牝限'] = int(c['牝限']); nfix['牝限'] += 1
            if not r.get('距離') and c['距離'].isdigit(): r['距離'] = int(c['距離']); nfix['距離'] += 1
            if not r.get('芝ダ') and c['芝ダ']: r['芝ダ'] = c['芝ダ']; nfix['芝ダ'] += 1
        for h in r['馬']:
            j = re.sub(r'^\.([^A-Z.]+?)([A-Z])(?=\(|$)', r'\2.\1', h['騎手'])      # 「.マーカンドT(英)」→「T.マーカンド(英)」
            if j != h['騎手']: h['騎手'] = j; nfix['騎手の並び'] += 1
    info['手直し'] = dict(nfix)


def parse_pdf(path, store, name):
    """形で読む。返り値：(レースのリスト, 記録)。レース結果のページと合わないときはレースを返さない"""
    tab, shapes, learned_today, info = full_table(path, store, name)
    patch(lambda n, cid: (tab.get((n, cid), '〓') if 'EdiF' in n else None))
    try:
        rs = parse.parse_pdf(path)
    finally:
        unpatch()
    S = ses_rows(store, name) or {}
    rs = align_races(rs, S, info)
    fix_races(rs, S, store, info)
    n = ok_name = ok_rank = n_named = 0
    for r in rs:
        by = {int(h['馬番']): h for h in S.get(r['R'], []) if h['馬番'].isdigit()}
        for h in r['馬']:
            s = by.get(h['馬番'])
            if s is None: continue
            n += 1
            ok_name += name_ok(h['馬名'], s['馬名'])
            if parse.z2h(h['馬名']) != parse.z2h(s['馬名']): h['馬名'] = s['馬名']; n_named += 1      # 馬番で合った行の馬名は、結果のページの馬名にする（読み違い・後ろの余りの字）
            k = s['着順']
            ok_rank += ((h['着順'] is None and not k.isdigit()) or (k.isdigit() and h['着順'] == int(k)))
    if n_named: info.setdefault('手直し', {})['馬名'] = n_named
    info.update(レース=len(rs), 結果のページのレース=len(S), 比べた馬=n,
                馬名が合う=round(ok_name / n, 4) if n else 0, 着順が合う=round(ok_rank / n, 4) if n else 0)
    good = bool(rs) and len(rs) == len(S) and n >= 0.9 * sum(len(v) for v in S.values()) and ok_name >= 0.90 * n and ok_rank >= 0.97 * n
    info['使える'] = good
    if good and ok_name >= 0.97 * n and ok_rank >= 0.97 * n:      # 覚えた形を足す（その日に突き合わせで決めた字だけ。馬名・着順とも97%の日だけ＝12/20 阪神のような、注の行がまぎれた日からは覚えない）
        learned = load_learned(store)
        for k, ch in learned_today.items():
            s = shapes.get(k)
            if s: learned.setdefault(hkey(s), ch)
        save_learned(store, learned)
        info['覚えた形（全部）'] = len(learned)
    return (rs if good else []), info


def main():
    cmd, store = sys.argv[1], sys.argv[2]
    if cmd == 'ref':
        d = {}
        for p in sys.argv[3:]:
            try: d.update({s: c for s, c in cid_shapes(p).items() if s not in d})
            except Exception as e: print('読めない', p, repr(e)[:80])
        chars = list(d.values()); V = np.stack([raster(s).reshape(-1) for s in d]).astype(np.uint8)
        os.makedirs(f'{store}/jra/glyph', exist_ok=True)
        np.savez_compressed(f'{store}/jra/glyph/ref.npz', chars=np.array(chars), V=V)
        print('見本の形', len(chars), '字の種類', len(set(chars)))
    elif cmd == 'test':
        path = sys.argv[3]; name = os.path.basename(path)[:-4]
        rs, info = parse_pdf(path, store, name)
        print(json.dumps(info, ensure_ascii=False))
        for r in rs[:2]:
            print(r['年月日'], r['場'], r['R'], r['芝ダ'], r['距離'], r['天候'], r['馬場'], r['頭数'], len(r['馬']), r['払戻'], r['角'], r['ラップ'])
            for h in r['馬'][:3]: print('   ', h)


if __name__ == '__main__':
    main()
