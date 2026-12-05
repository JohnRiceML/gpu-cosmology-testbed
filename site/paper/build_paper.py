#!/usr/bin/env python3
"""Build site/paper.html from the paper Markdown, the figure data and the decision letter.

Usage (from anywhere):
    python site/paper/build_paper.py [--src DIR] [--paper FILE] [--figures FILE] [--letter FILE] [--out FILE]

Defaults read  <src>/paper_v52.md (v5.2: PNG figures cited as **Figure N** (`figures/x.png`), no decision
letter); with --figures FILE pointing at a v3-style figures JSON the figures are drawn as SVG as before
and write      site/paper.html (one self-contained document; only MathJax and Google Fonts are external).

No third-party Python packages are needed.  The script ends with a fidelity report:
word tokens of the source against the generated article, table and reference counts.
"""
import argparse
import html
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_SRC = Path(r"D:\cargo-target\tmp\paper\v5")
MATHJAX = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js"
FONTS = ("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700"
         "&family=JetBrains+Mono:wght@400;500"
         "&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400;1,8..60,600&display=swap")
GITHUB = "https://github.com/JohnRiceML/gpu-cosmology-testbed"

esc = lambda s: html.escape(str(s), quote=True)


# ───────────────────────────── Markdown → HTML ─────────────────────────────

class Ctx:
    """Known cross-reference targets (filled by a pre-scan)."""
    def __init__(self):
        self.sections, self.tables, self.figs = set(), set(), set()


def smart_quotes(t):
    t = re.sub(r'(^|[\s(\[\u2013\u2014])"', '\\1\u201c', t)
    t = t.replace('"', '\u201d')
    t = re.sub(r"(^|[\s(\[])'(?=\w)", '\\1\u2018', t)
    return t.replace("'", '\u2019')


XREF = re.compile(r"(?<!their )(?<!paper\u2019s )\b(Sections?|Fig(?:ures?|s?\.?)|Tables?) (\d+(?:\.\d+)?[a-z]?)"
                  r"((?:(?:\u2013|, | and )\d+(?:\.\d+)?)*)")


def xref_target(kind, num, ctx):
    k = kind[0]
    if k == 'S' and num in ctx.sections:
        return '#sec-' + num.replace('.', '-')
    if k == 'T' and num in ctx.tables:
        return '#table-' + num
    if k == 'F' and num in ctx.figs:
        return '#fig-' + num
    return None


def xrefs(text, ctx):
    def rep(m):
        kind, first, rest = m.group(1), m.group(2), m.group(3)
        t = xref_target(kind, first, ctx)
        head = f'{kind} {first}'
        out = f'<a class="xref" href="{t}">{head}</a>' if t else head

        def one(n):
            tt = xref_target(kind, n.group(0), ctx)
            return f'<a class="xref" href="{tt}">{n.group(0)}</a>' if tt else n.group(0)
        return out + re.sub(r'\d+(?:\.\d+)?', one, rest)
    return XREF.sub(rep, text)


def inline(text, ctx=None, quotes=True):
    """Inline Markdown: $math$, `code`, **strong**, *em*, bare URLs, cross-references."""
    stash = []

    def keep(h):
        stash.append(h)
        return f'\x00{len(stash) - 1}\x00'
    text = re.sub(r'\$([^$\n]+)\$',
                  lambda m: keep('<span class="math">\\(' + html.escape(m.group(1), quote=False) + '\\)</span>'), text)
    text = re.sub(r'`([^`\n]+)`', lambda m: keep('<code>' + html.escape(m.group(1), quote=False) + '</code>'), text)
    text = re.sub(r'https?://[^\s<)]*[^\s<).,;]',
                  lambda m: keep(f'<a href="{esc(m.group(0))}" target="_blank" rel="noopener">{esc(m.group(0))}</a>'), text)
    if quotes:
        text = smart_quotes(text)
    text = html.escape(text, quote=False)
    text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'(?<![\w*])\*([^*\n]+?)\*(?![\w*])', r'<em>\1</em>', text)
    if ctx is not None:
        text = xrefs(text, ctx)
    return re.sub(r'\x00(\d+)\x00', lambda m: stash[int(m.group(1))], text)


def split_row(line):
    line = line.strip()
    if line.startswith('|'):
        line = line[1:]
    if line.endswith('|'):
        line = line[:-1]
    return [c.strip() for c in line.split('|')]


def parse_blocks(md):
    """Very small block parser: headings, display math, pipe tables, lists, paragraphs."""
    blocks, para = [], []

    def flush():
        if para:
            blocks.append({'t': 'p', 'lines': para[:]})
            para.clear()
    lines = md.replace('\r\n', '\n').split('\n')
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s:
            flush()
        elif re.match(r'#{1,6} ', s):
            flush()
            m = re.match(r'(#{1,6}) (.*)', s)
            blocks.append({'t': 'h', 'level': len(m.group(1)), 'text': m.group(2).strip()})
        elif s.startswith('$$') and s.endswith('$$') and len(s) > 4:
            flush()
            blocks.append({'t': 'math', 'tex': s[2:-2].strip()})
        elif s.startswith('>'):
            flush()
            inner = []
            while i < len(lines) and lines[i].strip().startswith('>'):
                inner.append(re.sub(r'^>\s?', '', lines[i].strip()))
                i += 1
            i -= 1
            blocks.append({'t': 'quote', 'blocks': parse_blocks(chr(10).join(inner))})
        elif s.startswith('|'):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                rows.append(lines[i])
                i += 1
            i -= 1
            blocks.append({'t': 'table', 'rows': rows})
        elif re.match(r'[-*] ', s):
            flush()
            items = []
            while i < len(lines) and re.match(r'[-*] ', lines[i].strip()):
                items.append(lines[i].strip()[2:])
                i += 1
            i -= 1
            blocks.append({'t': 'ul', 'items': items})
        elif re.match(r'\d+\. ', s):
            flush()
            items = []
            while i < len(lines) and re.match(r'\d+\. ', lines[i].strip()):
                items.append(re.sub(r'^\d+\. ', '', lines[i].strip()))
                i += 1
            i -= 1
            blocks.append({'t': 'ol', 'items': items})
        else:
            para.append(s)
        i += 1
    flush()
    return blocks


def block_raw(b):
    if b['t'] == 'p':
        return ' '.join(b['lines'])
    if b['t'] in ('ul', 'ol'):
        return ' '.join(b['items'])
    if b['t'] == 'h':
        return b['text']
    if b['t'] == 'table':
        return ' '.join(b['rows'])
    if b['t'] == 'quote':
        return ' '.join(block_raw(q) for q in b['blocks'])
    return ''


def table_html(rows, ctx):
    head = split_row(rows[0])
    body = [split_row(r) for r in rows[2:]]
    o = ['<div class="table-scroll" tabindex="0"><table><thead><tr>']
    o += [f'<th scope="col">{inline(c, None)}</th>' for c in head]
    o.append('</tr></thead><tbody>')
    for r in body:
        o.append('<tr>' + ''.join(f'<td>{inline(c, None)}</td>' for c in r) + '</tr>')
    o.append('</tbody></table></div>')
    return ''.join(o)


def slug(s):
    return re.sub(r'[^a-z0-9]+', '-', s.lower()).strip('-')


def heading_info(text):
    m = re.match(r'(\d+(?:\.\d+)?) (.+)$', text)
    if m:
        return m.group(1), m.group(2), 'sec-' + m.group(1).replace('.', '-')
    return None, text, slug(text)


def figure_numbers(raw):
    nums = []
    for m in re.finditer(r'\bFig(?:ures?|s?\.?) (\d+)((?:(?:\u2013|, | and )\d+)*)', raw):
        nums.append(int(m.group(1)))
        nums += [int(x) for x in re.findall(r'\d+', m.group(2))]
    return nums


FIGCAP = re.compile(r'^\*\*Figure (\d+)\*\* \(`([^`]+)`\)\. (.*)$', re.S)
IMG = re.compile(r'^!\[[^\]]*\]\(([^)]+)\)$')


def png_figures(md, ctx, prefix='paper/'):
    """v5.1 manuscripts: '**Figure N** (`figures/x.png`). caption' followed by '![Figure N](figures/x.png)'.
    Returns ({n: figure html}, md without those caption/image paragraphs); figures are placed where first cited."""
    paras = re.split(r'\n\s*\n', md.replace('\r\n', '\n'))
    figs, keep = {}, []
    i = 0
    while i < len(paras):
        p = paras[i].strip()
        m = FIGCAP.match(p)
        nxt = paras[i + 1].strip() if i + 1 < len(paras) else ''
        mi = IMG.match(nxt)
        if m and mi:
            n, src = m.group(1), mi.group(1)
            figs[int(n)] = (f'<figure class="fig figpng" id="fig-{n}">'
                            f'<a href="{esc(prefix + src)}" target="_blank" rel="noopener">'
                            f'<img src="{esc(prefix + src)}" alt="Figure {n}" loading="lazy" decoding="async"></a>'
                            f'<figcaption><b>Figure {n}.</b> {inline(" ".join(m.group(3).split()), ctx)}</figcaption></figure>')
            i += 2
            continue
        keep.append(paras[i])
        i += 1
    return figs, '\n\n'.join(keep)


def convert_paper(md, figs_html):
    """Returns dict(title, byline, revision, body, toc, counts).  figs_html: {n: html}."""
    blocks = parse_blocks(md)
    ctx = Ctx()
    ctx.figs = {str(n) for n in figs_html}
    for b in blocks:
        if b['t'] == 'h':
            num, _, _ = heading_info(b['text'])
            if num:
                ctx.sections.add(num)
        if b['t'] == 'p':
            m = re.match(r'Table (\d+[a-z]?)\. ', b['lines'][0])
            if m:
                ctx.tables.add(m.group(1))

    title = byline = revision = None
    out, toc, placed = [], [], set()
    n_tables = n_refs = n_eq = 0
    in_refs = False
    section_open = False
    i = 0
    pending_figs = []

    def emit_figs():
        while pending_figs:
            out.append(figs_html[pending_figs.pop(0)])

    while i < len(blocks):
        b = blocks[i]
        t = b['t']
        cited = [n for n in figure_numbers(block_raw(b)) if n in figs_html and n not in placed]
        for n in cited:
            placed.add(n)
        defer = False
        if t == 'h':
            lvl, (num, text, hid) = b['level'], heading_info(b['text'])
            if lvl == 1:
                title = text
            else:
                in_refs = (text == 'References')
                numspan = f'<span class="secno">{num}</span> ' if num else ''
                if lvl == 2:
                    if section_open:
                        out.append('</section>')
                    cls = ' class="' + hid + '"' if not num else ''
                    out.append(f'<section{cls} aria-labelledby="{hid}">')
                    section_open = True
                    toc.append({'id': hid, 'num': num, 'html': inline(text), 'sub': []})
                elif lvl == 3 and toc:
                    toc[-1]['sub'].append({'id': hid, 'num': num, 'html': inline(text)})
                out.append(f'<h{lvl} id="{hid}">{numspan}{inline(text)}</h{lvl}>')
        elif t == 'quote':
            inner = []
            for q in b['blocks']:
                if q['t'] == 'p':
                    inner.append(f'<p>{inline(" ".join(q["lines"]), ctx)}</p>')
                elif q['t'] in ('ul', 'ol'):
                    tag = q['t']
                    inner.append(f'<{tag}>' + ''.join(f'<li>{inline(x, ctx)}</li>' for x in q['items']) + f'</{tag}>')
            out.append('<aside class="box">' + ''.join(inner) + '</aside>')
        elif t == 'math':
            n_eq += 1
            out.append('<div class="eq" tabindex="0">\\[' + html.escape(b['tex'], quote=False) + '\\]</div>')
        elif t == 'table':
            n_tables += 1
            out.append('<figure class="tbl">' + table_html(b['rows'], ctx) + '</figure>')
        elif t == 'ul':
            if in_refs:
                n_refs += len(b['items'])
                out.append('<ol class="refs">' + ''.join(f'<li>{ref_html(x)}</li>' for x in b['items']) + '</ol>')
            else:
                out.append('<ul>' + ''.join(f'<li>{inline(x, ctx)}</li>' for x in b['items']) + '</ul>')
        elif t == 'ol':
            out.append('<ol class="num">' + ''.join(f'<li>{inline(x, ctx)}</li>' for x in b['items']) + '</ol>')
        elif t == 'p':
            raw = ' '.join(b['lines'])
            mt = re.match(r'Table (\d+[a-z]?)\. (.*)$', raw, re.S)
            nxt = blocks[i + 1] if i + 1 < len(blocks) else None
            if title and byline is None and not section_open:
                byline = inline(raw)
            elif raw.startswith('**Revision note.**') and not section_open:
                revision = inline(raw[len('**Revision note.**'):].strip(), ctx)
            elif mt and nxt and nxt['t'] == 'table':
                n_tables += 1
                out.append(f'<figure class="tbl" id="table-{mt.group(1)}"><figcaption><b>Table {mt.group(1)}.</b> '
                           f'{inline(mt.group(2), ctx)}</figcaption>{table_html(nxt["rows"], ctx)}</figure>')
                cited += [n for n in figure_numbers(block_raw(nxt)) if n in figs_html and n not in placed]
                placed.update(cited)
                i += 1
            else:
                out.append(f'<p>{inline(raw, ctx)}</p>')
                # a figure cited just before "Table N. caption + table" goes after that table
                if (cited and nxt and nxt['t'] == 'p' and re.match(r'Table \d+\. ', nxt['lines'][0])
                        and i + 2 < len(blocks) and blocks[i + 2]['t'] == 'table'):
                    defer = True
        pending_figs += cited
        if not defer:
            emit_figs()
        i += 1
    emit_figs()
    if section_open:
        out.append('</section>')
    missing = set(figs_html) - placed
    if missing:
        print('note: figures never cited in the text, placed before the first unnumbered section after the body:', sorted(missing))
        at = next((k for k, h in enumerate(out) if re.match(r'<section class="[a-z-]+"', h) and k > len(out) // 2), len(out))
        for n in sorted(missing, reverse=True):
            out.insert(at, figs_html[n])
    return dict(title=title, byline=byline, revision=revision, body='\n'.join(out), toc=toc,
                counts=dict(tables=n_tables, refs=n_refs, equations=n_eq))


def ref_html(item):
    h = inline(item, None, quotes=True)
    h = re.sub(r'arXiv:([A-Za-z\-]+/\d{7}|\d{4}\.\d{4,5})',
               r'<a class="arxiv" href="https://arxiv.org/abs/\1" target="_blank" rel="noopener">arXiv:\1</a>', h)
    h = re.sub(r'doi:(10\.\d{4,9}/[^\s)]+)',
               r'<a class="doi" href="https://doi.org/\1" target="_blank" rel="noopener">doi:\1</a>', h)
    return h


def convert_letter(md):
    """Decision letter: same converter, hard line breaks kept, headings demoted, no cross-links."""
    blocks = parse_blocks(md)
    out, n_tables = [], 0
    for b in blocks:
        t = b['t']
        if t == 'h':
            if b['level'] <= 2:
                continue  # "Decision letter" itself is the <summary>
            out.append(f'<h3 class="letter-h">{inline(b["text"])}</h3>')
        elif t == 'p':
            out.append('<p>' + '<br>'.join(inline(x) for x in b['lines']) + '</p>')
        elif t == 'table':
            n_tables += 1
            out.append('<figure class="tbl wrap">' + table_html(b['rows'], None) + '</figure>')
        elif t == 'ul':
            out.append('<ul>' + ''.join(f'<li>{inline(x)}</li>' for x in b['items']) + '</ul>')
        elif t == 'ol':
            out.append('<ol class="num">' + ''.join(f'<li>{inline(x)}</li>' for x in b['items']) + '</ol>')
        elif t == 'math':
            out.append('<div class="eq">\\[' + html.escape(b['tex'], quote=False) + '\\]</div>')
    return '\n'.join(out), n_tables


# ───────────────────────────── label typography ─────────────────────────────
SUB0, SUB1, SUP0, SUP1 = '\x01', '\x02', '\x03', '\x04'
PATH_RE = re.compile(r'(?:[\w\-]+/)*(?:[\w\-*]|\{[\d,]+\})+\.(?:py|csv|json)\b|\by_guides\b')


def pretty_marks(s):
    """Plain data-file label → text with private sub/superscript markers and proper symbols."""
    s = s.replace('Stuecker', 'St\u00fccker').replace('P3M', 'P\u00b3M').replace('+-', '\u00b1')
    s = s.replace('log10', 'log' + SUB0 + '10' + SUB1)
    s = s.replace('lambda_hm', '\u03bb' + SUB0 + 'hm' + SUB1)
    s = re.sub(r'\b([MRNmrk])_(peak,WDM|peak,CDM|hm|peak|p|q|sub|FoF|s|cut|WDM|CDM)\b',
               lambda m: m.group(1) + SUB0 + m.group(2) + SUB1, s)
    s = re.sub(r'\b([MR])(20|50|80)\b', lambda m: m.group(1) + SUB0 + m.group(2) + SUB1, s)
    s = s.replace('^(1/d)', SUP0 + '1/d' + SUP1).replace('2048^2', '2048\u00b2')
    s = re.sub(r'(?<=\d)-(?=\d)', '\u2013', s)
    s = re.sub(r'(?<![\w.\u2013])-(?=\d)', '\u2212', s)
    s = re.sub(r'(?<=\w) x (?=\d)', ' \u00d7 ', s)
    s = re.sub(r'(?<=\w) / (?=\d)', ' / ', s)
    return s


def pretty_html(s):
    stash = []

    def keep(m):
        stash.append('<code>' + esc(m.group(0)) + '</code>')
        return f'\x00{len(stash) - 1}\x00'
    s = PATH_RE.sub(keep, s)
    s = html.escape(pretty_marks(s), quote=False)
    s = s.replace(SUB0, '<sub>').replace(SUB1, '</sub>').replace(SUP0, '<sup>').replace(SUP1, '</sup>')
    return re.sub(r'\x00(\d+)\x00', lambda m: stash[int(m.group(1))], s)


def pretty_svg(s, size=12):
    """Text content for an SVG <text>: sub/superscripts as shifted tspans (works in all browsers)."""
    s = pretty_marks(s)
    parts = re.split('([\x01\x02\x03\x04])', s)
    out, mode, shift = [], None, 0.0
    small = round(size * 0.74, 1)
    for p in parts:
        if p == SUB0:
            mode = 'sub'
        elif p == SUP0:
            mode = 'sup'
        elif p in (SUB1, SUP1):
            mode = None
        elif p:
            if mode:
                dy = size * 0.28 if mode == 'sub' else -size * 0.38
                out.append(f'<tspan dy="{dy - shift:.1f}" font-size="{small}">{esc(p)}</tspan>')
                shift = dy
            else:
                if shift:
                    out.append(f'<tspan dy="{-shift:.1f}">{esc(p)}</tspan>')
                    shift = 0.0
                else:
                    out.append(esc(p))
    return ''.join(out)


def pretty_plain(s):
    return re.sub('[\x01\x02\x03\x04]', '', pretty_marks(s))


# ───────────────────────────── SVG figures ─────────────────────────────
W = 680


def num(v):
    return ('%.4g' % v)


class Scale:
    def __init__(self, lo, hi, p0, p1, log=False):
        self.lo, self.hi, self.p0, self.p1, self.log = lo, hi, p0, p1, log

    def __call__(self, v):
        if self.log:
            t = (math.log10(v) - math.log10(self.lo)) / (math.log10(self.hi) - math.log10(self.lo))
        else:
            t = (v - self.lo) / (self.hi - self.lo)
        return self.p0 + t * (self.p1 - self.p0)

    def clamp(self, v):
        return min(max(v, self.lo), self.hi)


def log_minor(lo, hi):
    out = []
    d = math.floor(math.log10(lo))
    while 10 ** d <= hi:
        for k in range(1, 10):
            v = k * 10 ** d
            if lo <= v <= hi:
                out.append(v)
        d += 1
    return out


def marker(shape, x, y, cls, r=4.2):
    if shape == 'circle':
        return f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="{r}"/>'
    if shape == 'square':
        q = r * 0.9
        return f'<rect class="{cls}" x="{x - q:.1f}" y="{y - q:.1f}" width="{2 * q:.1f}" height="{2 * q:.1f}"/>'
    if shape == 'triangle':
        q = r * 1.2
        return (f'<path class="{cls}" d="M{x:.1f} {y - q:.1f}L{x + q:.1f} {y + q * 0.8:.1f}'
                f'L{x - q:.1f} {y + q * 0.8:.1f}Z"/>')
    if shape == 'diamond':
        q = r * 1.25
        return f'<path class="{cls}" d="M{x:.1f} {y - q:.1f}L{x + q:.1f} {y:.1f}L{x:.1f} {y + q:.1f}L{x - q:.1f} {y:.1f}Z"/>'
    raise ValueError(shape)


def mk_class(st):
    return 'mk ' + ('f' if st.get('filled', True) else 'o')


def vwhisker(x, ylo, yhi, ys, cap=3.5):
    """Vertical error bar in data units, clamped to the axis range (cap omitted where clamped)."""
    a, b = ys.clamp(ylo), ys.clamp(yhi)
    o = f'<line class="wh" x1="{x:.1f}" x2="{x:.1f}" y1="{ys(a):.1f}" y2="{ys(b):.1f}"/>'
    for v, raw in ((a, ylo), (b, yhi)):
        if v == raw:
            o += f'<line class="wh" x1="{x - cap:.1f}" x2="{x + cap:.1f}" y1="{ys(v):.1f}" y2="{ys(v):.1f}"/>'
    return o


def hwhisker(y, xlo, xhi, xs, cap=3.5):
    a, b = xs.clamp(xlo), xs.clamp(xhi)
    o = f'<line class="wh" x1="{xs(a):.1f}" x2="{xs(b):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
    for v, raw in ((a, xlo), (b, xhi)):
        if v == raw:
            o += f'<line class="wh" x1="{xs(v):.1f}" x2="{xs(v):.1f}" y1="{y - cap:.1f}" y2="{y + cap:.1f}"/>'
    return o


def tip(series_label, lines):
    h = '<b>' + pretty_html(series_label) + '</b>' + ''.join('<br>' + l for l in lines)
    return esc(h)


def point(x, y, st, tip_attr, extra=''):
    cls = 'pt ' + st['color'] + (' faint' if st.get('faint') else '')
    return (f'<g class="{cls}" data-tip="{tip_attr}">{extra}{marker(st["shape"], x, y, mk_class(st))}'
            f'<circle class="hit" cx="{x:.1f}" cy="{y:.1f}" r="10"/></g>')


def svg_wrap(fid, h, title, desc, inner):
    return (f'<svg viewBox="0 0 {W} {h}" width="{W}" height="{h}" role="img" aria-labelledby="{fid}-t {fid}-d" '
            f'xmlns="http://www.w3.org/2000/svg"><title id="{fid}-t">{esc(title)}</title>'
            f'<desc id="{fid}-d">{esc(desc)}</desc><g><title></title>{inner}</g></svg>')


def describe(f, extra=''):
    labs = '; '.join(pretty_plain(s['label']) for s in f['series'])
    return (f"{extra}Horizontal axis: {pretty_plain(f['x_label'])} ({f['x_scale']}). "
            f"Vertical axis: {pretty_plain(f['y_label'])} ({f['y_scale']}). Series: {labs}.")


def legend_item(st, label):
    if st['shape'] == 'line':
        sw = f'<line class="ln {st["color"]}" x1="1" x2="23" y1="7" y2="7"/>'
    elif st['shape'] == 'step':
        sw = (f'<rect class="area {st["color"]}" x="1" y="2" width="22" height="10"/>' if st.get('area') else '') + \
             f'<path class="ln {st["color"]}" d="M1 11H8V3H16V8H23"/>'
    else:
        sw = f'<g class="pt {st["color"]}{" faint" if st.get("faint") else ""}">{marker(st["shape"], 12, 7, mk_class(st), 4)}</g>'
    return (f'<li><svg class="sw" viewBox="0 0 24 14" width="24" height="14" aria-hidden="true">{sw}</svg>'
            f'<span>{pretty_html(label)}</span></li>')


def axes_xy(xs, ys, xt, yt, xlabel, ylabel, h, xminor=(), hline=None, bottom=None):
    """Horizontal grid, bottom axis with ticks, tick labels, axis titles."""
    L, R = xs.p0, xs.p1
    T, B = ys.p1, ys.p0
    o = []
    for v, lab in yt:
        y = ys(v)
        o.append(f'<line class="grid" x1="{L}" x2="{R}" y1="{y:.1f}" y2="{y:.1f}"/>'
                 f'<text class="tk" x="{L - 8}" y="{y + 4:.1f}" text-anchor="end">{lab}</text>')
    if hline is not None:
        o.append(f'<line class="ref" x1="{L}" x2="{R}" y1="{ys(hline):.1f}" y2="{ys(hline):.1f}"/>')
    o.append(f'<line class="axis" x1="{L}" x2="{R}" y1="{B}" y2="{B}"/>')
    for v in xminor:
        o.append(f'<line class="axis" x1="{xs(v):.1f}" x2="{xs(v):.1f}" y1="{B}" y2="{B + 3}"/>')
    for v, lab in xt:
        x = xs(v)
        o.append(f'<line class="axis" x1="{x:.1f}" x2="{x:.1f}" y1="{B}" y2="{B + 6}"/>'
                 f'<text class="tk" x="{x:.1f}" y="{B + 20}" text-anchor="middle">{lab}</text>')
    o.append(f'<text class="al" x="{(L + R) / 2:.1f}" y="{(bottom or h) - 6}" text-anchor="middle">{pretty_svg(xlabel)}</text>')
    o.append(f'<text class="al" transform="translate(14 {(T + B) / 2:.1f}) rotate(-90)" text-anchor="middle">{pretty_svg(ylabel)}</text>')
    return ''.join(o)


def gl(vals):
    return [(v, '%g' % v) for v in vals]


def style_for_massdef(label):
    st = {'filled': True, 'faint': 'seed 2' in label}
    if label.startswith('SUBFIND'):
        st.update(shape='circle', color='c1', order=3, dodge=True)
    elif label.startswith('matched'):
        st.update(shape='circle', color='c2', filled=False, order=4, dodge=True)
    elif label.startswith('FoF'):
        st.update(shape='square', color='c3', order=1, dodge=True)
    elif label.startswith('exclusive'):
        st.update(shape='triangle', color='c4', order=2)
    else:
        st.update(shape='line', color='cn', order=0)
    return st


def chart_xy(f, fid, styles, xr, yr, xt, yt, h=400, hline=None, tip_names=None):
    L, R, T, B = 56, 14, 14, 50
    xs = Scale(xr[0], xr[1], L, W - R, log=f['x_scale'] == 'log')
    ys = Scale(yr[0], yr[1], h - B, T, log=f['y_scale'] == 'log')
    xminor = log_minor(*xr) if xs.log else ()
    body = [axes_xy(xs, ys, xt, yt, f['x_label'], f['y_label'], h, xminor, hline)]
    xn, yn = tip_names or (pretty_html(f['x_label']), pretty_html(f['y_label']))
    for st, s in sorted(zip(styles, f['series']), key=lambda p: p[0].get('order', 0)):
        if st['shape'] == 'line':
            pts = ' '.join(f'{xs(x):.1f},{ys(ys.clamp(y)):.1f}' for x, y in zip(s['x'], s['y']) if xr[0] <= x <= xr[1])
            body.append(f'<polyline class="ln {st["color"]}" points="{pts}"/>')
            continue
        dx = (2.6 if st.get('faint') else -2.6) if st.get('dodge') and st.get('paired') else 0
        yerr = s.get('yerr') or [0] * len(s['x'])
        xerr = s.get('xerr') or [0] * len(s['x'])
        for x, y, e, ex in zip(s['x'], s['y'], yerr, xerr):
            if y is None or not (yr[0] <= y <= yr[1]):
                continue
            px, py = xs(x) + dx, ys(y)
            extra = ''
            if e:
                extra += vwhisker(px, y - e, y + e, ys)
            if ex:
                extra += hwhisker(py, x - ex, x + ex, xs)
            l1 = f'{xn} = {num(x)}' + (f' (bin {num(x - ex)}\u2013{num(x + ex)})' if ex else '')
            l2 = f'{yn} = {num(y)}' + (f' \u00b1 {num(e)}' if e else '')
            body.append(point(px, py, st, tip(s['label'], [l1, l2]), extra))
    svg = svg_wrap(fid, h, f['title'], describe(f), ''.join(body))
    leg = '<ul class="legend">' + ''.join(legend_item(st, s['label']) for st, s in zip(styles, f['series'])) + '</ul>'
    return svg, leg


def fig_massdef(f, fid, xr, yr, yt):
    styles = [style_for_massdef(s['label']) for s in f['series']]
    # a seed-1 / seed-2 pair of the same kind is dodged sideways so that the whiskers stay readable
    kinds = {}
    for st, s in zip(styles, f['series']):
        kinds.setdefault(s['label'].split(',')[0], []).append(st)
    for group in kinds.values():
        if len(group) > 1:
            for st in group:
                st['paired'] = True
    span = math.log10(xr[1] / xr[0])
    majors = [v for v in log_minor(*xr) if ('%e' % v)[0] in ('1', '3' if span < 3.5 else '1')]
    return chart_xy(f, fid, styles, xr, yr, gl(majors), gl(yt), hline=1.0)


def fig_force(f, fid):
    styles = [dict(shape='circle', color='c1', filled=True, order=2),
              dict(shape='triangle', color='c2', filled=False, order=1)]
    return chart_xy(f, fid, styles, (0.4, 14), (0.08, 5), gl([0.5, 1, 2, 5, 10]), gl([0.1, 0.2, 0.5, 1, 2, 5]),
                    h=360, tip_names=('r', 'error (per cent)'))


def fig_hist(f, fid):
    h = 380
    hist = [s for s in f['series'] if s['style'] == 'steps']
    med = [s for s in f['series'] if s['style'] != 'steps'][0]
    styles = [dict(shape='step', color='c1'), dict(shape='step', color='c4'), dict(shape='step', color='cn', area=True)]
    L, R1, T, B = 52, 408, 14, 64
    xs = Scale(-1.0, 1.0, L, R1)
    ymax = 0.55
    ys = Scale(0, ymax, h - B, T)
    body = [axes_xy(xs, ys, gl([-1, -0.5, 0, 0.5, 1]), gl([0, 0.1, 0.2, 0.3, 0.4, 0.5]),
                    f['x_label'], f['y_label'], h, bottom=h - 22)]
    body.append(f'<line class="ref" x1="{xs(0):.1f}" x2="{xs(0):.1f}" y1="{T}" y2="{h - B}"/>')
    order = [2, 1, 0]
    for k in order:
        s, st = hist[k], styles[k]
        half = (s['x'][1] - s['x'][0]) / 2
        d = f'M{xs(s["x"][0] - half):.1f} {ys(0):.1f}'
        for x, y in zip(s['x'], s['y']):
            d += f'V{ys(y):.1f}H{xs(x + half):.1f}'
        d += f'V{ys(0):.1f}'
        if st.get('area'):
            body.append(f'<path class="area {st["color"]}" d="{d}Z"/>')
        body.append(f'<path class="ln {st["color"]}" d="{d}"/>')
    # medians: horizontal dot plot (the "inset, categorical x" series)
    PL, PR = 566, W - 14
    vx = Scale(0.9, 1.7, PL, PR)
    rows = len(med['x'])
    rh = (h - B - T - 16) / rows
    for v in (1.0, 1.2, 1.4, 1.6):
        x = vx(v)
        body.append(f'<line class="{"ref" if v == 1.0 else "grid"}" x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{h - B}"/>'
                    f'<line class="axis" x1="{x:.1f}" x2="{x:.1f}" y1="{h - B}" y2="{h - B + 6}"/>'
                    f'<text class="tk" x="{x:.1f}" y="{h - B + 20}" text-anchor="middle">{"%.1f" % v}</text>')
    body.append(f'<line class="axis" x1="{PL}" x2="{PR}" y1="{h - B}" y2="{h - B}"/>')
    cap = pretty_marks(med['label'])
    cut = cap.index(' (')
    body.append(f'<text class="al" x="{PR}" y="{h - 22}" text-anchor="end">{pretty_svg(med["label"][:med["label"].index(" (")])}</text>')
    body.append(f'<text class="al" x="{PR}" y="{h - 6}" text-anchor="end">{esc(cap[cut + 1:])}</text>')
    for r, (lab, y, e) in enumerate(zip(med['x'], med['y'], med['yerr'])):
        cy = T + 8 + rh * (r + 0.5)
        color = 'cn' if 'CDM' in lab else ('c4' if 'seed 2' in lab else 'c1')
        st = dict(shape='circle' if '3000' not in lab else 'diamond', color=color, filled=True)
        body.append(f'<text class="tk" x="{PL - 10}" y="{cy + 4:.1f}" text-anchor="end">{pretty_svg(lab.replace("=", " = "), 11.5)}</text>')
        extra = hwhisker(cy, y - e, y + e, vx) if e else ''
        body.append(point(vx(y), cy, st, tip(lab.replace('=', ' = '), [f'median ratio = {num(y)}' + (f' \u00b1 {num(e)}' if e else '')]), extra))
    svg = svg_wrap(fid, h, f['title'], describe(f, 'Left: step histograms. Right: the medians with error bars. '), ''.join(body))
    leg = '<ul class="legend">' + ''.join(legend_item(st, s['label']) for st, s in zip(styles, hist)) + '</ul>'
    return svg, leg


def fig_quantiles(f, fid):
    cats = f['series'][0]['x']
    styles = [dict(shape='circle', color='c2', filled=True), dict(shape='square', color='c1', filled=True),
              dict(shape='triangle', color='c4', filled=True)]
    L, R, T, rh, gap = 262, 16, 12, 31, 12
    n2d = sum(1 for c in cats if c.startswith('2D'))
    h = T + rh * len(cats) + gap + 52
    B = h - 52
    lo, hi = f.get('y_range', [0.3, 3.0])
    vx = Scale(lo, hi, L, W - R, log=True)
    body = []
    for v in log_minor(lo, hi):
        lab = v in (0.3, 0.5, 1, 2, 3) or abs(v - 0.3) < 1e-9 or abs(v - 0.5) < 1e-9
        cls = 'ref' if abs(v - 1) < 1e-9 else 'grid'
        if lab:
            body.append(f'<line class="{cls}" x1="{vx(v):.1f}" x2="{vx(v):.1f}" y1="{T}" y2="{B}"/>'
                        f'<line class="axis" x1="{vx(v):.1f}" x2="{vx(v):.1f}" y1="{B}" y2="{B + 6}"/>'
                        f'<text class="tk" x="{vx(v):.1f}" y="{B + 20}" text-anchor="middle">{"%g" % round(v, 6)}</text>')
        else:
            body.append(f'<line class="axis" x1="{vx(v):.1f}" x2="{vx(v):.1f}" y1="{B}" y2="{B + 3}"/>')
    body.append(f'<line class="axis" x1="{L}" x2="{W - R}" y1="{B}" y2="{B}"/>')
    body.append(f'<text class="al" x="{(L + W - R) / 2:.1f}" y="{h - 6}" text-anchor="middle">{pretty_svg(f["y_label"])}</text>')
    for r, cat in enumerate(cats):
        cy = T + rh * (r + 0.5) + (gap if r >= n2d else 0)
        vals = [s['y'][r] for s in f['series']]
        have = [v for v in vals if v is not None]
        body.append(f'<text class="tk rowlab" x="{L - 12}" y="{cy + 4:.1f}" text-anchor="end">{pretty_svg(cat, 11.5)}</text>')
        body.append(f'<line class="span" x1="{vx(min(have)):.1f}" x2="{vx(max(have)):.1f}" y1="{cy:.1f}" y2="{cy:.1f}"/>')
        for st, s, v in zip(styles, f['series'], vals):
            if v is not None:
                body.append(point(vx(v), cy, st, tip(cat, [pretty_html(s['label'].split(' (')[0]) + f' = {num(v)}'])))
    svg = svg_wrap(fid, h, f['title'], describe(f, 'Dot plot with one row per measurement and a logarithmic value axis. '), ''.join(body))
    leg = '<ul class="legend">' + ''.join(legend_item(st, s['label']) for st, s in zip(styles, f['series'])) + '</ul>'
    return svg, leg


def wrap_words(s, width=13):
    lines, cur = [], ''
    for w in s.split(' '):
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + ' ' + w).strip()
    lines.append(cur)
    return lines


def fig_convergence(f, fid):
    h = 410
    L, R, T, B = 52, 12, 14, 70
    cats = f['series'][0]['x']
    styles = [dict(shape='circle', color='c1', filled=True), dict(shape='circle', color='c1', filled=False),
              dict(shape='diamond', color='c2', filled=True), dict(shape='triangle', color='c4', filled=True),
              dict(shape='square', color='c3', filled=True), dict(shape='square', color='c3', filled=False)]
    lo, hi = f['y_range']
    ys = Scale(lo, hi, h - B, T, log=True)
    cw = (W - R - L) / len(cats)
    body = []
    g = f.get('y_guides', [])
    if len(g) >= 2:
        body.append(f'<rect class="band" x="{L}" width="{W - R - L}" y="{ys(max(g)):.1f}" height="{ys(min(g)) - ys(max(g)):.1f}"/>')
    for v in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5):
        if lo <= v <= hi:
            y = ys(v)
            cls = 'ref' if v in g and v != 1.0 else ('axis' if v == 1.0 else 'grid')
            body.append(f'<line class="{cls}" x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}"/>'
                        f'<text class="tk" x="{L - 8}" y="{y + 4:.1f}" text-anchor="end">{"%g" % v}</text>')
    body.append(f'<line class="axis" x1="{L}" x2="{W - R}" y1="{h - B}" y2="{h - B}"/>')
    for c, cat in enumerate(cats):
        cx = L + cw * (c + 0.5)
        if c:
            body.append(f'<line class="grid" x1="{L + cw * c:.1f}" x2="{L + cw * c:.1f}" y1="{T}" y2="{h - B}"/>')
        for k, line in enumerate(wrap_words(pretty_marks(cat))):
            body.append(f'<text class="tk" x="{cx:.1f}" y="{h - B + 18 + 14 * k}" text-anchor="middle">{esc(line)}</text>')
    body.append(f'<text class="al" transform="translate(14 {(T + h - B) / 2:.1f}) rotate(-90)" text-anchor="middle">{pretty_svg(f["y_label"])}</text>')
    n = len(f['series'])
    step = min(14.0, cw / (n + 1))
    for k, (st, s) in enumerate(zip(styles, f['series'])):
        for cat, y, e in zip(s['x'], s['y'], s['yerr']):
            cx = L + cw * (cats.index(cat) + 0.5) + (k - (n - 1) / 2) * step
            extra = vwhisker(cx, y - e, y + e, ys) if e else ''
            body.append(point(cx, ys(y), st, tip(s['label'], [esc(pretty_plain(cat)), f'variant / base = {num(y)} \u00b1 {num(e)}']), extra))
    svg = svg_wrap(fid, h, f['title'], describe(f, 'Shaded band: plus or minus 10 per cent. '), ''.join(body))
    leg = '<ul class="legend">' + ''.join(legend_item(st, s['label']) for st, s in zip(styles, f['series'])) + '</ul>'
    return svg, leg


def build_figures(data, ctx_for_caption):
    out = {}
    for f in data['figures']:
        n = int(re.match(r'fig(\d+)', f['id']).group(1))
        fid = f'fig-{n}'
        if n == 1:
            svg, leg = fig_massdef(f, fid, (0.045, 60), tuple(f['y_range']), [0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
        elif n == 2:
            svg, leg = fig_massdef(f, fid, (0.007, 48), tuple(f['y_range']), [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6])
        elif n == 3:
            svg, leg = fig_hist(f, fid)
        elif n == 4:
            svg, leg = fig_quantiles(f, fid)
        elif n == 5:
            svg, leg = fig_convergence(f, fid)
        elif n == 6:
            svg, leg = fig_force(f, fid)
        else:
            raise SystemExit(f'no renderer for {f["id"]}')
        cap = xrefs(pretty_html(f['caption']), ctx_for_caption)
        out[n] = (f'<figure class="fig" id="{fid}" data-extra>'
                  f'<p class="fig-title">{pretty_html(f["title"])}</p>'
                  f'<div class="fig-scroll" tabindex="0">{svg}</div>{leg}'
                  f'<figcaption><b>Figure {n}.</b> {cap}</figcaption></figure>')
    return out


# ───────────────────────────── page template ─────────────────────────────
LIGHT = """--bg:#ffffff;--bg-soft:#f5f5f7;--fg:#1d1d1f;--fg-soft:#3b3b41;--fg-muted:#6e6e73;--rule:#e2e2e6;
--grid:#ededf0;--axis:#a9a9b0;--accent:#0066cc;--accent-soft:rgba(0,102,204,.10);
--c1:#0066cc;--c2:#c2500c;--c3:#0a8468;--c4:#7a48c0;--cn:#77777e;--shadow:0 6px 24px rgba(0,0,0,.12);"""
DARK = """--bg:#0d0d0f;--bg-soft:#18181b;--fg:#f3f3f5;--fg-soft:#d2d2d7;--fg-muted:#98989f;--rule:#2b2b30;
--grid:#232327;--axis:#5d5d65;--accent:#4aa3ff;--accent-soft:rgba(74,163,255,.14);
--c1:#4aa3ff;--c2:#ff9755;--c3:#3ecfa5;--c4:#b896ff;--cn:#9a9aa2;--shadow:0 6px 24px rgba(0,0,0,.5);color-scheme:dark;"""

CSS = r"""
:root{__LIGHT__color-scheme:light;
--serif:"Source Serif 4","Source Serif Pro",Charter,"Iowan Old Style",Georgia,serif;
--sans:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
--mono:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
--bar-h:46px}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){__DARK__}}
:root[data-theme="dark"]{__DARK__}
*,*::before,*::after{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;text-size-adjust:100%;scroll-behavior:smooth}
@media (prefers-reduced-motion: reduce){html{scroll-behavior:auto}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:var(--serif);
font-size:clamp(1.0625rem,1rem + .25vw,1.125rem);line-height:1.62;font-optical-sizing:auto;
-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility;font-variant-numeric:oldstyle-nums proportional-nums}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline;text-underline-offset:3px}
a:focus-visible,button:focus-visible,summary:focus-visible,[tabindex]:focus-visible{outline:2px solid var(--accent);outline-offset:3px;border-radius:4px}
.progress{position:fixed;inset:0 0 auto 0;height:3px;z-index:60;pointer-events:none}
.progress span{display:block;height:100%;background:var(--accent);transform-origin:0 50%;transform:scaleX(0)}
.page{padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
.layout{max-width:44rem;margin:0 auto}
main{min-width:0}

/* top bar (narrow screens) */
.topbar{position:sticky;top:0;z-index:50;height:var(--bar-h);display:flex;align-items:center;gap:.75rem;
padding:0 max(16px,env(safe-area-inset-right,0px)) 0 max(16px,env(safe-area-inset-left,0px));
background:color-mix(in srgb,var(--bg) 86%,transparent);-webkit-backdrop-filter:saturate(180%) blur(14px);backdrop-filter:saturate(180%) blur(14px);
border-bottom:1px solid var(--rule);font-family:var(--sans);font-size:.8125rem}
.topbar button{all:unset;cursor:pointer;display:inline-flex;align-items:center;gap:.4rem;font-weight:600;color:var(--fg);padding:.4rem 0}
.topbar button svg{transition:transform .2s}
.topbar button[aria-expanded="true"] svg{transform:rotate(180deg)}
.topbar .here{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--fg-muted)}
.topbar a{color:var(--fg-muted);white-space:nowrap}

/* table of contents */
.toc{font-family:var(--sans);font-size:.8125rem;line-height:1.35}
.toc ol{list-style:none;margin:0;padding:0}
.toc a{display:flex;gap:.55em;padding:.32rem 0;color:var(--fg-muted);text-decoration:none}
.toc a:hover{color:var(--fg)}
.toc a.active{color:var(--accent)}
.toc .n{flex:none;min-width:1.1em;font-variant-numeric:tabular-nums;opacity:.75}
.toc ol ol{display:none;margin:.1rem 0 .35rem 1.65em;font-size:.78rem}
.toc ol ol .n{min-width:1.9em}
.toc li.current>ol{display:block}
.toc li.current>a{color:var(--fg);font-weight:600}
.toc li.current>a.active{color:var(--accent)}
.toc-title{margin:0 0 .6rem;font-size:.6875rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:var(--fg-muted)}
.toc .back{display:inline-flex;margin-bottom:1.4rem;color:var(--fg-muted)}
@media (max-width:1079.98px){
 .toc{position:fixed;top:var(--bar-h);left:0;right:0;z-index:49;max-height:min(72vh,34rem);overflow:auto;overscroll-behavior:contain;
  background:var(--bg);border-bottom:1px solid var(--rule);box-shadow:var(--shadow);
  padding:1rem max(16px,env(safe-area-inset-right,0px)) 1.25rem max(16px,env(safe-area-inset-left,0px));display:none}
 .toc.open{display:block}
 .toc .back,.toc-title{display:none}
 .toc a{padding:.45rem 0;font-size:.875rem}
 h2,h3,figure,.eq,#decision-letter{scroll-margin-top:calc(var(--bar-h) + 14px)}
}
@media (min-width:1080px){
 .topbar{display:none}
 .layout{max-width:none;display:grid;grid-template-columns:14rem minmax(0,44rem);column-gap:5rem;justify-content:center}
 .toc{position:sticky;top:0;align-self:start;max-height:100vh;overflow:auto;padding:3.6rem .5rem 2rem 0;scrollbar-width:thin}
 h2,h3,figure,.eq,#decision-letter{scroll-margin-top:28px}
}

/* masthead */
.masthead{padding:clamp(2.2rem,6vw,4.2rem) 0 0}
.eyebrow{font-family:var(--sans);font-size:.75rem;font-weight:600;letter-spacing:.09em;text-transform:uppercase;color:var(--fg-muted);margin:0 0 1.1rem}
h1{font-family:var(--sans);font-weight:700;font-size:clamp(1.85rem,1.2rem + 2.6vw,2.75rem);line-height:1.1;letter-spacing:-.022em;margin:0;text-wrap:balance}
.byline{font-family:var(--sans);font-size:.9375rem;color:var(--fg-soft);margin:1.4rem 0 0}
.links{display:flex;flex-wrap:wrap;align-items:center;gap:.5rem .6rem;margin:1.5rem 0 0;font-family:var(--sans);font-size:.875rem}
.links a,.links button{display:inline-flex;align-items:center;gap:.4em;padding:.42em .95em;border-radius:999px;border:1px solid var(--rule);
background:transparent;color:var(--fg);font:inherit;font-weight:500;cursor:pointer;text-decoration:none;transition:border-color .15s,background .15s}
.links a:hover,.links button:hover{border-color:var(--accent);color:var(--accent);text-decoration:none}
.links a.primary{background:var(--accent);border-color:var(--accent);color:#fff}
:root[data-theme="dark"] .links a.primary{color:#04121f}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]) .links a.primary{color:#04121f}}
.links a.primary:hover{color:#fff;filter:brightness(1.08)}
.links button{margin-left:auto;padding:.42em .6em;color:var(--fg-muted)}
.revision{margin:2.2rem 0 0;padding:1.1rem 1.25rem;background:var(--bg-soft);border-radius:14px;font-size:.89em;line-height:1.58;color:var(--fg-soft)}
.revision .lab{display:block;font-family:var(--sans);font-size:.6875rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:var(--fg-muted);margin-bottom:.4rem}
.frontis{margin:2.4rem 0 0}
.frontis .pair{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.frontis .pair div{position:relative}
.frontis img{display:block;width:100%;aspect-ratio:1;object-fit:cover;border-radius:10px;background:#000}
.frontis .pair span{position:absolute;left:.7rem;bottom:.55rem;font-family:var(--sans);font-size:.6875rem;font-weight:600;letter-spacing:.08em;color:#fff;text-shadow:0 1px 6px rgba(0,0,0,.8)}

/* article typography */
section{margin:0}
p{margin:0 0 1.15em;hanging-punctuation:first;text-wrap:pretty;overflow-wrap:break-word}
h2,h3{font-family:var(--sans);position:relative;text-wrap:balance}
h2{font-size:1.5rem;font-weight:700;line-height:1.2;letter-spacing:-.017em;margin:3.4em 0 .85em}
h3{font-size:1.09rem;font-weight:600;line-height:1.3;letter-spacing:-.008em;margin:2.5em 0 .7em}
h2+h3{margin-top:1.4em}
.secno{color:var(--fg-muted);font-weight:500;font-variant-numeric:tabular-nums;margin-right:.45em}
@media (min-width:1080px){.secno{position:absolute;right:100%;margin-right:.85rem;white-space:nowrap}}
section.abstract{margin-top:2.6rem;padding-top:2.2rem;border-top:1px solid var(--rule)}
section.abstract h2{font-size:.6875rem;font-weight:600;letter-spacing:.09em;text-transform:uppercase;color:var(--fg-muted);margin:0 0 .9rem}
section.abstract p{font-size:1.06em;line-height:1.6}
strong{font-weight:600}
code{font-family:var(--mono);font-size:.8em;background:var(--bg-soft);padding:.12em .36em;border-radius:5px;overflow-wrap:anywhere;font-variant-numeric:normal}
main ul,main ol.num{margin:0 0 1.2em;padding-left:1.35em}
main li{margin:0 0 .5em;padding-left:.2em}
main ul>li::marker{color:var(--fg-muted)}
main ol.num>li::marker{font-family:var(--sans);font-size:.85em;font-weight:600;color:var(--fg-muted);font-variant-numeric:tabular-nums}
a.xref{color:inherit;white-space:nowrap;text-decoration:underline;text-decoration-color:color-mix(in srgb,var(--accent) 45%,transparent);text-decoration-thickness:1px;text-underline-offset:3px}
a.xref:hover{color:var(--accent)}
mjx-container{color:inherit}
mjx-container[jax="SVG"][display="true"]{margin:0!important}
.eq{margin:1.5em 0;padding:.35em 0;overflow-x:auto;overflow-y:hidden;text-align:center;scrollbar-width:thin}
.math{white-space:nowrap}

/* tables */
figure{margin:2.2em 0}
figcaption{font-family:var(--sans);font-size:.8125rem;line-height:1.5;color:var(--fg-muted);font-variant-numeric:lining-nums}
figcaption b{color:var(--fg);font-weight:600}
figcaption code{font-size:.92em}
.tbl figcaption{margin-bottom:.7rem}
.table-scroll{overflow-x:auto;-webkit-overflow-scrolling:touch;border-top:1.5px solid var(--fg);border-bottom:1.5px solid var(--fg);scrollbar-width:thin}
table{border-collapse:collapse;width:100%;font-family:var(--sans);font-size:.84rem;line-height:1.4;font-variant-numeric:lining-nums tabular-nums}
th,td{text-align:left;padding:.55em 1.1em .55em 0;vertical-align:top;white-space:nowrap}
th:last-child,td:last-child{padding-right:.2em}
td:first-child,th:first-child{white-space:normal;min-width:8.5em}
thead th{font-weight:600;font-size:.78rem;color:var(--fg-soft);border-bottom:1px solid var(--fg);vertical-align:bottom}
tbody tr+tr td{border-top:1px solid var(--rule)}
.tbl.wrap td,.tbl.wrap th{white-space:normal}

/* figures */
.fig{margin:2.8em 0}
.box{margin:1.8em 0;padding:1rem 1.25rem;border:1px solid var(--rule);border-left:3px solid var(--fg-muted);border-radius:10px;background:var(--bg-soft);font-size:.95em}
.box p{margin:.4em 0}.box ul{margin:.4em 0 .2em}
.figpng img{display:block;width:100%;height:auto;border-radius:10px;background:#fff;border:1px solid var(--rule)}
.fig-title{font-family:var(--sans);font-size:.9375rem;font-weight:600;line-height:1.35;margin:0 0 .9rem;letter-spacing:-.005em}
.fig-scroll{overflow-x:auto;-webkit-overflow-scrolling:touch;scrollbar-width:thin}
.fig-scroll>svg{display:block;width:100%;min-width:560px;height:auto;overflow:visible}
.fig-scroll svg text{font-family:var(--sans);font-size:12px;fill:var(--fg-muted);font-variant-numeric:lining-nums tabular-nums}
.fig-scroll svg text.al{fill:var(--fg-soft);font-weight:500}
.fig-scroll svg text.rowlab{font-size:11.5px;fill:var(--fg-soft)}
.grid{stroke:var(--grid);stroke-width:1}
.axis{stroke:var(--axis);stroke-width:1}
.ref{stroke:var(--axis);stroke-width:1;stroke-dasharray:4 4}
.band{fill:var(--accent-soft)}
.span{stroke:var(--axis);stroke-width:1.5}
.c1{--c:var(--c1)}.c2{--c:var(--c2)}.c3{--c:var(--c3)}.c4{--c:var(--c4)}.cn{--c:var(--cn)}
.mk{stroke:var(--c);stroke-width:1.6}
.mk.f{fill:var(--c)}
.mk.o{fill:var(--bg)}
.wh{stroke:var(--c);stroke-width:1.2}
.pt.faint .mk.f{fill:color-mix(in srgb,var(--c) 42%,var(--bg));stroke:color-mix(in srgb,var(--c) 42%,var(--bg))}
.pt.faint .mk.o,.pt.faint .wh{stroke:color-mix(in srgb,var(--c) 50%,var(--bg))}
.ln{fill:none;stroke:var(--c);stroke-width:1.8;stroke-linejoin:round;stroke-linecap:round}
.area{fill:color-mix(in srgb,var(--c) 16%,transparent);stroke:none}
.hit{fill:transparent;stroke:none}
.pt{cursor:default}
.pt:hover .mk{stroke-width:2.6}
.legend{list-style:none;display:flex;flex-wrap:wrap;gap:.3rem 1.25rem;margin:.9rem 0 0;padding:0;font-family:var(--sans);font-size:.78rem;line-height:1.35;color:var(--fg-soft)}
.legend li{display:flex;align-items:center;gap:.45rem;margin:0;padding:0}
.legend .sw{flex:none;overflow:visible}
.fig figcaption{margin-top:.95rem;padding-top:.85rem;border-top:1px solid var(--rule)}
.tip{position:fixed;z-index:70;pointer-events:none;max-width:min(20rem,calc(100vw - 24px));padding:.5rem .7rem;border-radius:9px;background:var(--fg);color:var(--bg);
font-family:var(--sans);font-size:.75rem;line-height:1.45;box-shadow:var(--shadow);opacity:0;transform:translateY(3px);transition:opacity .12s,transform .12s;font-variant-numeric:tabular-nums}
.tip.on{opacity:1;transform:none}
.tip b{font-weight:600}

/* references */
.refs{list-style:none;margin:0;padding:0;font-size:.875em;line-height:1.5}
.refs li{margin:0 0 .6em;padding-left:1.7em;text-indent:-1.7em;overflow-wrap:break-word}
.refs a{font-family:var(--sans);font-size:.9em;white-space:nowrap}

/* review history */
.review{margin-top:4.5rem;padding-top:.5rem;border-top:1px solid var(--rule)}
details#decision-letter{border:1px solid var(--rule);border-radius:14px;background:var(--bg-soft)}
details#decision-letter>summary{list-style:none;cursor:pointer;display:flex;align-items:center;justify-content:space-between;gap:1rem;padding:1rem 1.25rem;font-family:var(--sans);font-weight:600;font-size:1rem}
details#decision-letter>summary::-webkit-details-marker{display:none}
details#decision-letter>summary svg{flex:none;color:var(--fg-muted);transition:transform .2s}
details#decision-letter[open]>summary svg{transform:rotate(180deg)}
details#decision-letter[open]>summary{border-bottom:1px solid var(--rule)}
.letter{padding:1.4rem 1.25rem .6rem;font-size:.93em}
.letter-h{margin:2em 0 .7em;font-size:1rem}
.letter code,.revision code{background:var(--bg)}
footer{max-width:44rem;margin:5rem auto 0;padding:1.6rem 0 3.5rem;border-top:1px solid var(--rule);font-family:var(--sans);font-size:.78rem;color:var(--fg-muted);display:flex;flex-wrap:wrap;gap:.4rem 1.4rem}
@media (min-width:1080px){footer{max-width:63rem}}
"""

JS = r"""
(function(){
  var root=document.documentElement;
  function effDark(){var t=root.getAttribute('data-theme');return t?t==='dark':matchMedia('(prefers-color-scheme: dark)').matches}
  var tb=document.getElementById('theme');
  if(tb)tb.addEventListener('click',function(){var t=effDark()?'light':'dark';root.setAttribute('data-theme',t);try{localStorage.setItem('paper-theme',t)}catch(e){}});

  // reading progress
  var bar=document.getElementById('progress'),tick=false;
  function prog(){var h=document.documentElement,max=h.scrollHeight-h.clientHeight;bar.style.transform='scaleX('+(max>0?Math.min(1,h.scrollTop/max):0)+')'}

  // table of contents: toggle on narrow screens, scroll spy everywhere
  var toc=document.getElementById('toc'),btn=document.getElementById('tocbtn'),here=document.getElementById('here');
  function setOpen(o){toc.classList.toggle('open',o);btn.setAttribute('aria-expanded',o?'true':'false')}
  btn.addEventListener('click',function(){setOpen(!toc.classList.contains('open'))});
  toc.addEventListener('click',function(e){if(e.target.closest('a'))setOpen(false)});
  document.addEventListener('keydown',function(e){if(e.key==='Escape')setOpen(false)});
  document.addEventListener('click',function(e){if(!e.target.closest('#toc')&&!e.target.closest('#tocbtn'))setOpen(false)});
  var links=[].slice.call(toc.querySelectorAll('a[href^="#"]')),heads=links.map(function(a){return document.getElementById(a.getAttribute('href').slice(1))});
  var cur=-1;
  function spy(){
    var i,k=-1,off=window.innerWidth<1080?80:60;
    for(i=0;i<heads.length;i++){if(heads[i]&&heads[i].getBoundingClientRect().top<=off)k=i;else if(heads[i])break}
    if(k===cur)return;cur=k;
    links.forEach(function(a){a.classList.remove('active')});
    [].forEach.call(toc.querySelectorAll('li.current'),function(li){li.classList.remove('current')});
    if(k<0){here.textContent='';return}
    var a=links[k];a.classList.add('active');
    var top=a.closest('ol.top>li');if(top)top.classList.add('current');
    here.textContent=(top?top.querySelector('a'):a).textContent.replace(/^(\d+)(?=\D)/,'$1 ');
    if(window.innerWidth>=1080&&a.scrollIntoView){var r=a.getBoundingClientRect();if(r.top<70||r.bottom>window.innerHeight-30)toc.scrollTop+=r.top-window.innerHeight/2}
  }
  function onScroll(){if(tick)return;tick=true;requestAnimationFrame(function(){tick=false;prog();spy();hideTip()})}
  addEventListener('scroll',onScroll,{passive:true});addEventListener('resize',onScroll);prog();spy();

  // decision letter opens when it is the link target
  var dl=document.getElementById('decision-letter');
  function openLetter(){if(location.hash==='#decision-letter'&&dl){dl.open=true;dl.scrollIntoView()}}
  addEventListener('hashchange',openLetter);openLetter();
  [].forEach.call(document.querySelectorAll('a[href="#decision-letter"]'),function(a){a.addEventListener('click',function(){if(dl)dl.open=true})});

  // figure tooltips (content is generated by the build script)
  var tipEl=document.createElement('div');tipEl.className='tip';tipEl.setAttribute('role','tooltip');document.body.appendChild(tipEl);
  function hideTip(){tipEl.classList.remove('on')}
  function showTip(g){
    tipEl.innerHTML=g.getAttribute('data-tip');tipEl.classList.add('on');
    var r=g.getBoundingClientRect(),t=tipEl.getBoundingClientRect(),x=r.left+r.width/2-t.width/2,y=r.top-t.height-8;
    x=Math.max(8,Math.min(x,window.innerWidth-t.width-8));if(y<8)y=r.bottom+8;
    tipEl.style.left=x+'px';tipEl.style.top=y+'px';
  }
  document.addEventListener('pointerover',function(e){var g=e.target.closest&&e.target.closest('[data-tip]');if(g)showTip(g);else hideTip()});
  document.addEventListener('pointerdown',function(e){var g=e.target.closest&&e.target.closest('[data-tip]');if(g)showTip(g);else hideTip()});

  // optional frontispiece: shown only if both density maps exist
  var fr=document.getElementById('frontis');
  if(fr){var imgs=[].slice.call(fr.querySelectorAll('img')),n=0;
    imgs.forEach(function(im){function ok(){if(im.naturalWidth>0&&++n===imgs.length)fr.hidden=false}
      if(im.complete)ok();else im.addEventListener('load',ok)})}
})();
"""

HEAD_JS = r"""
try{var t=localStorage.getItem('paper-theme');if(t==='light'||t==='dark')document.documentElement.setAttribute('data-theme',t)}catch(e){}
window.MathJax={
  tex:{inlineMath:[['$','$'],['\\(','\\)']],displayMath:[['$$','$$'],['\\[','\\]']],processEscapes:true},
  svg:{fontCache:'global'},
  options:{skipHtmlTags:['script','noscript','style','textarea','pre','code','svg']},
  startup:{ready:function(){MathJax.startup.defaultReady();MathJax.startup.promise.then(function(){document.documentElement.setAttribute('data-math','done')})}}
};
"""

CHEV = ('<svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 4.5 6 8l3.5-3.5" fill="none" '
        'stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>')
THEME_ICON = ('<svg width="15" height="15" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.2" fill="none" '
              'stroke="currentColor" stroke-width="1.5"/><path d="M8 1.8a6.2 6.2 0 0 1 0 12.4z" fill="currentColor"/></svg>')


def toc_html(toc):
    def a(e):
        n = f'<span class="n">{e["num"]}</span>' if e['num'] else ''
        return f'<a href="#{e["id"]}">{n}<span>{e["html"]}</span></a>'
    o = ['<ol class="top">']
    for e in toc:
        sub = ''
        if e.get('sub'):
            sub = '<ol>' + ''.join(f'<li>{a(s)}</li>' for s in e['sub']) + '</ol>'
        o.append(f'<li>{a(e)}{sub}</li>')
    o.append('</ol>')
    return ''.join(o)


def page(paper, letter_html):
    css = CSS.replace('__LIGHT__', LIGHT).replace('__DARK__', DARK)
    toc = paper['toc'] + ([{'id': 'review-history', 'num': None, 'html': 'Review history', 'sub': []}] if letter_html else [])
    revision = (f'<aside class="revision" aria-label="Revision note"><p style="margin:0"><strong class="lab">Revision note.</strong> '
                f'{paper["revision"]}</p></aside>') if paper.get('revision') else ''
    letter_link = '<a href="#decision-letter">Decision letter</a>' if letter_html else '<a href="v4/v4-paper.html">Previous version (v4)</a>'
    review = ('<section class="review" id="review-history" aria-labelledby="review-h">\n<h2 id="review-h">Review history</h2>\n'
              f'<details id="decision-letter">\n<summary><span>Decision letter (AI expert panel)</span>{CHEV}</summary>\n'
              f'<div class="letter">\n{letter_html}\n</div>\n</details>\n</section>') if letter_html else ''
    title_txt = html.unescape(re.sub(r'<[^>]+>', '', paper['title']))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>{esc(title_txt)}</title>
<meta name="description" content="Research paper (version 5.2): finder depth and aperture set an exclusive-bound-mass bias in matched cold and warm dark matter haloes, measured with two- and three-dimensional GPU testbeds.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{FONTS}">
<style>{css}</style>
<script>{HEAD_JS}</script>
<script defer src="{MATHJAX}"></script>
</head>
<body>
<div class="progress" aria-hidden="true"><span id="progress"></span></div>
<div class="topbar" data-extra>
  <button type="button" id="tocbtn" aria-expanded="false" aria-controls="toc">Contents {CHEV}</button>
  <span class="here" id="here" aria-hidden="true"></span>
  <a href="index.html">Overview</a>
</div>
<div class="page">
<div class="layout">
<nav class="toc" id="toc" aria-label="Table of contents" data-extra>
  <a class="back" href="index.html">&larr; Overview</a>
  <p class="toc-title">Contents</p>
  {toc_html(toc)}
</nav>
<main id="top">
<article id="paper">
<header class="masthead">
  <p class="eyebrow" data-extra>Research paper</p>
  <h1>{inline(paper['title'])}</h1>
  <p class="byline">{paper['byline']}</p>
  <nav class="links" aria-label="Related pages" data-extra>
    <a class="primary" href="index.html">Overview</a>
    <a href="{GITHUB}" target="_blank" rel="noopener">Code on GitHub</a>
    {letter_link}
    <button type="button" id="theme" aria-label="Switch between light and dark theme" title="Light / dark">{THEME_ICON}</button>
  </nav>
  {revision}
  <figure class="frontis" id="frontis" hidden data-extra>
    <div class="pair">
      <div><img src="assets/map_cdm_a1.jpg" alt="Density map of the cold-dark-matter run at a = 1" decoding="async"><span>CDM</span></div>
      <div><img src="assets/map_wdm_a1.jpg" alt="Density map of a warm-dark-matter run at a = 1" decoding="async"><span>WDM</span></div>
    </div>
  </figure>
</header>
{paper['body']}
</article>
{review}
</main>
</div>
<footer data-extra>
  <a href="index.html">&larr; Overview</a>
  <a href="{GITHUB}" target="_blank" rel="noopener">Code on GitHub</a>
  <a href="#top">Back to top</a>
  <span>Typeset from the manuscript source; mathematics by MathJax.</span>
</footer>
</div>
<script>{JS}</script>
</body>
</html>
"""


# ───────────────────────────── fidelity report ─────────────────────────────

def text_tokens(h):
    h = re.sub(r'<[^>]+>', ' ', h)
    return re.findall(r'\w+', html.unescape(h))


def strip_extra(doc_html):
    """Drop generated figures (data-extra) so that only manuscript text is compared."""
    return re.sub(r'<figure class="fig[" ].*?</figure>', ' ', doc_html, flags=re.S)


def source_tokens(md):
    md = re.sub(r'(?m)^\d+\. ', '', md)       # ordered-list markers become CSS counters
    return re.findall(r'\w+', md)


def report(name, src_md, out_html, extra_drop=()):
    a = source_tokens(src_md)
    for d in extra_drop:
        a_join = ' '.join(a)
        assert d in a_join
        a = a_join.replace(d, '', 1).split()
    b = text_tokens(strip_extra(out_html))
    same = a == b
    print(f'  {name}: source word tokens {len(a)}, rendered {len(b)}, identical sequence: {same}')
    if not same:
        for k, (x, y) in enumerate(zip(a, b)):
            if x != y:
                print('    first difference at token', k, ':', a[max(0, k - 6):k + 6], '|', b[max(0, k - 6):k + 6])
                break
    return same


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', type=Path, default=DEFAULT_SRC)
    ap.add_argument('--paper', type=Path)
    ap.add_argument('--figures', type=Path)
    ap.add_argument('--letter', type=Path)
    ap.add_argument('--out', type=Path, default=HERE.parent / 'paper.html')
    a = ap.parse_args()
    paper_md = (a.paper or a.src / 'paper_v52.md').read_text(encoding='utf-8')
    letter_path = a.letter or a.src / 'decision_letter.md'
    letter_md = letter_path.read_text(encoding='utf-8') if letter_path.exists() else ''
    figdata = json.loads(a.figures.read_text(encoding='utf-8')) if a.figures else None

    # pre-scan for cross-reference targets used inside figure captions
    ctx = Ctx()
    for b in parse_blocks(paper_md):
        if b['t'] == 'h':
            n, _, _ = heading_info(b['text'])
            if n:
                ctx.sections.add(n)
        if b['t'] == 'p' and re.match(r'Table (\d+[a-z]?)\. ', b['lines'][0]):
            ctx.tables.add(re.match(r'Table (\d+[a-z]?)\. ', b['lines'][0]).group(1))
    if figdata is not None and 'figures' in figdata:
        ctx.figs = {re.match(r'fig(\d+)', f['id']).group(1) for f in figdata['figures']}
        figs = build_figures(figdata, ctx)
    else:
        ctx.figs = {m.group(1) for m in re.finditer(r'(?m)^\*\*Figure (\d+)\*\* ', paper_md)}
        figs, paper_md = png_figures(paper_md, ctx)
    paper = convert_paper(paper_md, figs)
    letter_html, letter_tables = convert_letter(letter_md) if letter_md else ('', 0)
    doc = page(paper, letter_html)
    a.out.write_text(doc, encoding='utf-8', newline='\n')

    # ── report ──
    print(f'wrote {a.out}  ({len(doc.encode("utf-8")) / 1024:.0f} kB)')
    print('fidelity:')
    hdr = f'<h1>{inline(paper["title"])}</h1><p>{paper["byline"]}</p>'
    if paper.get('revision'):
        hdr += f'<p><strong>Revision note.</strong> {paper["revision"]}</p>'
    ok1 = report('paper', paper_md, hdr + paper['body'])
    ok2 = report('decision letter', letter_md, letter_html, extra_drop=('Decision letter',)) if letter_md else True
    src_tables = len(re.findall(r'(?m)^\|.*\n\|\s*-{3}', paper_md))
    src_refs = len(re.findall(r'(?m)^- ', paper_md.split('## References')[1]))
    src_eq = len(re.findall(r'(?m)^\$\$.*\$\$\s*$', paper_md))
    src_inline = len(re.findall(r'\$[^$\n]+\$', re.sub(r'(?m)^\$\$.*\$\$\s*$', '', paper_md)))
    out_inline = paper['body'].count('<span class="math">') + (paper['revision'] or '').count('<span class="math">') \
        - sum(v.count('<span class="math">') for v in figs.values())
    c = paper['counts']
    print(f'  tables: source {src_tables}, rendered {c["tables"]} (+{letter_tables} in the decision letter, '
          f'source {len(re.findall(r"(?m)^[|].*[\n][|] *-{3}", letter_md))})')
    print(f'  references: source {src_refs}, rendered {c["refs"]}; arXiv links {doc.count("arxiv.org/abs/")}, '
          f'arXiv IDs in source {len(re.findall(r"arXiv:", paper_md.split("## References")[1]))}')
    print(f'  display equations: source {src_eq}, rendered {c["equations"]}; inline math: source {src_inline}, rendered {out_inline}')
    print(f'  figures: {len(figs)} in data, {len(re.findall(r'<figure class="fig[" ]', doc))} placed')
    print(f'  source words (whitespace-split, as wc -w): paper {len(paper_md.split())}, letter {len(letter_md.split())}')
    if not (ok1 and ok2 and src_tables == c['tables'] and src_refs == c['refs'] and src_eq == c['equations']
            and src_inline == out_inline):
        print('FIDELITY CHECK FAILED')
        sys.exit(1)
    print('fidelity check passed')


if __name__ == '__main__':
    main()
