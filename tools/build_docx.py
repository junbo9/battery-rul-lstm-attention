"""Build the Word version of the six-page report in the course's IEEE Word template (ISO strict OOXML).

Content comes from paper/report.tex (parsed with pandoc); styles, page setup and numbering come from the template,
which is not part of this repository. Needs pandoc, pdflatex and pdftoppm.

Usage, from the repository root:   python tools/build_docx.py Report_Template.docx [battery_rul_report.docx]
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from PIL import Image

if len(sys.argv) < 2:
    sys.exit('Usage: python tools/build_docx.py Report_Template.docx [battery_rul_report.docx]')
REPO = Path(__file__).resolve().parents[1]
WORK = Path(tempfile.mkdtemp())
TPL = str(WORK / 'tpl')            # unpacked template
PKG = str(WORK / 'pkg')            # package being built
TEX = str(REPO / 'paper' / 'report.tex')
FIG = str(REPO / 'figures')
OUT = str(Path(sys.argv[2] if len(sys.argv) > 2 else 'battery_rul_report.docx').resolve())
zipfile.ZipFile(sys.argv[1]).extractall(TPL)

# The model diagram (Fig. 3) is drawn with TikZ: compile model_fig.tex and render it at 600 dpi
shutil.copy(REPO / 'tools' / 'model_fig.tex', WORK)
subprocess.run(['pdflatex', '-interaction=nonstopmode', 'model_fig.tex'], cwd=WORK, check=True, capture_output=True)
subprocess.run(['pdftoppm', '-png', '-r', '600', '-singlefile', 'model_fig.pdf', 'model_fig'], cwd=WORK, check=True)
MODEL_PNG = str(WORK / 'model_fig.png')

EMU = 914400
COL_W = 5033                        # one column of the two-column layout, twips (251.65 pt)
TEXT_W = 10426                      # full text width with 45.35 pt margins, twips

shutil.rmtree(PKG, ignore_errors=True)
shutil.copytree(TPL, PKG)

# pandoc cannot parse the two-line table headers (\hd{A\\B}); the Word tables are built below, so flatten them first
_tex_for_pandoc = re.sub(r'\\newcommand\{\\hd\}.*\n', '', open(TEX).read())
_tex_for_pandoc = re.sub(r'\\hd\{([^{}]*?)\\\\([^{}]*?)\}', r'\1 \2', _tex_for_pandoc)
ast = json.loads(subprocess.run(['pandoc', '-f', 'latex', '-t', 'json'], input=_tex_for_pandoc,
                                capture_output=True, text=True, check=True).stdout)
BLOCKS = ast['blocks']
tex_src = open(TEX).read()


# ====================================================================== basic XML helpers
def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('"', '&quot;')


def plain_text(x):
    out = []

    def w(y):
        if isinstance(y, dict):
            if y.get('t') == 'Str':
                out.append(y['c'])
            elif y.get('t') in ('Space', 'SoftBreak'):
                out.append(' ')
            elif 'c' in y:
                w(y['c'])
        elif isinstance(y, list):
            for z in y:
                w(z)
    w(x)
    return ''.join(out)


def rpr(fmt, sz=None):
    out = ''
    if 'code' in fmt:
        out += '<w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/>'
    if 'b' in fmt:
        out += '<w:b/><w:bCs/>'
    if 'i' in fmt:
        out += '<w:i/><w:iCs/>'
    if 'noi' in fmt:
        out += '<w:i w:val="0"/><w:iCs w:val="0"/>'
    if sz:
        out += f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
    if 'sup' in fmt:
        out += '<w:vertAlign w:val="superscript"/>'
    if 'sub' in fmt:
        out += '<w:vertAlign w:val="subscript"/>'
    return f'<w:rPr>{out}</w:rPr>' if out else ''


def run(text, fmt=frozenset(), sz=None):
    return f'<w:r>{rpr(fmt, sz)}<w:t xml:space="preserve">{esc(text)}</w:t></w:r>'


def para(content, style=None, ppr='', keep_next=False):
    p = ''
    if style:
        p += f'<w:pStyle w:val="{style}"/>'
    if keep_next:
        p += '<w:keepNext/>'
    p += ppr
    return f'<w:p><w:pPr>{p}</w:pPr>{content}</w:p>'


# ====================================================================== numbering of sections, figures, tables, citations
def roman(n):
    vals = [(10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')]
    out = ''
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out


REF = {}
h1 = h2 = 0
for b in BLOCKS:
    if b['t'] == 'Div' and 'thebibliography' in b['c'][0][1]:
        break
    if b['t'] == 'Header':
        level, (hid, _, _), _ = b['c']
        if level == 1:
            h1 += 1
            h2 = 0
            REF[hid] = roman(h1)
        elif level == 2:
            h2 += 1
            REF[hid] = f'{roman(h1)}-{chr(64 + h2)}'
FIG_ORDER = ['fig:overview', 'fig:pipeline', 'fig:model', 'fig:life']
TAB_ORDER = ['tab:data', 'tab:results', 'tab:intervals']
REF.update({k: str(i + 1) for i, k in enumerate(FIG_ORDER)})
REF.update({k: roman(i + 1) for i, k in enumerate(TAB_ORDER)})
_after_bib, _appx = False, 0
for b in BLOCKS:                                     # appendices are lettered A, B, C
    if b['t'] == 'Div' and 'thebibliography' in b['c'][0][1]:
        _after_bib = True
    elif _after_bib and b['t'] == 'Header' and b['c'][0] == 1:
        _appx += 1
        REF[b['c'][1][0]] = chr(64 + _appx)

bib_src = tex_src[tex_src.index('\\begin{thebibliography}'):tex_src.index('\\end{thebibliography}')]
BIB_ITEMS = re.findall(r'\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem\{|$)', bib_src, flags=re.S)
BIB = {k: i + 1 for i, (k, _) in enumerate(BIB_ITEMS)}

# ====================================================================== math: LaTeX -> OMML through pandoc
math_inline, math_display = set(), []


def collect(x):
    if isinstance(x, dict):
        if x.get('t') == 'Math':
            kind, tex = x['c'][0]['t'], x['c'][1]
            if kind == 'InlineMath':
                math_inline.add(tex)
            else:
                for line in split_aligned(tex):
                    if line not in math_display:
                        math_display.append(line)
        for v in x.values():
            collect(v)
    elif isinstance(x, list):
        for v in x:
            collect(v)


def split_aligned(tex):
    if '\\begin{aligned}' not in tex:
        return [tex.strip()]
    body = tex.split('\\begin{aligned}')[1].split('\\end{aligned}')[0]
    return [line.replace('&', '').strip() for line in body.split('\\\\') if line.strip()]


collect(BLOCKS)
collect(ast['meta'])
inline_list = sorted(math_inline)
md = '\n\n'.join([f'${t}$' for t in inline_list] + [f'$${t}$$' for t in math_display]) + '\n'
open(str(WORK / 'math.md'), 'w').write(md)
subprocess.run(['pandoc', str(WORK / 'math.md'), '-o', str(WORK / 'math.docx')], check=True)
mx = zipfile.ZipFile(str(WORK / 'math.docx')).read('word/document.xml').decode()
mparas = re.findall(r'<w:p>.*?</w:p>', mx[mx.index('<w:body>'):], flags=re.S)
assert len(mparas) == len(inline_list) + len(math_display), (len(mparas), len(inline_list), len(math_display))


MATH_SZ = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>'


def strict_math(x):
    x = re.sub(r'm:val="on"', 'm:val="1"', x)
    x = re.sub(r'm:val="off"', 'm:val="0"', x)
    x = re.sub(r'<m:oMathParaPr>.*?</m:oMathParaPr>', '', x)
    x = x.replace(' />', '/>')
    # merge neighbouring runs of letters/digits with the same style (EFC, RUL, softmax, ...)
    pat = re.compile(r'<m:r>((?:<m:rPr>(?:(?!</m:rPr>).)*</m:rPr>)?)<m:t>([A-Za-z0-9.]+)</m:t></m:r>'
                     r'<m:r>\1<m:t>([A-Za-z0-9.])</m:t></m:r>')
    while True:
        y = pat.sub(r'<m:r>\1<m:t>\2\3</m:t></m:r>', x)
        if y == x:
            break
        x = y
    # 10 pt Cambria Math in every run, like the body text
    x = re.sub(r'(<m:r>(?:<m:rPr>(?:(?!</m:rPr>).)*</m:rPr>)?)', lambda m: m.group(1) + MATH_SZ, x)
    return x


OMML_INLINE, OMML_DISPLAY = {}, {}
for t, p in zip(inline_list, mparas[:len(inline_list)]):
    OMML_INLINE[t] = strict_math(re.search(r'<m:oMath>.*</m:oMath>', p, flags=re.S).group(0))
for t, p in zip(math_display, mparas[len(inline_list):]):
    OMML_DISPLAY[t] = strict_math(re.search(r'<m:oMathPara>.*</m:oMathPara>', p, flags=re.S).group(0))


# ====================================================================== inline conversion
def inl(xs, fmt=frozenset()):
    out = []
    for x in xs:
        t, c = x['t'], x.get('c')
        if t == 'Str':
            out.append(('t', c, fmt))
        elif t in ('Space', 'SoftBreak'):
            out.append(('t', ' ', fmt))
        elif t == 'LineBreak':
            out.append(('x', '<w:r><w:br/></w:r>'))
        elif t == 'Emph':
            out += inl(c, fmt | {'i'})
        elif t == 'Strong':
            out += inl(c, fmt | {'b'})
        elif t == 'Code':
            out.append(('t', c[1], fmt | {'code'}))
        elif t == 'Quoted':
            q = ('\u201c', '\u201d') if c[0]['t'] == 'DoubleQuote' else ('\u2018', '\u2019')
            out.append(('t', q[0], fmt))
            out += inl(c[1], fmt)
            out.append(('t', q[1], fmt))
        elif t == 'Cite':
            out.append(('t', ', '.join(f'[{BIB[k["citationId"]]}]' for k in c[0]), fmt))
        elif t == 'Link':
            attrs = dict(c[0][2])
            if attrs.get('reference-type'):
                out.append(('t', REF[attrs['reference']], fmt))
            else:
                out += inl(c[1], fmt)
        elif t == 'Math':
            kind, tex = c[0]['t'], c[1]
            if kind == 'InlineMath':
                if tex.strip() == '^\\circ':
                    out.append(('t', '\u00b0', fmt))
                else:
                    out.append(('x', OMML_INLINE[tex]))
            else:
                out.append(('display', tex))
        elif t == 'Span':
            out += inl(c[1], fmt)
        elif t == 'Superscript':
            out += inl(c, fmt | {'sup'})
        elif t == 'Subscript':
            out += inl(c, fmt | {'sub'})
        elif t == 'RawInline':
            pass
        else:
            raise ValueError(t)
    return out


def runs(pieces, sz=None, extra=frozenset()):
    """Merge text pieces with the same format into runs."""
    xml, buf, cur = '', '', None
    for pc in pieces:
        if pc[0] == 't':
            f = pc[2] | extra
            if cur is not None and f != cur:
                xml += run(buf, cur, sz)
                buf = ''
            cur = f
            buf += pc[1]
        else:
            if buf:
                xml += run(buf, cur, sz)
                buf, cur = '', None
            xml += pc[1]
    if buf:
        xml += run(buf, cur, sz)
    return xml


def strip_pieces(pieces):
    while pieces and pieces[0][0] == 't' and not pieces[0][1].strip():
        pieces = pieces[1:]
    while pieces and pieces[-1][0] == 't' and not pieces[-1][1].strip():
        pieces = pieces[:-1]
    if pieces and pieces[0][0] == 't':
        pieces = [('t', pieces[0][1].lstrip(), pieces[0][2])] + pieces[1:]
    if pieces and pieces[-1][0] == 't':
        pieces = pieces[:-1] + [('t', pieces[-1][1].rstrip(), pieces[-1][2])]
    return pieces


def split_display(pieces):
    segs, cur = [], []
    for pc in pieces:
        if pc[0] == 'display':
            segs.append(('text', strip_pieces(cur)))
            segs.append(('eq', pc[1]))
            cur = []
        else:
            cur.append(pc)
    segs.append(('text', strip_pieces(cur)))
    return [s for s in segs if s[0] == 'eq' or s[1]]


# ====================================================================== equations
EQ_NO = [0]
NO_BORDERS = ('<w:tblBorders><w:top w:val="nil"/><w:start w:val="nil"/><w:bottom w:val="nil"/><w:end w:val="nil"/>'
              '<w:insideH w:val="nil"/><w:insideV w:val="nil"/></w:tblBorders>')


def eq_table(tex_lines, indent=0):
    total = COL_W - indent
    w0, w1 = total - 560, 560
    rows = ''
    for tex in tex_lines:
        EQ_NO[0] += 1
        rows += (f'<w:tr><w:trPr><w:cantSplit/></w:trPr>'
                 f'<w:tc><w:tcPr><w:tcW w:w="{w0}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
                 f'<w:p><w:pPr><w:spacing w:before="40" w:after="40"/><w:jc w:val="center"/></w:pPr>{OMML_DISPLAY[tex]}</w:p></w:tc>'
                 f'<w:tc><w:tcPr><w:tcW w:w="{w1}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
                 f'<w:p><w:pPr><w:spacing w:before="40" w:after="40"/><w:jc w:val="end"/></w:pPr>{run(f"({EQ_NO[0]})")}</w:p></w:tc></w:tr>')
    ind = f'<w:tblInd w:w="{indent}" w:type="dxa"/>' if indent else ''
    return (f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/>{ind}{NO_BORDERS}<w:tblLayout w:type="fixed"/>'
            f'<w:tblCellMar><w:start w:w="0" w:type="dxa"/><w:end w:w="0" w:type="dxa"/></w:tblCellMar>'
            f'<w:tblLook w:firstRow="0" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" w:noHBand="1" w:noVBand="1"/></w:tblPr>'
            f'<w:tblGrid><w:gridCol w:w="{w0}"/><w:gridCol w:w="{w1}"/></w:tblGrid>{rows}</w:tbl>')


# ====================================================================== images
MEDIA = []          # (target name, source path)
DOCPR = [100]


def image_run(path, width_in, alt):
    w_px, h_px = Image.open(path).size
    cx = int(width_in * EMU)
    cy = int(cx * h_px / w_px)
    idx = len(MEDIA) + 1
    name = f'image{idx}.png'
    MEDIA.append((name, path))
    rid = f'rIdImg{idx}'
    DOCPR[0] += 1
    did = DOCPR[0]
    return (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:docPr id="{did}" name="Picture {did}" descr="{esc(alt)}"/>'
            f'<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://purl.oclc.org/ooxml/drawingml/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            f'<a:graphic xmlns:a="http://purl.oclc.org/ooxml/drawingml/main"><a:graphicData uri="http://purl.oclc.org/ooxml/drawingml/picture">'
            f'<pic:pic xmlns:pic="http://purl.oclc.org/ooxml/drawingml/picture"><pic:nvPicPr><pic:cNvPr id="{did}" name="{name}" descr="{esc(alt)}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            f'</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')


def figure(path, width_in, caption_pieces, alt):
    img = para(image_run(path, width_in, alt), ppr='<w:spacing w:before="80" w:after="0"/><w:jc w:val="center"/>', keep_next=True)
    cap = para(runs(caption_pieces), 'figurecaption')
    return [img, cap]


# ====================================================================== tables
GRID = ('<w:tblBorders><w:top w:val="single" w:sz="2" w:space="0" w:color="auto"/><w:start w:val="single" w:sz="2" w:space="0" w:color="auto"/>'
        '<w:bottom w:val="single" w:sz="2" w:space="0" w:color="auto"/><w:end w:val="single" w:sz="2" w:space="0" w:color="auto"/>'
        '<w:insideH w:val="single" w:sz="2" w:space="0" w:color="auto"/><w:insideV w:val="single" w:sz="2" w:space="0" w:color="auto"/></w:tblBorders>')


def cell_xml(text, width, style, jc, span=1, bold=False, keep=True):
    span_xml = f'<w:gridSpan w:val="{span}"/>' if span > 1 else ''
    fmt = frozenset({'b'}) if bold else frozenset()
    content = run(text, fmt) if text else ''
    kn = '<w:keepNext/>' if keep else ''        # keeps the table in one piece (every row but the last)
    return (f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{span_xml}<w:vAlign w:val="center"/></w:tcPr>'
            f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{kn}<w:jc w:val="{jc}"/></w:pPr>{content}</w:p></w:tc>')


def table(widths, head_rows, body_rows, aligns, bold_cells=()):
    """head_rows: list of rows of (text, span); body_rows: list of rows of text."""
    total = sum(widths)
    xml = (f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/>{GRID}<w:tblLayout w:type="fixed"/>'
           f'<w:tblCellMar><w:start w:w="60" w:type="dxa"/><w:end w:w="60" w:type="dxa"/></w:tblCellMar>'
           f'<w:tblLook w:firstRow="1" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" w:noHBand="1" w:noVBand="1"/></w:tblPr><w:tblGrid>')
    xml += ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths) + '</w:tblGrid>'
    for row in head_rows:
        xml += '<w:tr><w:trPr><w:cantSplit/><w:tblHeader/><w:jc w:val="center"/></w:trPr>'
        col = 0
        for text, span in row:
            w = sum(widths[col:col + span])
            xml += cell_xml(text, w, 'tablecolhead', 'center' if (col > 0 or span > 1) else aligns[0], span)
            col += span
        xml += '</w:tr>'
    for r, row in enumerate(body_rows):
        xml += '<w:tr><w:trPr><w:cantSplit/><w:jc w:val="center"/></w:trPr>'
        for c, text in enumerate(row):
            xml += cell_xml(text, widths[c], 'tablecopy', aligns[c], bold=(r, c) in bold_cells,
                            keep=r < len(body_rows) - 1)
        xml += '</w:tr>'
    return xml + '</w:tbl>'


SPACER = '<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="120" w:lineRule="exact"/><w:rPr><w:sz w:val="8"/><w:szCs w:val="8"/></w:rPr></w:pPr></w:p>'


def table_caption(text):
    return para(run(text), 'tablehead', keep_next=True)


TABLES = {
    'tab:data': lambda: [table_caption('Dataset Used in This Study'), table(
        [2900, 2050], [], [
            ['Cells / experimental groups', '245 / 63'],
            ['Cell type', '502030 pouch, NMC/graphite'],
            ['Rated capacity, temperature', '250 mAh, 30 \u00b0C'],
            ['Capacity tests (rows)', '3,956'],
            ['Tests per cell, median (range)', '14 (2\u201359)'],
            ['Total life, EFC, median (range)', '784 (85\u20131,939)'],
            ['Charge rate', '0.50\u20133.01C'],
            ['Discharge rate', '0.49\u20132.48C'],
            ['Depth of discharge', '3.5\u201399.5%'],
            ['Initial capacity, mean', '113.4% of rated'],
        ], ['start', 'start'])],
    'tab:results': lambda: [table_caption('RUL Prediction Error on Unseen Experimental Groups (EFC)'), table(
        [1400, 520, 580, 600, 600, 620, 580],
        [[('Model', 1), ('MAE', 1), ('Seed std', 1), ('Ens. MAE', 1), ('Cell MAE', 1), ('RMSE', 1), ('Med. err.', 1)]], [
            ['RF, conditions only', '203.0', '\u2013', '\u2013', '178.1', '270.6', '40.1%'],
            ['RF, fade features', '137.7', '\u2013', '\u2013', '120.7', '211.8', '22.7%'],
            ['LSTM + Swish', '149.4', '3.7', '142.6', '129.2', '227.4', '25.5%'],
            ['LSTM + att. + ReLU', '147.8', '5.4', '140.7', '129.0', '225.8', '24.8%'],
            ['LSTM + att. + Swish', '147.4', '4.6', '140.4', '130.2', '220.8', '25.5%'],
        ], ['start'] + ['center'] * 6, bold_cells={(1, 1), (1, 4), (1, 5), (1, 6)}),
        para(run('Deep models: mean over five runs; Ens. = five-run ensemble.', sz=16),
             ppr='<w:spacing w:before="40" w:after="120"/><w:jc w:val="start"/>')],
    'tab:intervals': lambda: [table_caption('Coverage (%) and Median Width (EFC) of the Prediction Intervals on Held-Out Groups'), table(
        [1100, 560, 600, 560, 600, 560, 600],
        [[('', 1), ('Run spread', 2), ('Quantile', 2), ('Conformal', 2)],
         [('Life used', 1), ('Cov.', 1), ('Width', 1), ('Cov.', 1), ('Width', 1), ('Cov.', 1), ('Width', 1)]], [
            ['All', '32.6', '106', '73.2', '362', '76.2', '444'],
            ['0–20%', '27.6', '151', '76.4', '665', '78.2', '720'],
            ['20–40%', '31.3', '152', '74.4', '493', '79.1', '599'],
            ['40–60%', '34.6', '134', '72.6', '371', '76.3', '476'],
            ['60–80%', '33.6', '98', '73.5', '253', '75.7', '303'],
            ['80–100%', '37.1', '37', '68.8', '88', '71.8', '101'],
        ], ['start'] + ['center'] * 6),
        para(run('Conformal: quantile LSTM refit on 80% of the training groups, calibrated on the other 20% (before calibration: 73.2% coverage, 386 EFC width).', sz=16),
             ppr='<w:spacing w:before="40" w:after="120"/><w:jc w:val="start"/>')],
}

# ====================================================================== sections
PG = ('<w:pgSz w:w="612pt" w:h="792pt" w:code="1"/><w:pgMar w:top="54pt" w:right="45.35pt" w:bottom="72pt" '
      'w:left="45.35pt" w:header="36pt" w:footer="36pt" w:gutter="0pt"/>')


def sect(cols, kind='continuous'):
    c = '<w:cols w:num="2" w:space="18pt"/>' if cols == 2 else '<w:cols w:space="36pt"/>'
    return f'<w:sectPr><w:type w:val="{kind}"/>{PG}{c}<w:docGrid w:linePitch="360"/></w:sectPr>'


SECT_MARK = '@@SECT@@'

# ====================================================================== numbering for ordered lists
numbering = open(f'{PKG}/word/numbering.xml').read()
abs_ids = [int(i) for i in re.findall(r'<w:abstractNum [^>]*w:abstractNumId="(\d+)"', numbering)]
num_ids = [int(i) for i in re.findall(r'<w:num w:numId="(\d+)"', numbering)]
ORD_ABS = max(abs_ids) + 1
ORD_ABS_XML = (f'<w:abstractNum w:abstractNumId="{ORD_ABS}"><w:multiLevelType w:val="singleLevel"/>'
               f'<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1)"/><w:lvlJc w:val="start"/>'
               f'<w:pPr><w:tabs><w:tab w:val="num" w:pos="28.80pt"/></w:tabs><w:ind w:start="28.80pt" w:hanging="14.40pt"/></w:pPr>'
               f'<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:hint="default"/></w:rPr></w:lvl></w:abstractNum>')
NEW_NUMS = []


def new_ordered_num():
    nid = max(num_ids + [n for n, _ in NEW_NUMS]) + 1
    NEW_NUMS.append((nid, f'<w:num w:numId="{nid}"><w:abstractNumId w:val="{ORD_ABS}"/>'
                          f'<w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride></w:num>'))
    return nid


# ====================================================================== block conversion
CONT = '<w:ind w:firstLine="0pt"/>'          # paragraph continuing after an equation
ITEM_CONT = '<w:ind w:start="28.80pt" w:firstLine="0pt"/>'


def para_blocks(pieces, style='BodyText', first_ppr='', cont_ppr=CONT, eq_indent=0):
    out = []
    for i, seg in enumerate(split_display(pieces)):
        if seg[0] == 'eq':
            out.append(eq_table(split_aligned(seg[1]), eq_indent))
        elif i == 0:
            out.append(para(runs(seg[1]), style, first_ppr))
        else:
            out.append(para(runs(seg[1]), 'BodyText', cont_ppr))
    return out


def list_blocks(b):
    ordered = b['t'] == 'OrderedList'
    items = b['c'][1] if ordered else b['c']
    nid = new_ordered_num() if ordered else None
    numpr = f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{nid}"/></w:numPr>' if ordered else ''
    out = []
    for item in items:
        for blk in item:
            assert blk['t'] in ('Para', 'Plain'), blk['t']
            out += para_blocks(inl(blk['c']), 'bulletlist', numpr, ITEM_CONT, eq_indent=576)
    return out


def caption_of(fig_block):
    cap_blocks = fig_block['c'][1][1]
    pieces = []
    for cb in cap_blocks:
        pieces += inl(cb['c'])
    return strip_pieces(pieces)


def images_of(fig_block):
    paths = []

    def w(x):
        if isinstance(x, dict):
            if x.get('t') == 'Image':
                paths.append(x['c'][2][0])
            for v in x.values():
                w(v)
        elif isinstance(x, list):
            for v in x:
                w(v)
    w(fig_block['c'][2])
    return paths


def wide_figure(path, width_in, caption_text, alt):
    """A one-column section between two two-column sections."""
    return [SECT_MARK + sect(2)] + figure(path, width_in, [('t', caption_text, frozenset())], alt) + [SECT_MARK + sect(1)]


OVERVIEW_CAP = ('(a) Charge rate, discharge rate and depth of discharge of the 63 experimental groups. (b) Lifetime of the 245 cells, '
                'in equivalent full cycles until the capacity fell to 80% of rated. (c) Lifetime against depth of discharge; the spread '
                'at a given DoD includes cells of one group, cycled identically.')
PIPELINE_CAP = 'Workflow of this study. Gray: data preparation. Yellow: training and testing on experimental groups excluded from training.'

body = []

# ---------------------------------------------------------------- title block (template paragraphs, new text)
tpl_doc = open(f'{TPL}/word/document.xml').read()
tpl_body = tpl_doc[tpl_doc.index('<w:body>') + 8:tpl_doc.index('</w:body>')]
tpl_paras = re.findall(r'<w:p[ >].*?</w:p>|<w:tbl>.*?</w:tbl>|<w:sectPr.*?</w:sectPr>', tpl_body, flags=re.S)
TITLE = 'Remaining Useful Life Prediction of Lithium-Ion Cells under Varying Usage Conditions with LSTM, Attention and Swish'
body.append(para(run(TITLE), 'papertitle', '<w:spacing w:after="0pt"/>'))
body.append(para(run('MASC 520 Final Project', sz=28), 'papertitle', '<w:spacing w:before="40" w:after="0pt"/>'))
body.append(tpl_paras[1])                                    # empty author spacer
small = frozenset()
author = (run('Junbo Shim', small, 18) + '<w:r><w:rPr><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr><w:br/></w:r>'
          + run('Mork Family Department of Chemical Engineering and Materials Science', frozenset({'i'}), 18) + '<w:r><w:rPr><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr><w:br/></w:r>'
          + run('University of Southern California', frozenset({'i'}), 18) + '<w:r><w:rPr><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr><w:br/></w:r>'
          + run('Los Angeles, CA, USA', small, 18) + '<w:r><w:rPr><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr><w:br/></w:r>'
          + run('junboshi@usc.edu', small, 18))
body.append(para(author, 'Author', '<w:spacing w:before="0pt" w:after="200"/>'))
body.append(tpl_paras[3])                                    # carries the title-block section break

# ---------------------------------------------------------------- abstract and keywords
abs_pieces = []
for blk in ast['meta']['abstract']['c']:
    abs_pieces += inl(blk['c'])
body.append(para(run('Abstract', frozenset({'i'})) + run('\u2014') + runs(strip_pieces(abs_pieces)), 'Abstract'))
body.append(para(run('Keywords\u2014') + run('lithium-ion battery, remaining useful life, LSTM, attention, Swish, deep learning'),
                 'Keywords'))

# ---------------------------------------------------------------- main text
pipeline_block = None
i = 0
while i < len(BLOCKS):
    b = BLOCKS[i]
    t = b['t']
    if t == 'Div':
        did, classes, _ = b['c'][0]
        if 'IEEEkeywords' in classes:
            pass
        elif 'thebibliography' in classes:
            break
        elif did in TABLES:
            body += TABLES[did]()
            if did not in ('tab:results', 'tab:intervals'):
                body.append(SPACER)
            if did in ('tab:results', 'tab:intervals'):
                i += 1                                       # the table note paragraph is part of TABLES
        elif 'figure*' in classes:
            path = images_of({'c': [None, None, b['c'][1]]})[0]
            if 'dataset_overview' in path:
                body += wide_figure(f'{FIG}/dataset_overview.png', 7.2, OVERVIEW_CAP,
                                    'Three panels: test conditions of the 63 groups, histogram of cell lifetimes, and lifetime against depth of discharge.')
            # the pipeline figure is placed in the methodology section, right after the paragraph that cites it
        else:
            raise ValueError(did)
    elif t == 'Header':
        level, (hid, _, _), ins = b['c']
        body.append(para(runs(inl(ins)), 'Heading1' if level == 1 else 'Heading2'))
    elif t == 'Para':
        body += para_blocks(inl(b['c']))
        if 'summarizes the workflow' in plain_text(b):
            body += wide_figure(f'{FIG}/pipeline.png', 5.0, PIPELINE_CAP,
                                'Eight steps from raw records to predicting a new cell, in two rows.')
    elif t in ('BulletList', 'OrderedList'):
        body += list_blocks(b)
    elif t == 'Figure':
        fid = b['c'][0][0]
        if fid == 'fig:model':
            body += figure(MODEL_PNG, 2.22, caption_of(b), 'Model diagram: LSTM, causal self-attention, concatenation, Linear with Swish, Linear output.')
        elif fid == 'fig:life':
            body += figure(f'{FIG}/error_over_life.png', 3.15, caption_of(b), 'Mean absolute error by share of life used for five models.')
        else:
            raise ValueError(fid)
    else:
        raise ValueError(t)
    i += 1
bib_index = i

# ---------------------------------------------------------------- references
body.append(para(run('References'), 'Heading5'))


def tex_inline(s):
    """Small LaTeX-to-runs converter for the bibliography."""
    s = s.strip()
    s = s.replace('``', '\u201c').replace("''", '\u201d').replace('---', '\u2014').replace('--', '\u2013')
    s = s.replace('~', '\u00a0').replace('\\&', '&').replace('\\`e', '\u00e8')
    s = s.replace('`', '\u2018').replace("'", '\u2019')
    s = re.sub(r'\\url\{([^}]*)\}', r'\1', s)
    out = ''
    pos = 0
    for m in re.finditer(r'\\emph\{([^}]*)\}', s):
        out += run(s[pos:m.start()])
        out += run(m.group(1), frozenset({'i'}))
        pos = m.end()
    out += run(s[pos:])
    return out


for k, txt in BIB_ITEMS:
    body.append(para(tex_inline(' '.join(txt.split())), 'references', '<w:ind w:start="17.70pt" w:hanging="17.70pt"/>'))
body.append(SECT_MARK + sect(2))
body.append(SECT_MARK + sect(1))     # tiny continuous section so the reference columns are balanced

# ---------------------------------------------------------------- appendix (one column, new page)
APPX_FIGS = {
    'fig:fade': [(f'{FIG}/capacity_fade.png', 4.5)],
    'fig:cells': [(f'{FIG}/example_cells.png', 7.0)],
    'fig:intervals': [(f'{FIG}/prediction_intervals.png', 7.0)],
    'fig:pred': [(f'{FIG}/predicted_vs_true.png', 3.6)],
    'fig:lc': [(f'{FIG}/learning_curve.png', 4.2)],
}
ALT = {
    'fig:fade': 'Capacity against equivalent full cycles for all cells, colored by depth of discharge.',
    'fig:cells': 'True and predicted RUL over the life of four held-out cells.',
    'fig:intervals': 'Median prediction and 10 to 90 percent prediction interval for four held-out cells.',
    'fig:pred': 'Predicted against true RUL, colored by share of life used.',
    'fig:lc': 'Learning curve: held-out MAE against the number of training groups for the LSTM and the random forest.',
}
appendix_letter = 0
skip_note = False
for b in BLOCKS[bib_index + 1:]:
    t = b['t']
    if skip_note and t == 'Para':                        # the table note is part of TABLES
        skip_note = False
        continue
    if t == 'Div' and b['c'][0][0] in TABLES:            # a table in the appendix
        did = b['c'][0][0]
        body += TABLES[did]()
        if did == 'tab:curve':
            skip_note = True
        else:
            body.append(SPACER)
        continue
    if t == 'Header':
        level, (hid, _, _), ins = b['c']
        title = ''.join(p[1] for p in inl(ins) if p[0] == 't')
        if level == 1:
            appendix_letter += 1
            body.append(para(run(f'Appendix {chr(64 + appendix_letter)}. {title}'), 'Heading5',
                             '<w:pageBreakBefore/>' if appendix_letter > 1 else ''))
        else:
            body.append(para(run(title, frozenset({'b'})), 'BodyText', '<w:keepNext/><w:spacing w:before="120" w:after="60"/><w:ind w:firstLine="0pt"/>'))
    elif t == 'Figure':
        fid = b['c'][0][0]
        if fid in APPX_FIGS:
            path, w = APPX_FIGS[fid][0]
            body += figure(path, w, caption_of(b), ALT[fid])
        elif fid == 'fig:swish':
            # early stopping and Swish/ReLU side by side, as in the LaTeX version
            es_cap = [('t', 'Validation MAE on the held-out training groups of the first fold during training. Dots mark the epochs kept by early stopping.', frozenset())]
            sw_cap = caption_of(b)
            ws = [5900, 4500]
            cells = ''
            for w, (path, width_in, cap, alt) in zip(ws, [
                    (f'{FIG}/early_stopping.png', 3.85, es_cap, 'Validation MAE curves for three models with early-stopping points.'),
                    (f'{FIG}/swish_vs_relu.png', 2.9, sw_cap, 'Swish and ReLU activation functions.')]):
                cells += (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/></w:tcPr>'
                          + para(image_run(path, width_in, alt), ppr='<w:spacing w:before="80" w:after="0"/><w:jc w:val="center"/>', keep_next=True)
                          + para(runs(cap), 'figurecaption') + '</w:tc>')
            body.append(f'<w:tbl><w:tblPr><w:tblW w:w="{sum(ws)}" w:type="dxa"/>{NO_BORDERS}<w:tblLayout w:type="fixed"/>'
                        f'<w:tblCellMar><w:start w:w="80" w:type="dxa"/><w:end w:w="80" w:type="dxa"/></w:tblCellMar>'
                        f'<w:tblLook w:firstRow="0" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" w:noHBand="1" w:noVBand="1"/></w:tblPr>'
                        f'<w:tblGrid><w:gridCol w:w="{ws[0]}"/><w:gridCol w:w="{ws[1]}"/></w:tblGrid><w:tr>{cells}</w:tr></w:tbl>')
            body.append(para('', ppr='<w:spacing w:before="0" w:after="0"/>'))
        else:
            raise ValueError(fid)
    elif t == 'Para':
        body += para_blocks(inl(b['c']))
    elif t == 'CodeBlock':
        lines = b['c'][1].split('\n')
        ps = ''.join(para(run(line, frozenset({'code'}), 15) if line else '',
                          ppr='<w:spacing w:before="0" w:after="0" w:line="190" w:lineRule="exact"/><w:jc w:val="start"/>')
                     for line in lines)
        body.append(f'<w:tbl><w:tblPr><w:tblW w:w="{TEXT_W}" w:type="dxa"/>'
                    f'<w:tblBorders><w:top w:val="single" w:sz="4" w:space="0" w:color="auto"/><w:start w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
                    f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="auto"/><w:end w:val="single" w:sz="4" w:space="0" w:color="auto"/></w:tblBorders>'
                    f'<w:tblLayout w:type="fixed"/><w:tblCellMar><w:top w:w="60" w:type="dxa"/><w:start w:w="100" w:type="dxa"/>'
                    f'<w:bottom w:w="60" w:type="dxa"/><w:end w:w="100" w:type="dxa"/></w:tblCellMar>'
                    f'<w:tblLook w:firstRow="0" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" w:noHBand="1" w:noVBand="1"/></w:tblPr>'
                    f'<w:tblGrid><w:gridCol w:w="{TEXT_W}"/></w:tblGrid><w:tr><w:tc><w:tcPr><w:tcW w:w="{TEXT_W}" w:type="dxa"/></w:tcPr>{ps}</w:tc></w:tr></w:tbl>')
        body.append(para('', ppr='<w:spacing w:before="0" w:after="0"/>'))
    else:
        raise ValueError(t)

# ====================================================================== attach section breaks to the preceding paragraph
final = []
for item in body:
    if item.startswith(SECT_MARK):
        sp = item[len(SECT_MARK):]
        prev = final[-1]
        if prev.startswith('<w:p>') and '<w:sectPr' not in prev:
            final[-1] = prev.replace('</w:pPr>', sp + '</w:pPr>', 1)
        else:
            final.append(para('', ppr='<w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/>'
                                    '<w:rPr><w:sz w:val="2"/><w:szCs w:val="2"/></w:rPr>' + sp))
    else:
        final.append(item)
body_xml = ''.join(final) + sect(1)           # no appendix: the last section stays on page 6

# ====================================================================== write the package
root_open = tpl_doc[:tpl_doc.index('<w:body>') + 8]
doc = root_open + body_xml + '</w:body></w:document>'
open(f'{PKG}/word/document.xml', 'w').write(doc)

numbering = numbering.replace('<w:num ', ORD_ABS_XML + '<w:num ', 1)
numbering = numbering.replace('</w:numbering>', ''.join(x for _, x in NEW_NUMS) + '</w:numbering>')
open(f'{PKG}/word/numbering.xml', 'w').write(numbering)

os.makedirs(f'{PKG}/word/media', exist_ok=True)
rels = open(f'{PKG}/word/_rels/document.xml.rels').read()
new_rels = ''
for idx, (name, path) in enumerate(MEDIA, 1):
    shutil.copy(path, f'{PKG}/word/media/{name}')
    new_rels += (f'<Relationship Id="rIdImg{idx}" Type="http://purl.oclc.org/ooxml/officeDocument/relationships/image" '
                 f'Target="media/{name}"/>')
rels = rels.replace('</Relationships>', new_rels + '</Relationships>')
open(f'{PKG}/word/_rels/document.xml.rels', 'w').write(rels)

ct = open(f'{PKG}/[Content_Types].xml').read()
if 'Extension="png"' not in ct:
    ct = ct.replace('<Default Extension="xml"', '<Default Extension="png" ContentType="image/png"/><Default Extension="xml"')
open(f'{PKG}/[Content_Types].xml', 'w').write(ct)

core = open(f'{PKG}/docProps/core.xml').read()
core = re.sub(r'<dc:title>.*?</dc:title>|<dc:title/>', f'<dc:title>{esc(TITLE)}</dc:title>', core)
core = re.sub(r'<dc:creator>.*?</dc:creator>|<dc:creator/>', '<dc:creator>Junbo Shim</dc:creator>', core)
core = re.sub(r'<cp:lastModifiedBy>.*?</cp:lastModifiedBy>|<cp:lastModifiedBy/>', '<cp:lastModifiedBy>Junbo Shim</cp:lastModifiedBy>', core)
_now = __import__('datetime').datetime.now(__import__('datetime').timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
core = re.sub(r'(<dcterms:modified xsi:type="dcterms:W3CDTF">)[^<]*(</dcterms:modified>)', rf'\g<1>{_now}\g<2>', core)
open(f'{PKG}/docProps/core.xml', 'w').write(core)

if os.path.exists(OUT):
    os.remove(OUT)
order = ['[Content_Types].xml', '_rels/.rels']
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for name in order:
        z.write(f'{PKG}/{name}', name)
    for dirpath, _, files in os.walk(PKG):
        for f in sorted(files):
            full = os.path.join(dirpath, f)
            name = os.path.relpath(full, PKG)
            if name not in order:
                z.write(full, name)
print('equations:', EQ_NO[0], 'images:', len(MEDIA), 'ordered lists:', len(NEW_NUMS), 'refs:', len(BIB_ITEMS))
print('section refs:', {k: v for k, v in REF.items() if k.startswith('sec:')})
shutil.rmtree(WORK, ignore_errors=True)
print('Wrote', OUT)
