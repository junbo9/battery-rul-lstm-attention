"""Fills the MASC 520 poster template (48 x 36 in) with the battery RUL project.

The course template is not part of this repository. The figures come from figures/, and the conditions-and-lifetime
panel is drawn by make_data_figures.py into a temporary folder.

Usage, from the repository root:   python tools/build_poster.py poster_template.pptx [battery_rul_poster.pptx]

Four columns: motivation and dataset, labels and step-by-step method, model and results, intervals and conclusions.
"""
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree

CARDINAL = RGBColor(0xBE, 0x1C, 0x33)     # template banner text
GOLD = RGBColor(0xF4, 0xC8, 0x28)         # template banner fill
INK = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x55, 0x55, 0x55)
TINT = RGBColor(0xFD, 0xF4, 0xD4)         # light gold card
GRAY_CARD = RGBColor(0xF3, 0xF3, 0xF3)
LINE_GRAY = RGBColor(0xBB, 0xBB, 0xBB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = 'Arial'

BODY = 28
SMALL = 22


def est_h(paragraphs, w, margin=0.0):
    """Rough height of wrapped text in inches (Arial, average character width 0.5 em)."""
    h = 2 * margin
    for p in paragraphs:
        size = p.get('size', BODY)
        text = ''.join(t for t, _ in p['runs'])
        usable = w - 2 * margin - (1.1 * size / 72 if p.get('bullet') else 0)
        lines = sum(max(1, math.ceil(len(seg) * 0.5 * size / 72 / usable)) for seg in text.split('\n'))
        h += lines * size / 72 * 1.2 + p.get('after', 10) / 72
    return h


if len(sys.argv) < 2:
    sys.exit('Usage: python tools/build_poster.py poster_template.pptx [battery_rul_poster.pptx]')
REPO = Path(__file__).resolve().parents[1]
WORK = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(REPO / 'make_data_figures.py'), str(REPO / 'data' / 'rul_steps.csv'), str(WORK), str(WORK)],
               check=True, capture_output=True)


def img(name):
    made = WORK / name
    return str(made if name == 'conditions_lifetime.png' else REPO / 'figures' / name)


prs = Presentation(sys.argv[1])
slide = prs.slides[0]
shapes = slide.shapes


def _font(run, size, bold=False, color=INK, italic=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color


def _bullet(paragraph, size):
    pPr = paragraph._p.get_or_add_pPr()
    indent = int(Pt(size) * 1.1)
    pPr.set('marL', str(indent))
    pPr.set('indent', str(-indent))
    for tag in ('a:buFont', 'a:buChar', 'a:buNone'):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    bf = etree.SubElement(pPr, qn('a:buFont'))
    bf.set('typeface', FONT)
    bc = etree.SubElement(pPr, qn('a:buChar'))
    bc.set('char', '•')


def text_box(x, y, w, h, paragraphs, name, anchor=MSO_ANCHOR.TOP, fill=None, margin=0.0, line=None):
    """paragraphs: list of dicts {runs: [(text, opts)], size, bullet, align, after}"""
    if h is None:
        h = est_h(paragraphs, w, margin)
    if fill is None:
        box = shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    else:
        box = shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        box.adjustments[0] = 0.08
        box.fill.solid()
        box.fill.fore_color.rgb = fill
        if line is None:
            box.line.fill.background()
        else:
            box.line.color.rgb = line
            box.line.width = Pt(1.5)
        box.shadow.inherit = False
    box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ('margin_left', 'margin_right', 'margin_top', 'margin_bottom'):
        setattr(tf, side, Inches(margin))
    for i, p in enumerate(paragraphs):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = p.get('align', PP_ALIGN.LEFT)
        size = p.get('size', BODY)
        if p.get('bullet'):
            _bullet(para, size)
        para.space_after = Pt(p.get('after', 10))
        para.line_spacing = p.get('spacing', 1.05)
        for text, opts in p['runs']:
            r = para.add_run()
            r.text = text
            _font(r, size, **opts)
    box.est_height = h
    return box


def P(*runs, size=BODY, bullet=False, align=PP_ALIGN.LEFT, after=10):
    out = [(r, {}) if isinstance(r, str) else r for r in runs]
    return {'runs': out, 'size': size, 'bullet': bullet, 'align': align, 'after': after}


def B(text, **opts):
    return (text, dict(bold=True, **opts))


def M(text):
    return (text, dict(color=MUTED))


def circle(x, y, d, label, name, fill=GOLD, color=CARDINAL, size=30):
    c = shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.name = name
    c.fill.solid(); c.fill.fore_color.rgb = fill
    c.line.fill.background(); c.shadow.inherit = False
    tf = c.text_frame
    for side in ('margin_left', 'margin_right', 'margin_top', 'margin_bottom'):
        setattr(tf, side, 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = str(label); _font(r, size, bold=True, color=color)
    return c


def heading(x, y, w, number, title):
    d = 0.9
    circle(x, y, d, number, f'Section {number} marker')
    text_box(x + d + 0.3, y - 0.05, w - d - 0.3, d + 0.1, [P(B(title, color=CARDINAL), size=40, after=0)],
             f'Section {number} title', anchor=MSO_ANCHOR.MIDDLE)
    return y + d + 0.35


def picture(path, x, y, w, alt, name):
    pic = shapes.add_picture(path, Inches(x), Inches(y), width=Inches(w))
    pic.name = name
    pic._element.nvPicPr.cNvPr.set('descr', alt)
    return y + pic.height / 914400


def connector(x1, y1, x2, y2, name, head=True, color=MUTED, width=3):
    c = shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.name = name
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if head:
        ln = c.line._get_or_add_ln()
        tail = etree.SubElement(ln, qn('a:tailEnd'))
        tail.set('type', 'triangle'); tail.set('w', 'med'); tail.set('len', 'med')
    return c


def block(x, y, w, h, title, sub, name, fill=GRAY_CARD):
    paras = [P(B(title), size=22, align=PP_ALIGN.CENTER, after=0)]
    if sub:
        paras.append(P(M(sub), size=18, align=PP_ALIGN.CENTER, after=0))
    return text_box(x, y, w, h, paras, name, anchor=MSO_ANCHOR.MIDDLE, fill=fill, margin=0.08)


def caption(x, y, w, text, name, size=SMALL):
    t = text_box(x, y, w, None, [P(M(text), size=size, after=0)], name)
    return y + t.est_height


def bullets(x, y, w, items, name, size=BODY):
    paras = [P(*item, size=size, bullet=True, after=(8 if i < len(items) - 1 else 0)) for i, item in enumerate(items)]
    t = text_box(x, y, w, None, paras, name)
    return y + t.est_height


def tiles(x, y, w, items, name, h=1.5, number_size=40, label_size=19, gap=0.25, fills=None):
    """A row of stat tiles: items = [(number, label)]."""
    n = len(items)
    tw = (w - gap * (n - 1)) / n
    for i, (num, label) in enumerate(items):
        fill = fills[i] if fills else TINT
        text_box(x + i * (tw + gap), y, tw, h, [
            P(B(num, color=CARDINAL), size=number_size, align=PP_ALIGN.CENTER, after=0),
            P((label, dict(color=INK)), size=label_size, align=PP_ALIGN.CENTER, after=0)],
            f'{name} {i + 1}', fill=fill, margin=0.1, anchor=MSO_ANCHOR.MIDDLE)
    return y + h


def table(x, y, w, rows, widths, name, row_h=0.6, size=24, highlight=None, bold_cells=()):
    shape = shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    shape.name = name
    tbl = shape.table
    for c, cw in enumerate(widths):
        tbl.columns[c].width = Inches(cw)
    tblPr = shape._element.graphic.graphicData.tbl.tblPr
    for el in list(tblPr):
        if el.tag == qn('a:tableStyleId'):
            tblPr.remove(el)
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(row_h)
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = CARDINAL if r == 0 else (TINT if r == highlight else (WHITE if r % 2 else GRAY_CARD))
            cell.margin_left = cell.margin_right = Inches(0.12)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.RIGHT
            run = p.add_run(); run.text = val
            _font(run, size, bold=(r == 0 or (r, c) in bold_cells), color=WHITE if r == 0 else INK)
    return y + row_h * len(rows)


# ------------------------------------------------------------------ title
text_box(1.0, 5.25, 46.0, 2.3, [
    P(B('Predicting Battery Remaining Useful Life under Unseen Usage Conditions'), size=64, align=PP_ALIGN.CENTER, after=0),
    P(B('with LSTM, Attention and Swish', color=CARDINAL), size=54, align=PP_ALIGN.CENTER, after=0),
], 'Poster title', anchor=MSO_ANCHOR.MIDDLE)
text_box(1.0, 7.7, 46.0, 0.8, [
    P(('Junbo Shim', dict(bold=True)), M('   |   junboshi@usc.edu   |   github.com/junbo9/battery-rul-lstm-attention'),
      size=32, align=PP_ALIGN.CENTER, after=0),
], 'Author line', anchor=MSO_ANCHOR.MIDDLE)

W = 10.9
COLS = [1.0, 12.7, 24.4, 36.1]
TOP = 9.4
GAP = 0.7           # space between sections
ends = []

# ================================================================== column 1: motivation, dataset
x = COLS[0]
y = heading(x, TOP, W, 1, 'Why battery life matters')
t = text_box(x, y, W, None, [
    P('Remaining useful life (', B('RUL'), ') is the amount of use left before a battery\'s capacity falls to 80% '
      'of rated. Accurate RUL prediction supports:', after=8)], 'Motivation lead')
y += t.est_height + 0.15
y = bullets(x, y, W, [
    (B('Owners:'), ' deciding when to replace a battery'),
    (B('Makers:'), ' designing warranties for different usage patterns'),
    (B('Second-life buyers:'), ' valuing used cells, which can have the same capacity but very different remaining lives'),
], 'Motivation bullets')
y += 0.3
t = text_box(x, y, W, None, [P('Usage matters. In this dataset:', after=0)],
             'Usage lead')
y += t.est_height + 0.15
y = tiles(x, y, W, [('2.5×', 'longer life at 20–40% depth\nof discharge than above 80%'),
                    ('1.5×', 'life spread between cells cycled\nthe same way (up to 3.1×)')],
          'Usage callout', h=1.85, number_size=52, label_size=20, gap=0.35)
y += 0.3
question = [P(B('Research gap: '), 'most RUL studies use one or a few test conditions, so models can do well by '
              'recognizing the condition.', size=26, after=8),
            P(B('Research question: '), 'does an LSTM with attention and Swish predict RUL better than simpler '
              'models on usage conditions excluded from training?', size=26, after=0)]
Q_H = est_h(question, W, 0.25)
text_box(x, y, W, Q_H, question, 'Research question card', fill=TINT, margin=0.25, anchor=MSO_ANCHOR.MIDDLE)
y += Q_H + GAP

y = heading(x, y, W, 2, 'Dataset: ISU-ILCC')
y = tiles(x, y, W, [('245', 'cells\nused'), ('63', 'usage\nconditions'), ('3,956', 'capacity\ntests'), ('11 GB', 'raw\nrecords')],
          'Dataset tile', h=1.55, number_size=36, label_size=19, gap=0.2)
y += 0.3
y = bullets(x, y, W, [
    ('Li-polymer pouch cells: NMC/graphite, 250 mAh, 3.0–4.2 V',),
    ('Neware cyclers at Iowa State and Iowa Lakes CC; cells in incubators at ', B('30 °C')),
    ('Each cycle: CC-CV charge, then CC discharge to a voltage cutoff that sets the depth of discharge (DoD)',),
    ('Capacity test at C/5 ', B('every 7 days'), ' until capacity < 80% of rated',),
    ('63 groups of up to 4 cells, each with its own charge rate, discharge rate and DoD',),
], 'Dataset bullets', size=26)
y += 0.3
y = picture(img('conditions_lifetime.png'), x, y, W,
            'Left: charge rate against discharge rate of the 63 groups, colored by depth of discharge. '
            'Right: lifetime of the 245 cells against depth of discharge; deeper cycling shortens life.',
            'Conditions and lifetime figure')
y = caption(x, y + 0.1, W, 'Left: the 63 test conditions. Right: deeper cycling shortens life, but cells cycled the same '
            'way still differ.', 'Conditions caption')
ends.append(y)

# ================================================================== column 2: labels, method step by step
x = COLS[1]
y = heading(x, TOP, W, 3, 'From tests to RUL labels')
t = text_box(x, y, W, None, [
    P('Usage is counted in ', B('equivalent full cycles'), ' (EFC = discharged Ah / 0.25 Ah), so that shallow and deep '
      'cycling are comparable. End of life is interpolated where the capacity crosses 200 mAh, and ',
      B('RUL = EFC at end of life − EFC so far'), '.', after=0)], 'Labels text')
y += t.est_height + 0.2
FADE_W = 7.6
y = picture(img('capacity_fade.png'), x + (W - FADE_W) / 2, y, FADE_W,
            'Capacity against equivalent full cycles for all 245 cells, colored by depth of discharge; deep cycling fades fastest.',
            'Capacity fade figure')
y = caption(x, y + 0.05, W, 'Capacity fades slowly, then drops after a knee. Deep cycling (yellow) wears cells out fastest.',
            'Capacity fade caption')
y += 0.3
rows = [('Test', 'Capacity (mAh)', 'EFC so far', 'RUL (EFC)'),
        ('1', '283.3', '0.0', '284.9'), ('2', '242.5', '27.1', '257.9'), ('3', '236.9', '55.4', '229.5'),
        ('4', '233.2', '112.1', '172.8'), ('5', '230.6', '168.2', '116.8'), ('6', '223.6', '222.9', '62.0'),
        ('7', '205.6', '275.2', '9.7')]
y = table(x, y, W, rows, [1.6, 3.3, 3.0, 3.0], 'Worked example table', row_h=0.47, size=21)
y = caption(x, y + 0.1, W, 'Example: cell G36C4 (2.07C charge, 0.50C discharge, 93% DoD) reached end of life at '
            '284.9 EFC. Its 7 rows form one input sequence.', 'Worked example caption')
y += GAP

y = heading(x, y, W, 4, 'Method, step by step')
steps = [
    ('Raw records', '251 cells × 2 JSON files (RPT + cycling), 11 GB'),
    ('Per-test table', 'capacity, EFC, RUL, 3 conditions: 3,956 rows'),
    ('Features', '+ capacity lost, + fade slope: 7 inputs, log RUL'),
    ('Sequences', 'one per cell, padded to 59 tests: 245 × 59 × 7'),
    ('Group split', '5-fold GroupKFold: 12–13 unseen groups per fold'),
    ('Train', '3 LSTM variants, quantile LSTM, 2 forests; 5 seeds'),
    ('Evaluate', 'MAE, RMSE, error by life stage, interval coverage'),
    ('Predict a new cell', 'capacity history + conditions → RUL and interval'),
]
SH, SG, D = 0.84, 0.12, 0.66
connector(x + D / 2, y + SH / 2, x + D / 2, y + (len(steps) - 1) * (SH + SG) + SH / 2, 'Step timeline',
          head=False, color=LINE_GRAY, width=4)
for i, (title, detail) in enumerate(steps):
    ys = y + i * (SH + SG)
    learning = i >= 4
    circle(x, ys + (SH - D) / 2, D, i + 1, f'Step {i + 1} marker', size=24,
           fill=GOLD if learning else RGBColor(0xDD, 0xDD, 0xDD), color=CARDINAL if learning else INK)
    text_box(x + D + 0.25, ys, W - D - 0.25, SH, [
        P(B(title), size=22, after=0), P((detail, dict(color=INK)), size=20, after=0)],
        f'Step {i + 1}', fill=TINT if learning else GRAY_CARD, margin=0.06, anchor=MSO_ANCHOR.MIDDLE)
y += len(steps) * (SH + SG) - SG
y = caption(x, y + 0.12, W, 'Gray: data preparation. Gold: training and testing on unseen groups.',
            'Method caption')
ends.append(y)

# ================================================================== column 3: model, results, error over life
x = COLS[2]
y = heading(x, TOP, W, 5, 'Model')
bw, bh, gap = 5.5, 0.82, 0.3
bx = x + 0.2
mid = bx + bw / 2
yi = y
block(bx, yi, bw, bh, 'Weekly tests 1..k', '7 inputs per test', 'Model block input')
yl = yi + bh + gap
block(bx, yl, bw, bh, 'LSTM', '32 hidden units', 'Model block LSTM')
aw, ah = 4.4, 0.95
ax_ = bx + bw + 0.7
ay = yl + bh + 0.12
block(ax_, ay, aw, ah, 'Causal self-attention', 'over h₁ .. hₖ', 'Model block attention', fill=TINT)
yc = ay + ah + 0.25
block(bx, yc, bw, bh, 'Concatenate', '[hₖ ; cₖ]', 'Model block concatenate')
ys = yc + bh + gap
block(bx, ys, bw, bh, 'Linear + Swish', 'swish(z) = z · σ(z)', 'Model block swish', fill=TINT)
yo = ys + bh + gap
block(bx, yo, bw, bh, 'Linear → log RULₖ', 'RUL in EFC', 'Model block output')
connector(mid, yi + bh, mid, yl, 'Arrow input to LSTM')
connector(mid, yl + bh, mid, yc, 'Arrow LSTM to concatenate')
connector(bx + bw, yl + bh / 2, ax_ + aw / 2, ay, 'Arrow LSTM to attention')
connector(ax_ + aw / 2, ay + ah, bx + bw, yc + bh / 2, 'Arrow attention to concatenate')
connector(mid, yc + bh, mid, ys, 'Arrow concatenate to linear')
connector(mid, ys + bh, mid, yo, 'Arrow linear to output')
y = yo + bh + 0.2
y = caption(x, y, W, 'Causal mask: no prediction sees future tests. 11,585 parameters; early stopping on held-out groups.',
            'Model caption')
y += GAP

y = heading(x, y, W, 6, 'Results on unseen conditions')
rows = [('Model', 'MAE (EFC)', '5-run avg.'),
        ('Random forest, conditions only', '203.0', '–'),
        ('Random forest, same 7 inputs', '137.7', '–'),
        ('LSTM + Swish', '149.4', '142.6'),
        ('LSTM + attention + ReLU', '147.8', '140.7'),
        ('LSTM + attention + Swish', '147.4', '140.4')]
y = table(x, y, W, rows, [6.1, 2.4, 2.4], 'Results table', row_h=0.62, size=22, highlight=5, bold_cells={(2, 1)})
y += 0.3
y = bullets(x, y, W, [
    ('Conditions + current capacity: forest at ', B('155 EFC'), '.'),
    ('LSTM variants within 2.0 EFC; seed spread 3.7–5.4.',),
    ('More training groups: LSTM–forest gap 28 → 10 EFC.',),
], 'Results takeaways')
y += GAP

y = heading(x, y, W, 7, "Error over a cell's life")
LIFE_W = 8.4
y = picture(img('error_over_life.png'), x + (W - LIFE_W) / 2, y, LIFE_W,
            'MAE by share of life used: all models about 220 EFC in the first 20% of life, worse than the mean life of the other cells in the same group (179 EFC); history-based models fall to 32 to 40 EFC near the end.',
            'Error over life figure')
t = text_box(x, y + 0.15, W, None, [
    P('Gray: mean life of the group\'s other cells. It beats every model early on (', B('179'), ' vs. about ',
      B('220 EFC'), '); history-based models pass it after about 40% of life.', after=0)], 'Error over life takeaway')
y += 0.15 + t.est_height
ends.append(y)

# ================================================================== column 4: intervals, conclusions, limitations
x = COLS[3]
y = heading(x, TOP, W, 8, 'Prediction intervals')
t = text_box(x, y, W, None, [
    P('A quantile LSTM (pinball loss) predicts the 10th, 50th and 90th percentiles of RUL. How often does the 10–90% '
      'interval contain the true RUL (target 80%)?', after=0)], 'Intervals lead')
y += t.est_height + 0.25
y = tiles(x, y, W, [('33%', 'Spread of five\ntraining runs'),
                    ('73%', 'Quantile LSTM\n10–90% interval'),
                    ('76%', 'Split-conformal\ncalibration')],
          'Coverage callout', h=1.9, number_size=50, label_size=19, gap=0.3, fills=[GRAY_CARD, GRAY_CARD, TINT])
y += 0.3
y = picture(img('prediction_intervals.png'), x, y, W,
            'Median prediction and 10 to 90 percent prediction interval for four held-out cells; the interval narrows with age and misses cell G63C4.',
            'Prediction interval figure')
y = caption(x, y + 0.1, W, 'The interval narrows from about 665 to 88 EFC, but in the last 20% of life it misses '
            '31% of true RULs (28% after calibration). G63C4 outlived its group and lies above it.', 'Prediction interval caption')
y += 0.35
card = [P(B('In practice: '), 'a warranty is set before any fade is observed, which corresponds to the conditions-only '
          'model, whose error (203 EFC) is about a quarter of the median lifetime. Predictions from a few early capacity '
          'tests should be read as intervals, not point values.', size=26, after=0)]
CARD_H = est_h(card, W, 0.25)
text_box(x, y, W, CARD_H, card, 'In practice card', fill=TINT, margin=0.25, anchor=MSO_ANCHOR.MIDDLE)
y += CARD_H + GAP

y = heading(x, y, W, 9, 'Conclusions')
y = bullets(x, y, W, [
    ('Early in life, the mean life of other cells under the same condition beats every model; models using capacity history pass it only after about 40% of life.',),
    ('The LSTM did not outperform a random forest on the same inputs, whose edge comes mostly from the current capacity; attention and Swish had no measurable effect.',),
    ('Split-conformal calibration lifts interval coverage from 73% to 76% (target 80%).',),
    ('Three ΔQ(V) features: forest ', B('138 → 132 EFC'), '; first 20% of life only 218 → 215.'),
], 'Conclusions')
y += GAP

y = heading(x, y, W, 10, 'Limitations')
y = bullets(x, y, W, [
    ('Small 250 mAh lab cells at 30 °C with constant currents; untested at other temperatures, under dynamic loads or below 0.49C discharge',),
    ('Settings were selected on the test folds, so deep-model errors may be optimistic',),
    ('Usage protocol assumed known from the first test (after 30 measured cycles: 142.9 EFC)',),
], 'Limitations')
ends.append(y)

# ------------------------------------------------------------------ references
refs = [
    P(B('References  ', color=MUTED),
      M('T. Li et al., Cell Rep. Phys. Sci., 2024; A. Thelen et al., ISU-ILCC dataset, 2023  ·  '
        'X. Gu et al., Renew. Sustain. Energy Rev., 2024  ·  '
        'S. Hochreiter & J. Schmidhuber, Neural Comput., 1997  ·  A. Vaswani et al., NeurIPS, 2017  ·  '
        'P. Ramachandran et al., arXiv:1710.05941, 2017  ·  K. A. Severson et al., Nature Energy, 2019  ·  '
        'Y. Romano et al., NeurIPS, 2019  ·  P. M. Attia et al., J. Electrochem. Soc., 2022'),
      size=17, after=0)]
REF_Y = 35.05
text_box(1.0, REF_Y, 46.0, None, refs, 'References')
print('column ends:', [round(e, 2) for e in ends], 'limit', REF_Y - 0.25)

import datetime as _dt
cp = prs.core_properties
cp.title = 'Predicting Battery Remaining Useful Life under Unseen Usage Conditions with LSTM, Attention and Swish'
cp.author = 'Junbo Shim'
cp.last_modified_by = 'Junbo Shim'
cp.modified = _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None, microsecond=0)
out = sys.argv[2] if len(sys.argv) > 2 else 'battery_rul_poster.pptx'
prs.save(out)
shutil.rmtree(WORK, ignore_errors=True)
print('Wrote', out)
print('saved')
