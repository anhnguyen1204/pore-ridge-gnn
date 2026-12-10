"""Emit figures/architecture.drawio -- editable in app.diagrams.net or the desktop app.

Run after make_figure_assets.py: `python visualization/make_arch_drawio.py`.

STATUS: superseded. The figure actually used by the paper is
figures/architecture-3.drawio, hand-edited in draw.io from this script's output.
Edit that file, not this one. This script is kept only to re-bootstrap a layout
from scratch (it re-embeds the panels from make_figure_assets.py as base64, so the
result is self-contained), and it now writes to architecture_generated.drawio so
it cannot overwrite the live figure.

Three things this layout is deliberate about:

* **The message-passing block shows ONE round, coupled, with a x4 recurrence** --
  not four columns of independent node/edge boxes. RidgeGraphNet's rounds are not
  parallel streams: conv(h, edge_index, e) reads the edge features, and the edge
  update that follows reads the *just-updated* h. Four side-by-side columns drew
  that as two independent pipelines, which is the opposite of what happens, and
  spent ~450px repeating an identical box to do it.
* **Text budget.** Stage NAMES and equation NUMBERS only; the equations live in
  Section 3. Spelling them out forced ~275px boxes and a 4.2:1 canvas, which at
  \\textwidth renders ~4cm tall with 4pt labels. Keep new labels short.
* **Fonts and colours are pinned** (see FONT below) so the figure does not inherit
  draw.io's dark theme, which silently made every caption invisible.
"""

import base64
from pathlib import Path
from xml.sax.saxutils import escape

REPO = Path(__file__).resolve().parent.parent
FIGS = REPO / 'report' / 'figures'
# Writes to a *_generated name on purpose. figures/architecture-3.drawio is the
# live, hand-edited figure and is the source of truth; re-running this script must
# never be able to overwrite it. Use this only to re-bootstrap a layout from
# scratch, then diff what you want across by hand.
OUT  = FIGS / 'architecture_generated.drawio'

NODE_C, NODE_S = '#E3F6FA', '#0092A8'      # node stream (cyan) -- matches pore colour
EDGE_C, EDGE_S = '#FDE7EC', '#D0103A'      # edge stream (crimson) -- matches sample colour
CNN_C,  CNN_S  = '#EDF2FB', '#4A75B0'
HEAD_C, HEAD_S = '#F3EDFA', '#7B54A8'
GREY           = '#8A8A8A'

# Sized so that at \textwidth (17.5cm) the stage captions land near 8pt and the
# smallest annotations stay near 6pt. Recheck both if you change the canvas width.
F_STAGE, F_BODY, F_SMALL = 22, 18, 15

IMG = 140                                  # side of every fingerprint panel
TOP, BOT, MID = 60, 370, 215               # y of the top / bottom / centre band

# wacv.sty line 35 does \RequirePackage{times}, so the paper body is Times --
# match it or the figure reads as a different document. fontColor must be
# explicit on every cell: draw.io's dark theme recolours default-coloured text to
# white, which made every caption vanish against the dark canvas.
FONT = 'fontFamily=Times New Roman;fontColor=#111111;'

cells, _uid = [], [0]


def uid(p='c'):
    _uid[0] += 1
    return f'{p}{_uid[0]}'


def add(style, x, y, w, h, value='', parent='1'):
    i = uid()
    val = escape(value).replace('\n', '&#10;')
    cells.append(f'<mxCell id="{i}" value="{val}" style="{style}" vertex="1" '
                 f'parent="{parent}"><mxGeometry x="{x}" y="{y}" width="{w}" '
                 f'height="{h}" as="geometry" /></mxCell>')
    return i


def img(png, x, y, w, h):
    b64 = base64.b64encode((FIGS / png).read_bytes()).decode()
    return add(f'shape=image;html=1;imageAspect=0;aspect=fixed;'
               f'labelBackgroundColor=none;image=data:image/png,{b64}', x, y, w, h)


def box(text, x, y, w, h, fill, stroke, fs=F_BODY, extra=''):
    return add(f'rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor={fill};'
               f'strokeColor={stroke};fontSize={fs};verticalAlign=middle;'
               f'align=center;spacing=4;{FONT}{extra}', x, y, w, h, text)


def label(text, cx, y, w=170, fs=F_STAGE, bold=1, lines=1):
    """Stage caption, centred on cx (the stage's own centre), like the reference.

    `lines` must match how many lines the text actually wraps to at this width --
    an undersized box overflows down into whatever sits beneath it.
    """
    return add(f'text;html=1;align=center;verticalAlign=top;whiteSpace=wrap;'
               f'fontSize={fs};fontStyle={bold};strokeColor=none;fillColor=none;'
               f'{FONT}', cx - w / 2, y, w, fs * 1.35 * lines, text)


def arrow(src, dst, color, exx='', text='', w=12, ew=26, via=()):
    """Block arrow; source/target attached so dragging a stage keeps it connected.

    `via` is a list of (x, y) waypoints. Needed whenever the two endpoints share a
    coordinate -- edgeStyle=none draws straight segments, so a same-x pair with no
    waypoints degenerates into a line back through the shapes themselves.
    """
    i = uid('e')
    pts = ''
    if via:
        pts = ('<Array as="points">'
               + ''.join(f'<mxPoint x="{x}" y="{y}" />' for x, y in via)
               + '</Array>')
    cells.append(
        f'<mxCell id="{i}" value="{escape(text)}" style="edgeStyle=none;html=1;'
        f'shape=flexArrow;endArrow=classic;rounded=1;fillColor={color};'
        f'strokeColor={color};width={w};endWidth={ew};endSize=5;startSize=5;'
        f'fontSize={F_SMALL};labelBackgroundColor=#FFFFFF;{FONT}{exx}" edge="1" '
        f'parent="1" source="{src}" target="{dst}">'
        f'<mxGeometry relative="1" as="geometry">{pts}</mxGeometry></mxCell>')


# ── stage 1: inputs ─────────────────────────────────────────────────────────
in_img = img('arch_input.png', 40, TOP, IMG, IMG)
in_por = img('arch_pores.png', 40, BOT, IMG, IMG)
label('input image', 110, TOP + IMG + 8)
label('pores  P', 110, BOT + IMG + 8)
label('given, not detected', 110, BOT + IMG + 44, fs=F_SMALL, bold=0)

# ── stage 2: backbone / candidate rule ──────────────────────────────────────
cnn = add(f'shape=cube;whiteSpace=wrap;html=1;boundedLbl=1;backgroundOutline=1;'
          f'darkOpacity=0.05;darkOpacity2=0.1;fillColor={CNN_C};strokeColor={CNN_S};'
          f'fontSize={F_BODY};size=12;{FONT}', 220, TOP + 22, 140, 96,
          'ResNet-18\ntrunc. layer2')
# <sub> instead of U+1D62/U+2C7C: Times New Roman has no Phonetic Extensions
# subscripts, so those fall back to another face or render as tofu.
rule = box('‖p<sub>i</sub> − p<sub>j</sub>‖ ≤ γ d̄',
           220, BOT + 22, 140, 96, NODE_C, NODE_S)
label('backbone', 290, TOP + IMG + 8)
label('candidate rule', 290, BOT + IMG + 8)
label('Eq. (1)', 290, BOT + IMG + 44, fs=F_SMALL, bold=0)

# ── stage 3: intermediate products ──────────────────────────────────────────
img('arch_fm3.png', 419, TOP - 12, 130, 130)
img('arch_fm2.png', 412, TOP - 6,  130, 130)
fm = img('arch_fm1.png', 405, TOP,  130, 130)
cand = img('arch_candidates.png', 405, BOT, IMG, IMG)
label('feature map  F', 475, TOP + IMG + 8)
label('C × H/4 × W/4', 475, TOP + IMG + 44, fs=F_SMALL, bold=0)
label('candidates  E', 475, BOT + IMG + 8)
label('≈ 35 : 1 negatives', 475, BOT + IMG + 44, fs=F_SMALL, bold=0)

# ── stage 4: sampling ───────────────────────────────────────────────────────
samp = img('arch_sampling.png', 590, MID, IMG, IMG)
label('sampling  φ(F, ·)', 660, MID + IMG + 8, w=215)
label('bilinear, differentiable', 660, MID + IMG + 44, w=215, fs=F_SMALL, bold=0)

# ── stage 5: node / edge features ───────────────────────────────────────────
# Both boxes now say what is actually in the vector. Previously the node box read
# only "node feature", so the two looked like different kinds of object.
nf = box('node feature\nCNN feature at pore  ‖  (x̄, ȳ)\nEq. (2)',
         775, TOP + 5, 195, 118, NODE_C, NODE_S, fs=F_SMALL)
ef = box('edge feature\nk CNN samples  ‖  ℓ, sinθ, cosθ, s²\n'
         'Eq. (3)   ·   2 directed copies',
         775, BOT + 2, 195, 136, EDGE_C, EDGE_S, fs=F_SMALL)

# ── stage 6: message passing (one round, coupled, x4) ───────────────────────
GX, GY, GW, GH = 1035, TOP - 5, 330, 455
grp = add(f'rounded=0;html=1;dashed=1;dashPattern=8 8;fillColor=none;'
          f'strokeColor={GREY};strokeWidth=2;', GX, GY, GW, GH, '')
nup = box('node update\nTransformerConv, 4 heads\nEq. (6–7)  + residual',
          GX + 20, GY + 55, 200, 125, NODE_C, NODE_S, fs=F_SMALL)
eup = box('edge update\nMLP on [ h<sub>i</sub> ‖ e<sub>ij</sub> ‖ h<sub>j</sub> ]\n'
          'Eq. (9–10)  + residual',
          GX + 20, GY + 265, 200, 125, EDGE_C, EDGE_S, fs=F_SMALL)
label('message passing', GX + GW / 2, GY + GH + 8, w=GW)
label('node first, then edge', GX + GW / 2, GY + GH + 44, w=GW, fs=F_SMALL, bold=0)

# ── stage 7: head ───────────────────────────────────────────────────────────
head = box('logit → σ\naverage the 2\ndirected copies\nkeep if ≥ τ',
           1425, MID, 150, IMG, HEAD_C, HEAD_S, fs=F_SMALL)
label('edge head', 1500, MID + IMG + 8)
label('Eq. (11),  τ from val', 1500, MID + IMG + 44, fs=F_SMALL, bold=0)

# ── stage 8: output ─────────────────────────────────────────────────────────
out = img('arch_output.png', 1630, MID, IMG, IMG)
label('output ridges', 1700, MID + IMG + 8)

# ── flow ────────────────────────────────────────────────────────────────────
arrow(in_img, cnn,  CNN_S)
arrow(in_por, rule, NODE_S)
arrow(cnn,  fm,   CNN_S)
arrow(rule, cand, NODE_S)
# F supplies the values, E supplies the structure -- labelled so the merge is not
# read as two interchangeable inputs.
arrow(fm,   samp, CNN_S,  'exitX=1;exitY=0.5;entryX=0;entryY=0.25;', 'values')
arrow(cand, samp, NODE_S, 'exitX=1;exitY=0.5;entryX=0;entryY=0.75;', 'which pairs')
# One sampling op, two read-out patterns. Unlabelled, the fork implied the panel
# depicted both, when it only shows the edge case.
arrow(samp, nf, NODE_S, 'exitX=1;exitY=0.25;entryX=0;entryY=0.5;', 'at each pore')
arrow(samp, ef, EDGE_S, 'exitX=1;exitY=0.75;entryX=0;entryY=0.5;', 'at k points / edge')
arrow(nf, nup, NODE_S, 'exitX=1;exitY=0.5;entryX=0;entryY=0.5;')
arrow(ef, eup, EDGE_S, 'exitX=1;exitY=0.5;entryX=0;entryY=0.5;')
# The coupling four parallel columns could not show: the edge update reads the
# just-updated h, and the next round's node update reads the new e.
arrow(nup, eup, NODE_S, 'exitX=0.5;exitY=1;entryX=0.5;entryY=0;', 'updated h', 8, 18)
arrow(eup, nup, EDGE_S, 'exitX=1;exitY=0.5;entryX=1;entryY=0.5;',
      'new e   × 4 rounds', 8, 18,
      via=[(GX + GW - 35, GY + 327), (GX + GW - 35, GY + 117)])
arrow(eup,  head, EDGE_S, 'exitX=1;exitY=0.85;entryX=0;entryY=0.5;')
arrow(head, out,  HEAD_S)

# ── legend ──────────────────────────────────────────────────────────────────
LX, LY = 1425, MID + IMG + 90
add('rounded=1;arcSize=10;html=1;fillColor=#FFFFFF;strokeColor=#CCCCCC;',
    LX, LY, 265, 84, '')
for n, (fill, stroke, text) in enumerate([
        (NODE_C, NODE_S, 'node stream'),
        (EDGE_C, EDGE_S, 'edge stream (classified)')]):
    y = LY + 15 + n * 37
    add(f'shape=singleArrow;html=1;fillColor={fill};strokeColor={stroke};'
        f'arrowWidth=0.55;arrowSize=0.35;', LX + 16, y, 46, 22, '')
    add(f'text;html=1;align=left;verticalAlign=middle;fontSize={F_SMALL};'
        f'strokeColor=none;fillColor=none;{FONT}', LX + 72, y, 180, 22, text)

# ── assemble ────────────────────────────────────────────────────────────────
body = '\n        '.join(cells)
OUT.write_text(f'''<mxfile host="app.diagrams.net" agent="make_arch_drawio.py" version="24.7.17">
  <diagram name="architecture" id="ridge-arch">
    <mxGraphModel dx="1400" dy="800" grid="1" gridSize="10" guides="1" tooltips="1"
                  connect="1" arrows="1" fold="1" page="1" pageScale="1"
                  background="#FFFFFF" pageWidth="1820" pageHeight="640"
                  math="0" shadow="0">
      <root>
        <mxCell id="0" />
        <mxCell id="1" parent="0" />
        {body}
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
''', encoding='utf-8')
print(f'wrote {OUT}  ({OUT.stat().st_size / 1024:.0f} KB, {len(cells)} cells)')
