"""Общий стиль для рисунков ПЭ: 168 мм, Times-подобный шрифт 9 pt, оттенки серого."""
import json, itertools, math
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.text import Text
from PIL import Image

from matplotlib import font_manager
FONT = 'Times New Roman' if 'Times New Roman' in font_manager.get_font_names() else 'Liberation Serif'      # метрически совместим с Times New Roman
W_MM = 168.0
FS = 9.0
INK = '#111111'
GRID = '#e2e2e2'
MID = '#8c8c8c'
LIGHT = '#d2d2d2'
DASH_EN = '\u2013'

def setup():
    mpl.rcParams.update({
        'font.family': FONT, 'font.size': FS,
        'axes.labelsize': FS, 'axes.titlesize': FS,
        'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS,
        'axes.linewidth': 0.6, 'axes.edgecolor': INK, 'axes.labelcolor': INK,
        'text.color': INK, 'xtick.color': INK, 'ytick.color': INK,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.major.size': 2.6, 'ytick.major.size': 2.6,
        'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0,
        'axes.unicode_minus': False,
        'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': FONT + ':italic',
        'mathtext.default': 'regular', 'mathtext.cal': FONT, 'mathtext.tt': FONT,
        'mathtext.sf': FONT, 'mathtext.bf': FONT + ':bold',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'svg.hashsalt': 'pe6',
        'lines.solid_capstyle': 'butt',
        'legend.frameon': False, 'legend.handletextpad': 0.4, 'legend.columnspacing': 1.4,
        'legend.borderaxespad': 0.0,
    })

def new_fig(h_mm):
    fig = plt.figure(figsize=(W_MM/25.4, h_mm/25.4), dpi=100)
    fig.patch.set_facecolor('white')
    return fig

def ax_mm(fig, left, bottom, width, height, **kw):
    """Оси по координатам в мм от левого нижнего угла рисунка."""
    W, H = fig.get_size_inches()*25.4
    return fig.add_axes([left/W, bottom/H, width/W, height/H], **kw)

def num_fmt(v, _=None, dec=None):
    """Десятичная точка, короткое тире в отрицательных числах (правила ПЭ)."""
    if dec is None:
        s = f'{v:g}'
    else:
        s = f'{v:.{dec}f}'
    return s.replace('-', DASH_EN)

def fmt_axis(axis, dec=None):
    axis.set_major_formatter(ticker.FuncFormatter(lambda v, p: num_fmt(v, p, dec)))

def style_axes(ax, grid='x', spines=('left', 'bottom')):
    for s in ('top', 'right', 'left', 'bottom'):
        ax.spines[s].set_visible(s in spines)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.4)
    ax.tick_params(length=2.6, width=0.6)

SUP = {'0': '\u2070', '1': '\u00b9', '2': '\u00b2', '3': '\u00b3', '4': '\u2074', '5': '\u2075',
       '6': '\u2076', '7': '\u2077', '8': '\u2078', '9': '\u2079'}
def pow10(k):
    return '10' + ''.join(SUP[c] for c in str(k))

def check_layout(fig, name, tol=0.2):
    """Проверка: размер шрифта 9 pt, тексты в пределах листа, нет пересечений текстов."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.get_size_inches()*fig.dpi
    items = []
    issues = []
    for t in fig.findobj(Text):
        s = t.get_text().strip()
        if not s or not t.get_visible():
            continue
        try:
            bb = t.get_window_extent(r)
        except Exception:
            continue
        if bb.width < 0.5 or bb.height < 0.5:
            continue
        fs = t.get_fontsize()
        if abs(fs - FS) > 1e-6:
            issues.append(f'размер {fs} pt: «{s[:30]}»')
        if bb.x0 < -tol or bb.y0 < -tol or bb.x1 > W+tol or bb.y1 > H+tol:
            issues.append(f'за пределами листа: «{s[:30]}»')
        items.append((s, bb))
    pad = 0.6   # пикс. при 100 dpi
    for (s1, b1), (s2, b2) in itertools.combinations(items, 2):
        if (min(b1.x1, b2.x1)-max(b1.x0, b2.x0) > pad) and (min(b1.y1, b2.y1)-max(b1.y0, b2.y0) > pad):
            issues.append(f'пересечение текстов: «{s1[:25]}» × «{s2[:25]}»')
    return issues

def save(fig, name, outdir='out', dpi=600):
    issues = check_layout(fig, name)
    if issues: raise RuntimeError(issues)
    base = f'{outdir}/{name}'
    fig.savefig(base + '.pdf', facecolor='white',metadata={'CreationDate':None})
    fig.savefig(base + '.svg', facecolor='white',metadata={'Date':None})
    from pathlib import Path
    svg = Path(base+'.svg')
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
    fig.savefig(base + '_rgba.png', dpi=dpi, facecolor='white')
    im = Image.open(base + '_rgba.png').convert('L')   # строго серая шкала
    im.save(base + '.png', dpi=(dpi, dpi), optimize=True)
    import os; os.remove(base + '_rgba.png')
    W, H = fig.get_size_inches()*25.4
    meta = {'size_mm': [round(W, 1), round(H, 1)], 'png_px': list(im.size), 'layout_issues': issues}
    json.dump(meta, open(base + '.layout.json', 'w'), ensure_ascii=False, indent=1)
    print(name, meta)
    return issues
