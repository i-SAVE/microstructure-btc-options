import json, sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.makedirs('out', exist_ok=True)
from common import *
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Rectangle
setup()
D = json.load(open('data/fig2_data.json', encoding='utf-8'))
rows = D['rows']
n = len(rows)
best = rows.index('Лес, полный')

H = 70.0
fig = new_fig(H)
axA = ax_mm(fig, 29.0, 15.0, 63.0, 47.0)
axB = ax_mm(fig, 97.0, 15.0, 70.5, 47.0)
OFF = 0.23

def signed(v):
    if abs(v) < 0.005:
        return '0.00'
    return ('+' if v > 0 else DASH_EN) + f'{abs(v):.2f}'

def panel(ax, key, xlim, xticks, dec, xlabel, title, fmt, dx, hint=False):
    d = D[key]
    ax.set_ylim(n-0.5, -1.0 if hint else -0.5)
    if key == 'a':   # выделяем только лучшую по точности оценки IV
        ax.add_patch(Rectangle((xlim[0], best-0.5), xlim[1]-xlim[0], 1.0, fc='#efefef', ec='none', zorder=0))
    for i in range(n-1):
        ax.axhline(i+0.5, color='#c9c9c9', lw=0.4, zorder=1)
    for i, name in enumerate(rows):
        for kind, y, mk, fc, ms in (('calc', i-OFF, 'o', 'white', 4.6), ('mid', i+OFF, 's', INK, 4.0)):
            o = d[name][kind]
            has_ci = o['hi'] > o['lo']
            if has_ci:
                ax.errorbar(o['est'], y, xerr=[[o['est']-o['lo']], [o['hi']-o['est']]],
                            fmt='none', ecolor=INK, elinewidth=0.8, capsize=1.6, capthick=0.7, zorder=3)
            ax.plot(o['est'], y, ls='none', marker=mk, ms=ms, mfc=fc, mec=INK, mew=0.9, zorder=4)
            if has_ci:
                bold = (key == 'a' and i == best)
                ax.text(o['hi']+dx, y+0.02, fmt(o['est']), ha='left', va='center',
                        fontweight='bold' if bold else 'normal', zorder=5)
    ax.set_xlim(*xlim); ax.set_xticks(xticks); fmt_axis(ax.xaxis, dec)
    ax.set_yticks(range(n))
    style_axes(ax, grid='x')
    ax.set_xlabel(xlabel, labelpad=2.5)
    ax.set_title(title, loc='left', pad=4.5)

panel(axA, 'a', (0, 0.455), [0, 0.1, 0.2, 0.3, 0.4], 1, 'RMSE, доли единицы',
      '(а) Ошибка оценки IV', lambda v: f'{v:.3f}', 0.011)
axA.set_yticklabels(rows); axA.tick_params(axis='y', length=0)

panel(axB, 'b', (-3.45, 2.6), [-3, -2, -1, 0, 1], 0, 'Относительно постоянной IV, USDT',
      '(б) Снижение RMSE хеджирования', signed, 0.13, hint=True)
axB.set_yticklabels([]); axB.tick_params(axis='y', length=0)
axB.axvline(0, color=INK, lw=0.7, ls=(0, (3.0, 1.5)), zorder=2)
axB.text(-0.14, -0.75, '\u2190 хуже', ha='right', va='center')
axB.text(0.14, -0.75, 'лучше \u2192', ha='left', va='center')
axB.text(0.14, 0.0, 'эталон (0)', ha='left', va='center')

class CIKey:
    pass
class CIHandler(HandlerBase):
    def create_artists(self, legend, orig, x0, y0, w, h, fontsize, trans):
        ym = y0 + h/2
        kw = dict(color=INK, transform=trans)
        return [Line2D([x0, x0+w], [ym, ym], lw=0.8, **kw),
                Line2D([x0, x0], [ym-1.9, ym+1.9], lw=0.8, **kw),
                Line2D([x0+w, x0+w], [ym-1.9, ym+1.9], lw=0.8, **kw)]

hs = [Line2D([], [], ls='none', marker='o', ms=4.6, mfc='white', mec=INK, mew=0.9),
      Line2D([], [], ls='none', marker='s', ms=4.0, mfc=INK, mec=INK, mew=0.9),
      CIKey()]
fig.legend(hs, ['Расчётная цена биржи', 'Средняя котировка', '95\u00a0%-й интервал по контрактам'],
           loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.0), handlelength=1.5,
           handler_map={CIKey: CIHandler()}, columnspacing=2.4, handletextpad=0.6)
save(fig, 'Fig2')
