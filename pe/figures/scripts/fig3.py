import json, sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.makedirs('out', exist_ok=True)
from common import *
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.legend_handler import HandlerTuple
setup()
D = json.load(open('data/fig3_data.json', encoding='utf-8'))
P = D['points']; B = D['bars']

RULES = [  # ключ, подпись, маркер, заливка, размер, zorder
    ('tri',  'Уолли\u2013Уилмотт', '^', INK,     4.3, 3.0),
    ('sq',   'Полоса',           's', MID,     3.4, 3.1),
    ('dia',  'Адаптивный порог', 'D', LIGHT,   3.3, 3.2),
    ('circ', 'Порог',            'o', 'white', 3.8, 3.3),
]
ORDER = ['Порог', 'Полоса', 'Уолли\u2013Уилмотт', 'Адаптивный порог']
R = {r[1]: r for r in RULES}

H = 75.0
fig = new_fig(H)
AL, AB, AW, AH = 11.5, 15.0, 96.0, 53.0
axA = ax_mm(fig, AL, AB, AW, AH)
axB = ax_mm(fig, 126.5, AB, 40.5, AH)

# ---------- (а)
for key, name, mk, fc, ms, z in RULES:
    xs, ys = zip(*P[key])
    axA.plot(xs, ys, ls='none', marker=mk, ms=ms, mfc=fc, mec=INK, mew=0.55, zorder=z)
xs, ys = zip(*P['ring'])
axA.plot(xs, ys, ls='none', marker='o', ms=8.0, mfc='none', mec=INK, mew=0.8, zorder=4)
xs, ys = zip(*P['x'])
axA.plot(xs, ys, ls='none', marker='x', ms=5.2, mec=INK, mew=1.0, zorder=5)
axA.set_xscale('log')
axA.set_xlim(12, 2400); axA.set_ylim(69.3, 82.4)
axA.set_xticks([20, 50, 100, 200, 500, 1000, 2000])
axA.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, p: f'{v:g}'))
axA.xaxis.set_minor_locator(ticker.NullLocator())
axA.set_yticks(range(70, 83, 2)); fmt_axis(axA.yaxis)
style_axes(axA, grid='y')
axA.set_xlabel('Суммарные издержки TC, USDT (логарифмическая шкала)', labelpad=2.5)
axA.set_ylabel('RMSE хеджирования, USDT', labelpad=3.0)
axA.set_title('(а) Издержки и ошибка хеджирования', loc='left', pad=4.5)

# мини-таблица в свободной области: числа по выбранным и контрольным правилам (табл. 3 и 4)
def X(mm): return mm/AW
def Y(mm): return mm/AH
TW, ROW = 51.0, 3.7
x0 = AW - TW
rows = [('h', 'Выбранные правила', 'TC', 'RMSE', None)]
for label,(c,r) in zip(ORDER,P['ring']):
    _,_,mk,fc,ms,_ = R[label]
    rows.append(('r',label,f'{c:.0f}',f'{r:.2f}',(mk,fc,ms)))
rows.append(('h','Контрольные правила','','',None))
for label,(c,r) in zip(['Почасовое','Лиланда'],P['x']):
    rows.append(('r',label,f'{c:.0f}',f'{r:.2f}',('x',INK,4.6)))
th = ROW*len(rows) + 1.4
axA.add_patch(Rectangle((X(x0), 1 - Y(th)), X(TW), Y(th), transform=axA.transAxes,
                        fc='white', ec='#b4b4b4', lw=0.6, zorder=6))
for i, (kind, label, c, r, mk) in enumerate(rows):
    y = 1 - Y(0.7 + ROW*(i + 0.5))
    kw = dict(transform=axA.transAxes, va='center', zorder=7)
    if kind == 'h':
        axA.text(X(x0+1.4), y, label, ha='left', fontweight='bold', **kw)
    else:
        m, fc, ms = mk
        axA.plot([X(x0+2.6)], [y], transform=axA.transAxes, ls='none', marker=m, ms=ms, mfc=fc,
                 mec=INK, mew=1.0 if m == 'x' else 0.55, zorder=7, clip_on=False)
        axA.text(X(x0+5.0), y, label, ha='left', **kw)
    if c:
        axA.text(X(x0+38.6), y, c, ha='right', fontweight='bold' if kind == 'h' else 'normal', **kw)
        axA.text(X(x0+50.2), y, r, ha='right', fontweight='bold' if kind == 'h' else 'normal', **kw)

# ---------- (б) горизонтальные столбики с числами
groups = ['Низкая', 'Средняя', 'Высокая']
GAP = 0.9
centres = []
for g, gname in enumerate(groups):
    for k, name in enumerate(ORDER):
        _, _, mk, fc, ms, _ = R[name]
        y = g*(4+GAP) + k
        v = B[name][g]
        axB.barh(y, v, height=0.92, color=fc, edgecolor=INK, linewidth=0.55, zorder=3)
        axB.text(v+0.25, y+0.05, f'{v:.1f}', ha='left', va='center', zorder=5,
                 fontweight='bold' if v > 10 else 'normal')
    centres.append(g*(4+GAP) + 1.5)
ymax = 2*(4+GAP) + 3
axB.set_ylim(ymax+0.6, -1.9); axB.set_xlim(0, 17.6)
axB.axvline(10, color=INK, lw=0.7, ls=(0, (3.2, 1.6)), zorder=2)
axB.text(10, -1.2, 'ориентир 10\u00a0%', ha='center', va='center',bbox=dict(facecolor='white',edgecolor='none',pad=0.3))
axB.set_yticks(centres); axB.set_yticklabels([g + ' RV' for g in groups]); axB.tick_params(axis='y', length=0)
axB.set_xticks([0, 5, 10, 15]); fmt_axis(axB.xaxis)
style_axes(axB, grid='x')
axB.set_xlabel('Доля шагов, %', labelpad=2.5)
W_, H_ = 168.0, H
fig.text(112.5/W_, (AB+AH+1.6)/H_, '(б) Частота ребалансировки', ha='left', va='bottom')

hs = []
for name in ORDER:
    _, _, mk, fc, ms, _ = R[name]
    hs.append((Rectangle((0, 0), 1, 1, fc=fc, ec=INK, lw=0.55),
               Line2D([], [], ls='none', marker=mk, ms=ms, mfc=fc, mec=INK, mew=0.55)))
fig.legend(hs, ORDER, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0),
           handler_map={tuple: HandlerTuple(ndivide=None, pad=0.9)},
           handlelength=2.4, columnspacing=2.2, handletextpad=0.6)
# проверка: мини-таблица не закрывает точки
fig.canvas.draw()
tb = (AL + x0, AB + AH - th, AL + AW, AB + AH)
hidden = []
for key in ('tri', 'sq', 'dia', 'circ', 'ring', 'x'):
    for cx, cy in P[key]:
        px, py = axA.transData.transform((cx, cy))
        xm, ym = px/fig.dpi*25.4, py/fig.dpi*25.4
        if tb[0]-1.0 <= xm <= tb[2]+1.0 and tb[1]-1.0 <= ym <= tb[3]+1.0:
            hidden.append((key, round(cx, 1), round(cy, 2)))
assert not hidden, hidden
save(fig, 'Fig3')
