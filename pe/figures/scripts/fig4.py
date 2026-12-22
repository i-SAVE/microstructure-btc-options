import json, sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.makedirs('out', exist_ok=True)
from common import *
import numpy as np
from matplotlib.lines import Line2D
setup()
PV = json.load(open('data/Fig4.provenance.json', encoding='utf-8'))
dates = PV['dates_utc_2023']; Is = PV['I_star']; II = PV['II']
crit = {c['key']: c for c in PV['critical']}
n = len(dates)

H = 80.0
fig = new_fig(H)
AB, AH = 18.5, 52.0
axA = ax_mm(fig, 14.0, AB, 54.0, AH)
axB = ax_mm(fig, 107.0, AB, 60.0, AH)

def rowgrid(ax):
    for i in range(n-1):
        ax.axhline(i+0.5, color='#c9c9c9', lw=0.4, zorder=1)
YTOP = -1.0

# ---------- (а)
flip = [np.sign(a) != np.sign(b) for a, b in zip(Is, II)]
rowgrid(axA)
for i in range(n):
    if flip[i]:
        axA.axhspan(i-0.5, i+0.5, color='#efefef', zorder=0)
OFF = 0.17
for i in range(n):
    yc, ys = i-OFF, i+OFF
    axA.plot([Is[i], II[i]], [yc, ys], color=INK, lw=0.7, zorder=2)
    axA.plot(Is[i], yc, ls='none', marker='o', ms=4.6, mfc='white', mec=INK, mew=0.9, zorder=4)
    axA.plot(II[i], ys, ls='none', marker='s', ms=4.0, mfc=INK, mec=INK, mew=0.9, zorder=4)
axA.set_xlim(-36, 36); axA.set_ylim(n-0.5, YTOP)
axA.set_xticks([-30, -15, 0, 15, 30]); fmt_axis(axA.xaxis)
axA.set_yticks(range(n)); axA.set_yticklabels(dates); axA.tick_params(axis='y', length=0)
style_axes(axA, grid='x')
axA.axvline(0, color=INK, lw=0.7, ls=(0, (3.0, 1.5)), zorder=2)
axA.set_xlabel('Разность, USDT на 1000 шагов', labelpad=2.5)
axA.text(-1.5, -0.74, '\u2190 лучше полосы', ha='right', va='center')
axA.text(1.5, -0.74, 'хуже \u2192', ha='left', va='center')

def sv(v):
    s = f'{abs(v):.2f}'
    return (DASH_EN if v < 0 else '') + s
# столбец значений справа
trA = axA.get_yaxis_transform()
COL = 1.04
for i in range(n):
    axA.text(COL, i, f'{sv(Is[i])} \u2192 {sv(II[i])}', transform=trA, ha='left', va='center',
             fontweight='bold' if flip[i] else 'normal', clip_on=False)
axA.text(COL, -0.74, 'I* \u2192 II', transform=trA, ha='left', va='center', clip_on=False)
fig.text(14.0/168, (AB+AH+1.5)/H, '(а) BTC. Выбранное правило минус полоса', ha='left', va='bottom')

# ---------- (б)
def mf(v):
    if v < 1000:
        return f'{v:.0f}'
    e = int(np.floor(np.log10(v))); m = v/10**e
    return r'$%.1f{\cdot}10^{%d}$' % (m, e)
rowgrid(axB)
OFFB = 0.25
for i, dt in enumerate(dates):
    d = dt[3:] + dt[:2]        # ключи в provenance: ММДД
    for asset, mk, y, ms in (('BTC', 'o', i-OFFB, 4.4), ('ETH', '^', i+OFFB, 4.6)):
        c = crit[asset+d]
        axB.plot([c['q1_reg'], c['old_q1']], [y, y], color=INK, lw=0.7, zorder=2)
        axB.plot(c['q1_reg'], y, ls='none', marker=mk, ms=ms, mfc='white', mec=INK, mew=0.9, zorder=4)
        axB.plot(c['old_q1'], y, ls='none', marker=mk, ms=ms, mfc=INK, mec=INK, mew=0.9, zorder=4)
        axB.text(c['old_q1']*2.1, y+0.02, mf(c['old_q1']), ha='left', va='center', zorder=5)
axB.set_xscale('log'); axB.set_xlim(2.5, 1.5e12); axB.set_ylim(n-0.5, YTOP)
q = [c['q1_reg'] for c in crit.values()]
axB.text(3.4, -0.74, f'М1R  {min(q):.2f}\u2013{max(q):.2f}', ha='left', va='center')
axB.set_xticks([1e1, 1e3, 1e5, 1e7, 1e9])
axB.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, p: r'$10^{%d}$' % int(round(np.log10(v)))))
axB.xaxis.set_minor_locator(ticker.NullLocator())
axB.set_yticks(range(n)); axB.set_yticklabels(dates); axB.tick_params(axis='y', length=0)
style_axes(axB, grid='x')
axB.set_xlabel('Критическое значение (лог. шкала)', labelpad=2.5)
fig.text(98.0/168, (AB+AH+1.5)/H, '(б) Критические значения для BTC и ETH', ha='left', va='bottom')

# ---------- легенды
hA = [Line2D([], [], ls='none', marker='o', ms=4.6, mfc='white', mec=INK, mew=0.9),
      Line2D([], [], ls='none', marker='s', ms=4.0, mfc=INK, mec=INK, mew=0.9)]
fig.legend(hA, ['Расчёт I*', 'Расчёт II'], loc='lower left', bbox_to_anchor=(14.0/168, 4.4/H), ncol=2,
           handlelength=1.0, columnspacing=1.8)
fig.text(14.0/168, 0.6/H, 'Серым выделены окна со сменой знака', ha='left', va='bottom')
hB = [Line2D([], [], ls='none', marker='o', ms=4.4, mfc='white', mec=INK, mew=0.9),
      Line2D([], [], ls='none', marker='o', ms=4.4, mfc=INK, mec=INK, mew=0.9),
      Line2D([], [], ls='none', marker='^', ms=4.6, mfc='white', mec=INK, mew=0.9),
      Line2D([], [], ls='none', marker='^', ms=4.6, mfc=INK, mec=INK, mew=0.9)]
fig.legend(hB, ['BTC, М1R', 'BTC, М1', 'ETH, М1R', 'ETH, М1'], loc='lower left',
           bbox_to_anchor=(107.0/168, 0.0), ncol=2, handlelength=1.0, columnspacing=1.8, labelspacing=0.3)
save(fig, 'Fig4')
