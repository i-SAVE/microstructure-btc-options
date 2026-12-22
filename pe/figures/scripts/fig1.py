import sys, datetime as dt
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.makedirs('out', exist_ok=True)
from common import *
from matplotlib.patches import Rectangle, Polygon
setup()

TRAIN, VAL, TEST = '#d9d9d9', '#999999', '#333333'
EDGE = '#b4b4b4'

def canvas(H):
    fig = new_fig(H)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W_MM); ax.set_ylim(H, 0); ax.axis('off')
    return fig, ax

def rect(ax, x, y, w, h, fc='none', ec=INK, lw=0.6, z=2, ls='-'):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))

def txt(ax, x, y, s, **kw):
    kw.setdefault('ha', 'left'); kw.setdefault('va', 'center'); kw.setdefault('zorder', 5)
    return ax.text(x, y, s, **kw)

CARDS = [
    (TRAIN, 'Обучение (до 42 суток)',
     ['Случайный лес оценивает', 'IV по признакам контракта', 'и рынка. Из оценки IV', 'вычисляются дельта', 'и гамма опциона']),
    (VAL, 'Проверка (14 суток)',
     ['Из 380 вариантов при', 'частоте сделок до 10 %', 'выбирают минимум суммы', 'средних издержек на шаг', 'и RMSE с весом κ']),
    (TEST, 'Тест (14 суток)',
     ['В тесте сравнивают', 'выбранное правило', 'с базовой полосой.', 'Отрицательная разность', 'означает выигрыш']),
]

def cards(ax, y0, h=28.0):
    W, GAP = 50.0, 9.0
    for i, (shade, title, lines) in enumerate(CARDS):
        x = i*(W+GAP)
        rect(ax, x+0.15, y0, W-0.3, h, fc='white', ec=EDGE, lw=0.7)
        rect(ax, x+0.15, y0, W-0.3, 1.9, fc=shade, ec=shade, lw=0.7, z=3)
        txt(ax, x+2.4, y0+5.5, title, fontweight='bold')
        ax.plot([x+2.4, x+W-2.4], [y0+8.4]*2, color=EDGE, lw=0.6, zorder=3)
        for k, s in enumerate(lines):
            txt(ax, x+2.4, y0+11.6+3.55*k, s)
        if i < 2:
            cx, cy = x+W+GAP/2, y0+h/2
            ax.add_patch(Polygon([(cx-1.7, cy-2.6), (cx+1.9, cy), (cx-1.7, cy+2.6)], closed=True,
                                 fc='#6e6e6e', ec='none', zorder=4))

# ---------- вариант A: этапы + календарь всех окон
H = 78.0
fig, ax = canvas(H)
txt(ax, 0.0, 2.2, '(а) Выбор правила в каждом окне')
cards(ax, 5.0, h=28.2)

txt(ax, 0.0, 37.2, '(б) Начало теста в 2023 г. Из девяти окон отобраны шесть')
txt(ax, W_MM, 37.2, 'Часы начала шагов', ha='right')
D0, D1 = dt.date(2023, 5, 18), dt.date(2023, 11, 5)
X0, X1 = 12.0, 147.0
def xd(d):
    return X0 + (d-D0).days*(X1-X0)/(D1-D0).days
import csv
with open('data/Fig1_windows.csv', encoding='utf-8-sig') as f:
    calendar = list(csv.DictReader(f))
starts = [dt.date.fromisoformat(a['test_start']) for a in calendar]
hours = {s:int(a['test_start_hours']) for s,a in zip(starts,calendar) if a['used']=='True'}
assert sum(hours.values()) == 1964
Y0, PITCH, BH = 41.8, 3.44, 2.55
day = dt.timedelta(days=1)
for i, s in enumerate(starts):
    y = Y0 + PITCH*i
    ok = s in hours
    segs = [(max(s-56*day, D0), s-14*day, TRAIN), (s-14*day, s, VAL), (s, s+14*day, TEST)]
    for a, b, fc in segs:
        if ok:
            rect(ax, xd(a), y, xd(b)-xd(a), BH, fc=fc, ec='white', lw=0.5, z=3)
        else:
            rect(ax, xd(a), y, xd(b)-xd(a), BH, fc='white', ec='#777777', lw=0.5, z=3, ls=(0, (2.0, 1.2)))
    txt(ax, 0.0, y+BH/2+0.15, f'{s:%d.%m}')
    txt(ax, W_MM, y+BH/2+0.15, f'{hours[s]}' if ok else 'исключено', ha='right')
AY = Y0 + PITCH*9 + 0.4
ax.plot([X0, X1], [AY, AY], color=INK, lw=0.6)
for m in (6, 7, 8, 9, 10, 11):
    d = dt.date(2023, m, 1)
    ax.plot([xd(d)]*2, [AY, AY+0.9], color=INK, lw=0.6)
    txt(ax, xd(d), AY+2.42, f'{d:%d.%m}', ha='center')
end = dt.date(2023, 10, 24)
ax.plot([xd(end)]*2, [Y0-0.6, AY], color=INK, lw=0.7, ls=(0, (3.0, 1.5)), zorder=4)
txt(ax, xd(end)-1.0, Y0+BH/2+0.15, 'конец данных', ha='right')
save(fig, 'Fig1')
