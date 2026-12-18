import argparse
import math
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

from . import route
from .top_view import TopView, load_xy

DEFAULT_MAP = Path.home() / 'ros2_ws/maps/os1_20261129_190114/map.ply'

class Editor:
    def __init__(self, window, map_path, route_path):
        self.window = window
        self.route_path = route_path
        self.points, self.links, self.start = {}, {}, None
        self.digest = route.map_digest(map_path)
        if route_path.exists():
            data = route.load(route_path, map_path)
            self.points, self.links, self.start = data['points'], data['next'], data['start']
        self.view = TopView(load_xy(map_path))
        self.mode = tk.StringVar(value='add')
        self.status = tk.StringVar(value='맵을 왼쪽 클릭해 경유점을 추가하세요.')
        self.coordinates = tk.StringVar()
        self.drag = None
        self.redraw_job = None
        self.fitted = False
        window.title('KITECH 패트롤 경로 편집기')
        window.geometry('1200x760')
        window.minsize(760, 450)

        side = ttk.Frame(window, padding=12)
        side.pack(side='left', fill='y')
        ttk.Label(side, text=map_path.name).pack(anchor='w')
        ttk.Label(side, text=str(route_path), wraplength=280).pack(anchor='w', pady=(0, 8))
        self.table = ttk.Treeview(side, columns=('point', 'xy', 'next'), show='headings', selectmode='browse', height=10)
        for column, label, width in [('point', '경유점', 84), ('xy', 'X, Y (m)', 116), ('next', '다음 지점', 74)]:
            self.table.heading(column, text=label)
            self.table.column(column, width=width, stretch=False)
        self.table.pack(fill='x', pady=8)
        self.table.bind('<<TreeviewSelect>>', lambda event: self.queue_redraw())
        for value, label in [('add', '경유점 추가'), ('link', '선택한 경유점의 다음 지점 지정'), ('move', '선택한 경유점 이동')]:
            ttk.Radiobutton(side, text=label, variable=self.mode, value=value).pack(anchor='w')
        for label, action in [('시작점 지정', self.set_start), ('선택 삭제', self.delete), ('경로 저장', self.save), ('맵 전체 보기', self.fit)]:
            ttk.Button(side, text=label, command=action).pack(fill='x', pady=(5, 0))
        ttk.Label(side, text='휠 확대·축소 / 오른쪽 드래그 이동').pack(anchor='w', pady=(15, 0))
        ttk.Label(side, textvariable=self.coordinates).pack(anchor='w')
        ttk.Label(side, textvariable=self.status, wraplength=270).pack(anchor='w', pady=(8, 0))

        self.canvas = tk.Canvas(window, background='#131a23', highlightthickness=0)
        self.canvas.pack(side='right', expand=True, fill='both')
        self.canvas.bind('<Configure>', self.resize)
        self.canvas.bind('<Button-1>', self.clicked)
        self.canvas.bind('<ButtonPress-3>', self.pan_start)
        self.canvas.bind('<B3-Motion>', self.pan)
        self.canvas.bind('<Button-4>', lambda event: self.zoom(event, 1.25))
        self.canvas.bind('<Button-5>', lambda event: self.zoom(event, 0.8))
        self.canvas.bind('<MouseWheel>', lambda event: self.zoom(event, 1.25 if event.delta > 0 else 0.8))
        self.canvas.bind('<Motion>', self.motion)
        self.refresh()

    def size(self):
        return self.canvas.winfo_width(), self.canvas.winfo_height()

    def resize(self, event):
        if not self.fitted and event.width > 60 and event.height > 60:
            self.fit()
        self.queue_redraw()

    def fit(self):
        self.view.fit(*self.size())
        self.fitted = True
        self.queue_redraw()

    def queue_redraw(self):
        if self.redraw_job is None:
            self.redraw_job = self.window.after(16, self.redraw)

    def redraw(self):
        self.redraw_job = None
        width, height = self.size()
        if not self.fitted:
            return
        canvas = self.canvas
        canvas.delete('all')
        pixels = self.view.raster(width, height)
        header = f'P6\n{width} {height}\n255\n'.encode('ascii')
        self.image = tk.PhotoImage(data=header + pixels.tobytes(), format='ppm', master=self.window)
        canvas.create_image(0, 0, image=self.image, anchor='nw')
        step = self.view.grid_step()
        left, top = self.view.world(0, 0, width, height)
        right, bottom = self.view.world(width, height, width, height)
        for index in range(math.ceil(left / step), math.floor(right / step) + 1):
            x, _ = self.view.screen(index * step, 0, width, height)
            canvas.create_line(x, 0, x, height, fill='#375369' if index == 0 else '#273743')
        for index in range(math.ceil(bottom / step), math.floor(top / step) + 1):
            _, y = self.view.screen(0, index * step, width, height)
            canvas.create_line(0, y, width, y, fill='#375369' if index == 0 else '#273743')
        selected = self.table.selection()
        positions = {name: self.view.screen(x, y, width, height) for name, (x, y, _) in self.points.items()}
        for source, target in self.links.items():
            x, y = positions[source]
            tx, ty = positions[target]
            length = math.hypot(tx - x, ty - y)
            if length <= 20:
                continue
            ux, uy = (tx - x) / length, (ty - y) / length
            canvas.create_line(x + 8 * ux - 4 * uy, y + 8 * uy + 4 * ux, tx - 10 * ux - 4 * uy, ty - 10 * uy + 4 * ux, arrow='last', fill='#ffa756', width=2)
        for name, (x, y) in positions.items():
            color = '#5ef0ab' if name == self.start else '#f6d782'
            canvas.create_oval(x - 6, y - 6, x + 6, y + 6, fill=color, outline='white' if name in selected else '#131a23', width=2)
            canvas.create_text(x + 10, y - 9, text=name, anchor='w', fill=color, font=('TkDefaultFont', 11, 'bold'))
        canvas.create_text(14, 12, text=f'+Y ↑   +X →     격자 {step:g} m', anchor='nw', fill='#d4e4f1')

    def pan_start(self, event):
        self.drag = (event.x, event.y)

    def pan(self, event):
        if self.drag is None:
            return
        x, y = self.drag
        self.view.cx -= (event.x - x) / self.view.scale
        self.view.cy += (event.y - y) / self.view.scale
        self.drag = (event.x, event.y)
        self.queue_redraw()

    def zoom(self, event, factor):
        self.view.zoom(event.x, event.y, *self.size(), factor)
        self.motion(event)
        self.queue_redraw()

    def motion(self, event):
        x, y = self.view.world(event.x, event.y, *self.size())
        self.coordinates.set(f'X {x:.2f} m   Y {y:.2f} m')

    def selected(self):
        selection = self.table.selection()
        if selection:
            return selection[0]
        self.status.set('표에서 경유점을 선택하세요.')
        return None

    def refresh(self, selection=None):
        self.table.delete(*self.table.get_children())
        for name, (x, y, _) in self.points.items():
            label = f'{name} (시작)' if name == self.start else name
            self.table.insert('', 'end', iid=name, values=(label, f'{x:.2f}, {y:.2f}', self.links.get(name, '')))
        if selection in self.points:
            self.table.selection_set(selection)
            self.table.see(selection)
        self.queue_redraw()

    def clicked(self, event):
        xy = self.view.world(event.x, event.y, *self.size())
        mode = self.mode.get()
        source = None if mode == 'add' else self.selected()
        if mode != 'add' and source is None:
            return
        if mode == 'link':
            target = min(self.points, key=lambda name: math.dist(xy, self.points[name][:2]))
            if target == source or math.dist(xy, self.points[target][:2]) * self.view.scale > 14:
                self.status.set('다음 경유점의 원을 클릭하세요.')
                return
            self.links[source] = target
            self.status.set(f'{source} → {target} 연결')
            self.refresh(source)
            return
        if any(name != source and math.dist(xy, p[:2]) < 0.30 for name, p in self.points.items()):
            self.status.set('기존 경유점에서 0.30 m 이상 떨어진 곳을 찍으세요.')
            return
        if mode == 'move':
            self.points[source] = (*xy, self.points[source][2])
            self.status.set(f'{source} 이동')
            self.refresh(source)
            return
        index = 0
        while True:
            name = chr(ord('A') + index % 26)
            if index >= 26:
                name += str(index // 26)
            if name not in self.points:
                break
            index += 1
        self.points[name] = (*xy, 0.0)
        if self.start is None:
            self.start = name
        self.status.set(f'{name} 추가')
        self.refresh(name)

    def set_start(self):
        name = self.selected()
        if name is not None:
            self.start = name
            self.refresh(name)

    def delete(self):
        name = self.selected()
        if name is None:
            return
        del self.points[name]
        self.links = {a: b for a, b in self.links.items() if name not in (a, b)}
        if self.start == name:
            self.start = next(iter(self.points), None)
        self.refresh()

    def save(self):
        try:
            route.validate(self.points, self.links, self.start)
            route.save(self.route_path, {'version': 1, 'frame': 'map', 'map_sha256': self.digest, 'points': self.points, 'next': self.links, 'start': self.start})
        except (OSError, ValueError) as error:
            messagebox.showerror('경로 저장', str(error), parent=self.window)
            return
        self.status.set('경로를 저장했습니다.')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--map', type=Path, default=DEFAULT_MAP)
    parser.add_argument('--route', type=Path)
    args = parser.parse_args()
    map_path = args.map.expanduser()
    route_path = args.route.expanduser() if args.route else map_path.with_name('patrol.json')
    try:
        window = tk.Tk()
        Editor(window, map_path, route_path)
    except (OSError, ValueError, KeyError, TypeError, IndexError, tk.TclError) as error:
        parser.exit(1, f'경로 편집기를 열 수 없습니다. {error}\n')
    window.mainloop()
