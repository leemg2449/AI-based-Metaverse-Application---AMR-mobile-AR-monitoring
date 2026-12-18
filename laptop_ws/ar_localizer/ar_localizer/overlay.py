import math
import time
from collections import deque

import cv2
import numpy as np

from . import se3

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
GREEN, YELLOW, RED = (80, 220, 80), (0, 210, 255), (60, 60, 255)
CYAN, GREY, ORANGE = (230, 210, 0), (150, 150, 150), (0, 150, 255)

def _dashed(img, p0, p1, color, th, dash=10, gap=8):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    L = np.linalg.norm(p1 - p0)
    if L < 1:
        return
    d = (p1 - p0) / L
    s = 0.0
    while s < L:
        e = min(s + dash, L)
        cv2.line(img, tuple(np.round(p0 + d * s).astype(int)), tuple(np.round(p0 + d * e).astype(int)), color, th, cv2.LINE_AA)
        s = e + gap

def _dashed_poly(img, pts, color, th, dash=9, gap=9):
    period, distance = dash + gap, 0.0
    for p0, p1 in zip(pts[:-1], pts[1:]):
        p0, p1 = np.array(p0, float), np.array(p1, float)
        length = np.linalg.norm(p1 - p0)
        if length < 1e-6:
            continue
        direction = (p1 - p0) / length
        end_distance = distance + length
        first_dash = math.floor(distance / period)
        last_dash = math.floor(end_distance / period)
        for index in range(first_dash, last_dash + 1):
            start = max(0.0, index * period - distance)
            end = min(length, index * period + dash - distance)
            if end > start:
                a = tuple(np.round(p0 + direction * start).astype(int))
                b = tuple(np.round(p0 + direction * end).astype(int))
                cv2.line(img, a, b, color, th, cv2.LINE_AA)
        distance = end_distance

def _text(img, s, org, scale=0.55, color=WHITE, th=1, bg=True):
    if bg:
        (w, h), base = cv2.getTextSize(s, FONT, scale, th)
        x, y = int(org[0]), int(org[1])
        cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + base + 1), (25, 25, 25), -1)
    cv2.putText(img, s, (int(org[0]), int(org[1])), FONT, scale, color, th, cv2.LINE_AA)

def _err_color(e, t1, t2):
    a = abs(e)
    return GREEN if a < t1 else (YELLOW if a < t2 else RED)

def _shade(img, left, top, right, bottom):
    region = img[max(0, top):bottom, max(0, left):right]
    cv2.addWeighted(region, 0.5, np.zeros_like(region), 0.5, 0.0, dst=region)

class Overlay:
    def __init__(self, cfg, robot, pixel_scale=1.0):
        self.cfg = cfg
        box = {**robot, **cfg.get('robot_box', {})}
        self.box_size = np.array([box['length'], box['width'], box['height']], dtype=float)
        offset = np.array([box.get('center_x', 0.0), box.get('center_y', 0.0), box.get('bottom_z', 0.0), box.get('yaw_deg', 0.0)], dtype=float)
        if not np.isfinite(self.box_size).all() or (self.box_size <= 0).any() or not np.isfinite(offset).all():
            raise ValueError('overlay.robot_box requires positive dimensions and finite offsets')
        self.T_base_box = se3.planar_T(offset[0], offset[1], math.radians(offset[3]), z=offset[2])
        self.lat_hist = deque(maxlen=600)
        self.last_hist_stamp = None
        self.pixel_scale = pixel_scale

    def _polyline(self, img, ghost, P_map, occ, T_map_color, color, th, outline=True):
        uv, z, front, vis = occ.visible(P_map, T_map_color)
        W, H = occ.W, occ.H
        rect = (0, 0, W, H)
        run = []
        scale = self.pixel_scale

        def flush():
            if len(run) > 1:
                _dashed_poly(ghost, run, color, max(1, round((th - 2) * scale)), dash=9 * scale, gap=9 * scale)
            run.clear()

        for i in range(len(P_map) - 1):
            if not (front[i] and front[i + 1]):
                flush()
                continue
            a = tuple(np.round(uv[i]).astype(int))
            b = tuple(np.round(uv[i + 1]).astype(int))
            ok, a2, b2 = cv2.clipLine(rect, a, b)
            if not ok:
                flush()
                continue
            if vis[i] and vis[i + 1]:
                flush()
                if outline:
                    cv2.line(img, a2, b2, BLACK, round((th + 3) * scale), cv2.LINE_AA)
                cv2.line(img, a2, b2, color, round(th * scale), cv2.LINE_AA)
            else:
                if not run:
                    run.append(a2)
                run.append(b2)
        flush()
        return uv, front, vis

    def _floor_circle(self, c, r, z, n=28):
        a = np.linspace(0, 2 * math.pi, n + 1)
        return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full_like(a, z)], 1)

    def _box_edges(self, T_map_base):
        L, Wd, H = self.box_size
        xs, ys, zs = [-L / 2, L / 2], [-Wd / 2, Wd / 2], [0.0, H]
        C = np.array([[x, y, z] for z in zs for y in ys for x in xs])
        C = se3.transform_points(T_map_base @ self.T_base_box, C)
        idx = [(0, 1), (2, 3), (0, 2), (1, 3), (4, 5), (6, 7), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        return [np.linspace(C[i], C[j], 8) for i, j in idx]

    def _preview_route(self, img, ghost, xy, occ, camera):
        center = np.c_[xy, np.full(len(xy), self.cfg['path_height'])]
        tangent = np.gradient(xy, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        side = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        half_width = np.linspace(0.24, 0.16, len(xy))[:, None]
        left, right = center.copy(), center.copy()
        left[:, :2] += half_width * side
        right[:, :2] -= half_width * side
        _, _, center_front, center_visible = occ.visible(center, camera)
        uv_l, _, left_front, left_visible = occ.visible(left, camera)
        uv_r, _, right_front, right_visible = occ.visible(right, camera)
        lit = center_front & center_visible & left_front & right_front & (left_visible | right_visible)
        shade = img.copy()
        for i in range(len(center) - 1):
            if lit[i] and lit[i + 1]:
                vertices = np.array((uv_l[i], uv_l[i + 1], uv_r[i + 1], uv_r[i]))
                progress = i / max(1, len(center) - 1)
                color = (225, int(167 + 40 * progress), int(12 + 35 * progress))
                cv2.fillConvexPoly(shade, np.clip(vertices, -4096, 4096).astype(np.int32), color, cv2.LINE_AA)
        cv2.addWeighted(shade, 0.53, img, 0.47, 0, dst=img)
        for edge in (left, right):
            self._polyline(img, ghost, edge, occ, camera, (255, 226, 64), 2, outline=False)

        step = max(1, int(self.cfg['chevron_spacing'] / 0.05))
        for i in range(step // 2, len(center) - 1, step):
            offsets = np.array([[-0.09, -0.13], [0.14, 0], [-0.09, 0.13], [-0.03, 0]])
            uv, _, _, shown = occ.visible(center[i] + np.pad(offsets @ np.stack((tangent[i], side[i])), ((0, 0), (0, 1))), camera)
            if shown.all():
                cv2.fillPoly(img, [np.clip(uv, -4096, 4096).astype(np.int32)], (245, 255, 255), cv2.LINE_AA)

    def _preview_status(self, img, T_base, camera, occ, state, color):
        top = se3.transform_points(T_base @ self.T_base_box, np.array([[0., 0., self.box_size[2] + 0.1]]))
        uv, _, front, _ = occ.visible(top, camera)
        H, W = img.shape[:2]
        anchor_x, anchor_y = uv[0]
        if not front[0] or not (0 <= anchor_x < W and 0 <= anchor_y < H):
            return
        width, height = 207, 58
        x = int(np.clip(anchor_x - width / 2, 8, W - width - 8))
        y = int(np.clip(anchor_y - height - 14, 8, H - height - 8))
        pin = tuple(np.round(uv[0]).astype(int))
        cv2.line(img, (int(np.clip(anchor_x, x + 8, x + width - 8)), y + height), pin, color, 2, cv2.LINE_AA)
        cv2.circle(img, pin, 3, color, -1, cv2.LINE_AA)
        card = img.copy()
        radius = 9
        cv2.rectangle(card, (x + radius, y), (x + width - radius, y + height), (26, 27, 26), -1)
        cv2.rectangle(card, (x, y + radius), (x + width, y + height - radius), (26, 27, 26), -1)
        for cx in (x + radius, x + width - radius):
            for cy in (y + radius, y + height - radius):
                cv2.circle(card, (cx, cy), radius, (26, 27, 26), -1, cv2.LINE_AA)
        cv2.addWeighted(card, 0.85, img, 0.15, 0, dst=img)
        cv2.circle(img, (x + 13, y + 18), 4, color, -1, cv2.LINE_AA)
        _text(img, state['state'].upper(), (x + 25, y + 22), 0.55, WHITE, 1, bg=False)
        _text(img, 'SIM', (x + width - 39, y + 22), 0.47, color, 1, bg=False)
        cv2.line(img, (x + 11, y + 30), (x + width - 11, y + 30), (70, 78, 80), 1, cv2.LINE_AA)
        _text(img, '%.2f m/s' % state['vel']['v'], (x + 12, y + 48), 0.51, WHITE, 1, bg=False)
        _text(img, 'BAT %d%%' % state['battery'], (x + width - 82, y + 48), 0.51, WHITE, 1, bg=False)

    def _draw_preview(self, img, camera, occ, state, route, hud):
        ghost = np.zeros_like(img)
        if route is not None and len(route) > 1:
            self._preview_route(img, ghost, route, occ, camera)
        pose = state['pose']
        T_base = se3.planar_T(pose['x'], pose['y'], pose['yaw'])
        color = _err_color(state['track']['lat_err'], self.cfg['err_warn'], self.cfg['err_bad'])
        for edge in self._box_edges(T_base):
            self._polyline(img, ghost, edge, occ, camera, color, 2, outline=False)
        mask = ghost.any(axis=2)
        img[mask] = (0.55 * img[mask] + 0.45 * ghost[mask]).astype(np.uint8)
        self._preview_status(img, T_base, camera, occ, state, color)
        self._hud(img, hud)
        return img

    def draw(self, img, T_map_color, occ, robot_state, path_xy, hud):
        if occ is None:
            self._hud(img, hud)
            return img
        if T_map_color is not None and robot_state and robot_state.get('simulated'):
            return self._draw_preview(img, T_map_color, occ, robot_state, path_xy, hud)
        c = self.cfg
        ghost = np.zeros_like(img)
        t1, t2 = c['err_warn'], c['err_bad']
        scale = self.pixel_scale
        status_color = GREEN
        if T_map_color is not None and path_xy is not None and len(path_xy) > 1:
            zp = c['path_height']
            P = np.c_[path_xy, np.full(len(path_xy), zp)]
            k = robot_state['track']['idx'] if robot_state and robot_state.get('track') else 0
            if k > 0:
                self._polyline(img, ghost, P[:k + 1], occ, T_map_color, GREY, 3)
            uv, front, vis = self._polyline(img, ghost, P[k:], occ, T_map_color, CYAN, 5)
            step = max(1, int(c['chevron_spacing'] / 0.05))
            for i in range(step, len(uv) - 1, step):
                if front[i] and front[i + 1] and vis[i]:
                    p, q = uv[i], uv[min(i + 2, len(uv) - 1)]
                    d = q - p
                    n = np.linalg.norm(d)
                    if n < 3 * scale:
                        continue
                    d /= n
                    nrm = np.array([-d[1], d[0]])
                    tip = p + d * (9 * scale)
                    pts = np.array([tip, p + (-d * 5 + nrm * 7) * scale, p + (-d * 5 - nrm * 7) * scale]).astype(np.int32)
                    cv2.fillConvexPoly(img, pts, WHITE, cv2.LINE_AA)

        has_robot_pose = T_map_color is not None and robot_state and robot_state.get('pose') is not None
        if has_robot_pose:
            pose = robot_state['pose']
            T_mb = se3.planar_T(pose['x'], pose['y'], pose['yaw'])
            tr = robot_state.get('track')
            lat = tr['lat_err'] if tr else 0.0
            status_color = _err_color(lat, t1, t2) if tr else CYAN
            box_edges = self._box_edges(T_mb)
            for E in box_edges:
                self._polyline(img, ghost, E, occ, T_map_color, status_color, 2, outline=False)
            ha = np.array([[pose['x'], pose['y'], 0.02], [pose['x'] + 0.7 * math.cos(pose['yaw']), pose['y'] + 0.7 * math.sin(pose['yaw']), 0.02]])
            uvh, _, frh, vih = occ.visible(ha, T_map_color)
            if frh.all() and vih.all():
                cv2.arrowedLine(img, tuple(uvh[0].astype(int)), tuple(uvh[1].astype(int)), WHITE, round(2 * scale), cv2.LINE_AA, tipLength=0.25)
            if tr:
                self._polyline(img, ghost, np.linspace([pose['x'], pose['y'], 0.03], [*tr['proj'], 0.03], 10), occ, T_map_color, status_color, 3)
                ring = self._floor_circle(tr['target'], 0.15, c['path_height'])
                self._polyline(img, ghost, ring, occ, T_map_color, ORANGE, 2, outline=False)
                uvp, _, frp, vip = occ.visible(np.array([[pose['x'], pose['y'], 0.03], [*tr['proj'], 0.03]]), T_map_color)
                if frp.all():
                    m = ((uvp[0] + uvp[1]) / 2).astype(int)
                    _text(img, '%+.2f m' % lat, (m[0] + 8 * scale, m[1] - 6 * scale), 0.6 * scale, status_color, round(2 * scale))
        mask = ghost.any(axis=2)
        img[mask] = (0.4 * img[mask] + 0.6 * ghost[mask]).astype(np.uint8)
        if has_robot_pose:
            if robot_state.get('patrol'):
                self._draw_platform_status(img, T_map_color, occ, robot_state, T_mb, box_edges, status_color)
            else:
                self._panel(img, T_map_color, occ, robot_state, status_color)
        self._hud(img, hud)
        return img

    def _draw_platform_status(self, img, T_map_color, occ, state, T_base, box_edges, color):
        height = self.box_size[2]
        center = se3.transform_points(T_base @ self.T_base_box, np.array([[0., 0., height / 2], [0., 0., height]]))
        samples = np.concatenate([center, *box_edges])
        uv, _, front, visible = occ.visible(samples, T_map_color)
        on_screen = ((uv[:, 0] >= 0) & (uv[:, 0] < occ.W) & (uv[:, 1] >= 0) & (uv[:, 1] < occ.H))
        if not np.any(on_screen & front & visible):
            self._edge_arrow(img, T_map_color, center[0], color, label='P-01')
            return

        self._draw_platform_card(img, state)

    def _draw_platform_card(self, img, state):
        lines = [('Platform-1', WHITE), (state['state'], GREEN if state['active'] else YELLOW)]
        if state.get('reason'):
            lines.append((f"Stop: {state['reason']}", YELLOW))
        if state.get('leg'):
            origin, goal = state['leg']
            lines.append((f'{origin or "Start"} -> {goal or "Goal"}', WHITE))
        track = state.get('track')
        if track:
            lines.append((f"Lat {track['lat_err']:+.2f} m   Head {math.degrees(track['head_err']):+.1f} deg", WHITE))
            lines.append((f"Remaining {track['remaining']:.1f} m", WHITE))
        speed = state['vel']['v']
        command = state.get('commanded_speed')
        speed_text = '--' if speed is None else f'{speed:.2f}'
        command_text = '--' if command is None else f'{command:.2f}'
        lines.append((f'Speed {speed_text} / Cmd {command_text} m/s', WHITE))
        battery = state.get('battery')
        if battery is not None:
            label = ' (SIM)' if state.get('battery_simulated') else ''
            lines.append((f'Battery {battery:.1f}%{label}', WHITE))
        scale = self.pixel_scale
        margin = padding = round(12 * scale)
        line_height = round(23 * scale)
        title_scale, body_scale = 0.75 * scale, 0.53 * scale
        stroke = round(scale)
        longest = max(cv2.getTextSize(text, FONT, title_scale if i == 0 else body_scale, stroke)[0][0] for i, (text, _) in enumerate(lines))
        width = min(img.shape[1] - 2 * margin, max(round(240 * scale), longest + 2 * padding))
        height = 2 * padding + line_height * len(lines)
        x, y = img.shape[1] - margin - width, margin
        _shade(img, x, y, x + width, y + height)
        for i, (text, color) in enumerate(lines):
            font_scale = title_scale if i == 0 else body_scale
            while len(text) > 4 and cv2.getTextSize(text, FONT, font_scale, stroke)[0][0] > width - 2 * padding:
                text = text[:-4] + '...'
            _text(img, text, (x + padding, y + padding + round(16 * scale) + i * line_height), font_scale, color, stroke, bg=False)

    def _history(self, rs):
        tr = rs.get('track')
        if tr is None or rs.get('stamp') == self.last_hist_stamp:
            return
        self.last_hist_stamp = rs.get('stamp')
        self.lat_hist.append((time.time(), tr['lat_err']))

    def _panel(self, img, T_map_color, occ, rs, color):
        self._history(rs)
        c = self.cfg
        pose, tr, vel = rs['pose'], rs.get('track'), rs.get('vel', {'v': 0.0})
        T_map_box = se3.planar_T(pose['x'], pose['y'], pose['yaw']) @ self.T_base_box
        anchor = se3.transform_points(T_map_box, np.array([[0., 0., self.box_size[2] + 0.25]]))
        uv, z, front, vis = occ.visible(anchor, T_map_color)
        H, W = img.shape[:2]
        speed = vel.get('v')
        speed_label = '--' if speed is None else f'{speed:.2f}'
        command = rs.get('commanded_speed')
        if command is not None:
            speed_label += f' / cmd {command:.2f}'
        lines = [('%s  [%s]' % (rs.get('name', 'ROBOT'), rs.get('state', '?')), WHITE), (f'speed {speed_label} m/s', WHITE)]
        if rs.get('reason'):
            lines.append((f"stop: {rs['reason']}", YELLOW))
        if rs.get('leg'):
            origin, goal = rs['leg']
            lines.append((f'{origin or "start"} -> {goal or "goal"}', WHITE))
        if tr:
            lines += [('lat err %+.3f m' % tr['lat_err'], _err_color(tr['lat_err'], c['err_warn'], c['err_bad'])), ('head err %+.1f deg' % math.degrees(tr['head_err']), WHITE), ('progress %3.0f %%  (%.1f m left)' % (100 * tr['progress'], tr['remaining']), WHITE)]
        elif not rs.get('leg'):
            lines.append(('no path', GREY))
        if rs.get('battery') is not None:
            battery = (f"{rs['battery']:.1f} %  (SIM)" if rs.get('battery_simulated') else f"{rs['battery']:.0f} %")
            lines.append((f'battery {battery}', WHITE))
        loc = rs.get('loc') or {}
        if loc:
            lines.append(('robot loc %s (%.2f)' % ('OK' if loc.get('ok') else 'BAD', loc.get('inlier_ratio', 0)), GREEN if loc.get('ok') else RED))
        if not vis[0] and front[0]:
            lines.append(('(robot occluded)', GREY))
        if rs.get('patrol'):
            pw = min(W - 20, max(270, 20 + max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for s, _ in lines)))
        else:
            pw = 270
        lh = 22
        ph = lh * len(lines) + 70
        on_screen = front[0] and 0 <= uv[0, 0] < W and 0 <= uv[0, 1] < H
        if on_screen:
            x0 = int(min(max(uv[0, 0] + 30, 10), W - pw - 10))
            y0 = int(min(max(uv[0, 1] - ph - 20, 10), H - ph - 10))
            cv2.line(img, tuple(uv[0].astype(int)), (x0, y0 + ph), color, 2, cv2.LINE_AA)
        else:
            x0, y0 = 10, H - ph - 10
            self._edge_arrow(img, T_map_color, anchor[0], color)
        box = img.copy()
        cv2.rectangle(box, (x0, y0), (x0 + pw, y0 + ph), (30, 30, 30), -1)
        img[:] = cv2.addWeighted(box, 0.65, img, 0.35, 0)
        cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), color, 2)
        for i, (s, col) in enumerate(lines):
            while cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] > pw - 20 and len(s) > 4:
                s = s[:-4] + '...'
            _text(img, s, (x0 + 10, y0 + 22 + i * lh), 0.55, col, 1, bg=False)
        self._sparkline(img, (x0 + 10, y0 + ph - 55, pw - 20, 45))

    def _sparkline(self, img, rect):
        x, y, w, h = rect
        c = self.cfg
        cv2.rectangle(img, (x, y), (x + w, y + h), (80, 80, 80), 1)
        now = time.time()
        span = c['history_s']
        pts = [(t, e) for t, e in self.lat_hist if now - t < span]
        rng = c['err_bad'] * 1.5
        ymid = y + h // 2
        for lim in (c['err_warn'], -c['err_warn']):
            yy = int(ymid - lim / rng * h / 2)
            cv2.line(img, (x, yy), (x + w, yy), (0, 120, 160), 1)
        cv2.line(img, (x, ymid), (x + w, ymid), (90, 90, 90), 1)
        if len(pts) > 1:
            P = np.array([[x + w - (now - t) / span * w, ymid - np.clip(e, -rng, rng) / rng * h / 2] for t, e in pts])
            cv2.polylines(img, [P.astype(np.int32)], False, CYAN, 1, cv2.LINE_AA)
        _text(img, 'lat err %ds' % span, (x + 4, y + 12), 0.4, GREY, bg=False)

    def _edge_arrow(self, img, T_map_color, p_map, color, label=None):
        H, W = img.shape[:2]
        scale = self.pixel_scale
        pc = se3.transform_points(se3.inv_T(T_map_color), p_map[None])[0]
        ang = math.atan2(pc[1], pc[0]) if pc[2] > 0 else math.atan2(pc[1], -pc[0] if abs(pc[0]) > 1e-3 else 1e-3)
        d = np.array([math.cos(ang), math.sin(ang)])
        ctr = np.array([W / 2, H / 2])
        s = min((W / 2 - 40 * scale) / max(abs(d[0]), 1e-6), (H / 2 - 40 * scale) / max(abs(d[1]), 1e-6))
        tip = ctr + d * s
        cv2.arrowedLine(img, tuple((tip - d * (50 * scale)).astype(int)), tuple(tip.astype(int)), color, round(4 * scale), cv2.LINE_AA, tipLength=0.4)
        distance = '%.1f m' % float(np.linalg.norm(pc))
        x, y = (tip - d * (80 * scale)).astype(int)
        font_scale, stroke = 0.6 * scale, round(2 * scale)
        if label:
            width = max(cv2.getTextSize(s, FONT, font_scale, stroke)[0][0] for s in (label, distance))
            x = int(np.clip(x, 5 * scale, W - width - 5 * scale))
            y = int(np.clip(y, 42 * scale, H - 10 * scale))
            _shade(img, x - round(4 * scale), y - round(39 * scale), x + width + round(4 * scale), y + round(8 * scale))
            _text(img, label, (x, y - 21 * scale), font_scale, color, stroke, bg=False)
        _text(img, distance, (x, y), font_scale, color, stroke, bg=label is None)

    def _hud(self, img, hud):
        y = 22
        for s, col in hud:
            _text(img, s, (10, y), 0.55, col, 1)
            y += 22
