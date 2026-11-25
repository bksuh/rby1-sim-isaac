"""RT758 mission control: status bar (attempt clock against the 120 s budget, plan step, sets done), the three cameras (left wrist | head | right wrist) with every part's 6D
pose drawn in (CAD wireframe + xyz axes) and the calibration markers while calibrating, the vision step running now, a top view of the bench, the part table and the events.
It only reads the folder the policy writes (final/viz.py); dev_run.py starts it with --gui.
  DISPLAY=:1 /usr/bin/python3 final/dashboard.py /tmp/rt758_dev/live          (--shot out.png: render once off screen and exit)
"""
import json
import os
import sys

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parts_model as PM  # noqa: E402

BUDGET = 120.0
ZONES = {"PEG ZONE": ((0.28, 0.58, -0.37, -0.04), (255, 160, 70)), "SOCKET ZONE": ((0.28, 0.58, 0.04, 0.37), (60, 200, 255)), "BIN": ((0.595, 0.815, -0.18, 0.18), (110, 220, 120))}   # BGR
KIND = {"peg": (255, 150, 60), "socket": (40, 195, 255)}                       # BGR
AXES = ((70, 70, 255), (90, 230, 70), (255, 150, 80))                         # x, y, z: BGR (red, green, blue)
X0, X1, Y0, Y1, PX = 0.20, 0.86, -0.42, 0.42, 520                             # map extent [m] and pixels per metre
STYLE = """
QWidget { background: #0b0f14; color: #c9d4df; font-family: 'DejaVu Sans Mono', monospace; font-size: 12px; }
QLabel { background: transparent; }
QFrame#panel { background: #111821; border: 1px solid #1f2c3a; border-radius: 6px; }
QLabel#title { color: #5fd3ff; font-weight: bold; letter-spacing: 2px; font-size: 11px; padding: 2px 4px; }
QLabel#brand { color: #e8f4ff; font-size: 18px; font-weight: bold; letter-spacing: 3px; }
QLabel#sub { color: #5f7487; font-size: 11px; }
QLabel#value { color: #e8f4ff; font-size: 20px; font-weight: bold; }
QLabel#key { color: #5f7487; font-size: 10px; letter-spacing: 2px; }
QProgressBar { background: #16202b; border: 1px solid #23344a; border-radius: 4px; height: 10px; text-align: center; color: transparent; }
QProgressBar::chunk { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #1fa2ff, stop:1 #12d8a5); border-radius: 3px; }
QPlainTextEdit, QTableWidget { background: #0d131a; border: none; color: #b8c7d6; selection-background-color: #1f3a52; }
QHeaderView::section { background: #16202b; color: #5fd3ff; border: none; padding: 4px; font-weight: bold; }
QTableWidget { gridline-color: #1a2531; }
"""


def to_px(x, y):
    """Top view as the robot sees it: +x (away from the robot) up, +y (robot's left) to the left."""
    return int((Y1 - y) * PX), int((X1 - x) * PX)


def top_view(parts):
    img = np.full((int((X1 - X0) * PX), int((Y1 - Y0) * PX), 3), (26, 19, 13), np.uint8)
    for g in np.arange(0.2, 0.9, 0.05):                                     # 5 cm grid
        cv2.line(img, to_px(g, Y0), to_px(g, Y1), (40, 32, 24), 1)
    for g in np.arange(-0.4, 0.45, 0.05):
        cv2.line(img, to_px(X0, g), to_px(X1, g), (40, 32, 24), 1)
    for name, ((xa, xb, ya, yb), c) in ZONES.items():
        cv2.rectangle(img, to_px(xb, yb), to_px(xa, ya), c, 1, cv2.LINE_AA)
        cv2.putText(img, name, (to_px(xb, yb)[0] + 4, to_px(xb, yb)[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, 1, cv2.LINE_AA)
    r = to_px(0.20, 0.0)
    cv2.ellipse(img, (r[0], r[1]), (60, 30), 0, 180, 360, (120, 110, 100), 1, cv2.LINE_AA)
    cv2.putText(img, "RB-Y1", (r[0] - 22, r[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 140, 130), 1, cv2.LINE_AA)
    for p in parts:
        T = np.array(p["T"])
        pts = np.vstack([c @ T[:3, :3].T + T[:3, 3] for c in PM.corners(p["kind"])])
        hull = cv2.convexHull(np.array([to_px(x, y) for x, y, _ in pts], np.int32))
        held = p.get("where", "table") != "table"
        col = KIND[p["kind"]]
        if not held:
            over = img.copy()
            cv2.fillConvexPoly(over, hull, col, cv2.LINE_AA)
            img = cv2.addWeighted(over, 0.35, img, 0.65, 0)
        cv2.polylines(img, [hull], True, col, 2 if held else 1, cv2.LINE_AA)
        o = T[:3, 3]
        for i in range(3):                                                  # the frame's axes seen from above
            a = o + T[:3, i] * 0.04
            cv2.line(img, to_px(o[0], o[1]), to_px(a[0], a[1]), AXES[i], 2, cv2.LINE_AA)
        label = " ".join(s for s in (p.get("shape"), p.get("face"), p.get("where") if held else "") if s)
        u, v = to_px(o[0], o[1])
        cv2.putText(img, label, (u + 8, v + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 235, 240), 1, cv2.LINE_AA)
    return img


class View(QtWidgets.QLabel):
    def __init__(self, caption):
        super().__init__(caption)
        self.setMinimumSize(320, 200)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setStyleSheet("background: #070a0e; color: #3d5266; border: none;")
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.img = None

    def set_bgr(self, img):
        self.img = np.ascontiguousarray(img[:, :, ::-1])
        self._paint()

    def resizeEvent(self, e):
        self._paint()
        super().resizeEvent(e)

    def _paint(self):
        if self.img is None:
            return
        h, w = self.img.shape[:2]
        q = QtGui.QImage(self.img.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
        self.setPixmap(QtGui.QPixmap.fromImage(q).scaled(self.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))


def panel(title, widget, dot="#12d8a5"):
    """A dark card with a small status dot and an upper-case title."""
    f = QtWidgets.QFrame(objectName="panel")
    lay = QtWidgets.QVBoxLayout(f)
    lay.setContentsMargins(6, 4, 6, 6)
    lay.setSpacing(4)
    head = QtWidgets.QLabel(f"<span style='color:{dot}'>●</span>&nbsp; {title.upper()}", objectName="title")
    lay.addWidget(head)
    lay.addWidget(widget, 1)
    f.head = head
    return f


def stat(key):
    w = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(w)
    lay.setContentsMargins(14, 0, 14, 0)
    lay.setSpacing(0)
    k, v = QtWidgets.QLabel(key, objectName="key"), QtWidgets.QLabel("—", objectName="value")
    lay.addWidget(k)
    lay.addWidget(v)
    return w, v


class Dashboard(QtWidgets.QWidget):
    def __init__(self, folder):
        super().__init__()
        self.folder, self.seen, self.state = folder, {}, {}
        self.setWindowTitle("RT758 mission control")
        self.setStyleSheet(STYLE)
        self.resize(1680, 980)
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 10)
        root.setSpacing(8)
        # status bar
        bar = QtWidgets.QFrame(objectName="panel")
        hb = QtWidgets.QHBoxLayout(bar)
        hb.setContentsMargins(12, 6, 12, 6)
        brand = QtWidgets.QVBoxLayout()
        brand.addWidget(QtWidgets.QLabel("RB-Y1  //  MISSION CONTROL", objectName="brand"))
        brand.addWidget(QtWidgets.QLabel("RT758 in-air bimanual peg-socket assembly", objectName="sub"))
        hb.addLayout(brand)
        hb.addStretch(1)
        w, self.v_phase = stat("PHASE")
        hb.addWidget(w)
        w, self.v_plan = stat("PLAN STEP")
        hb.addWidget(w)
        w, self.v_sets = stat("SETS IN BIN")
        hb.addWidget(w)
        clock = QtWidgets.QVBoxLayout()
        self.v_clock = QtWidgets.QLabel("0.0 / 120 s", objectName="value")
        self.budget = QtWidgets.QProgressBar(maximum=1000)
        self.budget.setFixedWidth(260)
        clock.addWidget(QtWidgets.QLabel("ATTEMPT CLOCK (calibration excluded)", objectName="key"))
        clock.addWidget(self.v_clock)
        clock.addWidget(self.budget)
        hb.addLayout(clock)
        root.addWidget(bar)
        # cameras: left wrist | head | right wrist
        cams = QtWidgets.QHBoxLayout()
        cams.setSpacing(8)
        self.cams = {k: View(f"{k}: no signal") for k in ("left", "head", "right")}
        for k, title in (("left", "left wrist camera"), ("head", "head camera"), ("right", "right wrist camera")):
            cams.addWidget(panel(title, self.cams[k]), 1)
        root.addLayout(cams, 5)
        # lower row: vision step | bench map | parts + events
        low = QtWidgets.QHBoxLayout()
        low.setSpacing(8)
        self.proc, self.map = View("no vision step yet"), View("")
        self.proc_panel = panel("vision step", self.proc, "#ffb347")
        low.addWidget(self.proc_panel, 4)
        low.addWidget(panel("bench map (robot at the bottom)", self.map, "#5fd3ff"), 3)
        side = QtWidgets.QVBoxLayout()
        side.setSpacing(8)
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["PART", "SHAPE", "WHERE", "X mm", "Y mm", "Z mm"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        side.addWidget(panel("part poses (6D estimates)", self.table, "#5fd3ff"), 2)
        self.log = QtWidgets.QPlainTextEdit(readOnly=True)
        side.addWidget(panel("event log", self.log, "#9aa7ff"), 3)
        low.addLayout(side, 3)
        root.addLayout(low, 4)
        self.timer = QtCore.QTimer(self, timeout=self.poll)
        self.timer.start(100)

    def changed(self, name):
        path = os.path.join(self.folder, name)
        try:
            t = os.stat(path).st_mtime_ns
        except FileNotFoundError:
            return None
        if self.seen.get(name) == t:
            return None
        self.seen[name] = t
        return path

    def poll(self):
        try:
            self._poll()
        except OSError:              # a new run empties the folder under our feet: try again next tick (an exception escaping a Qt slot would close the window)
            pass

    def _poll(self):
        for k, view in self.cams.items():
            path = self.changed(f"cam_{k}.jpg")
            if path:
                img = cv2.imread(path)
                if img is not None:
                    view.set_bgr(img)
        procs = [f for f in os.listdir(self.folder) if f.startswith("proc_") and f.endswith(".jpg")] if os.path.isdir(self.folder) else []
        newest = max(procs, key=lambda f: os.stat(os.path.join(self.folder, f)).st_mtime_ns, default=None)
        path = self.changed("state.json")
        if path:
            try:
                with open(path) as f:
                    self.show_state(json.load(f))
            except (OSError, ValueError):
                pass
        if newest and self.changed(newest):
            img = cv2.imread(os.path.join(self.folder, newest))
            if img is not None:
                self.proc.set_bgr(img)
                name = newest[5:-4]
                caption = self.state.get("captions", {}).get(name, "")
                self.proc_panel.head.setText(f"<span style='color:#ffb347'>●</span>&nbsp; VISION STEP: {name.upper()} <span style='color:#5f7487'>{caption}</span>")

    def show_state(self, state):
        self.state = state
        events = state.get("events", [])
        t, t0 = state.get("time", 0.0), state.get("t0")
        if t0 is None:
            self.v_phase.setText("CALIBRATING" if events or t else "IDLE")
            self.v_clock.setText(f"— / {BUDGET:.0f} s")
            self.budget.setValue(0)
        else:
            run = t - t0
            self.v_phase.setText("RUNNING" if not any("finished" in e for e in events) else "FINISHED")
            self.v_clock.setText(f"{run:5.1f} / {BUDGET:.0f} s")
            self.budget.setValue(int(min(1.0, run / BUDGET) * 1000))
        plans = [e.split("plan:", 1)[1].strip() for e in events if "plan:" in e]
        self.v_plan.setText((plans[-1].split()[0] if plans and plans[-1] else "—").upper())
        self.v_plan.setToolTip(plans[-1] if plans else "")
        self.v_sets.setText(str(sum("set released" in e for e in events)))
        parts = state.get("parts", [])
        self.map.set_bgr(top_view(parts))
        self.table.setRowCount(len(parts))
        for r, p in enumerate(parts):
            xyz = np.array(p["T"])[:3, 3] * 1000
            for c, txt in enumerate((p["kind"], p.get("shape") or "?", p.get("where", ""), *(f"{v:.0f}" for v in xyz))):
                item = QtWidgets.QTableWidgetItem(txt)
                if c == 0:
                    b, g, rr = KIND[p["kind"]]
                    item.setForeground(QtGui.QColor(rr, g, b))
                self.table.setItem(r, c, item)
        self.log.setPlainText("\n".join(events))
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--shot")]
    shot = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--shot"), None)
    if shot:
        args = [a for a in args if a != shot]
    app = QtWidgets.QApplication(sys.argv[:1])
    d = Dashboard(args[0] if args else "/tmp/rt758_dev/live")
    d.show()
    if shot:                                           # render once (all files read) and save the window
        d._poll()
        app.processEvents()
        QtCore.QTimer.singleShot(400, lambda: (d._poll(), d.grab().save(shot), app.quit()))
    sys.exit(app.exec_())
