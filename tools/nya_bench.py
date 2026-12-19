#!/usr/bin/env python3
"""NyaAILib test bench (PyQt6): image / video / USB camera / stream / ESP32 Wi-Fi.

Shows the source frame, the 36x24 YUV model input with zone/line overlays,
affect bars and a live history plot, and lets you switch the character preset
or drag trait sliders live.

Examples:
  python tools/nya_bench.py --image scene.jpg
  python tools/nya_bench.py --video test.avi
  python tools/nya_bench.py --camera 0
  python tools/nya_bench.py --url http://192.168.1.50:81/stream
  python tools/nya_bench.py --esp32 192.168.1.197:3333
  python tools/nya_bench.py --pool --auto-line --no-markers
  python tools/nya_bench.py --pool --auto-marker --preset coward
  python tools/nya_bench.py --pool --auto-ring
  python tools/nya_bench.py --image scene.jpg --preset brave --smoke-test 1
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from PyQt6.QtCore import QSize, Qt, QTimer, pyqtSignal  # noqa: E402
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap  # noqa: E402
from PyQt6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from nya.bench import (  # noqa: E402
    AFFECT_NAMES,
    CameraSource,
    FrameSource,
    ImageSource,
    ModelSession,
    SourceFrame,
    UrlStreamSource,
    VideoFileSource,
    WiFiStreamSource,
    render_model_view,
    render_source_view,
    yuv36x24_to_rgb,
)
from nya.pool_sim import (  # noqa: E402
    BACKGROUND_STYLES,
    PoolConfig,
    PoolSimSource,
    s_curve_path,
)
from nya.line_follow import LineFollower  # noqa: E402
from nya.marker_approach import (  # noqa: E402
    MarkerApproacher,
    default_start_pose,
    default_target_marker,
)
from nya.ring_pass import RingPasser, default_ring  # noqa: E402

AFFECT_LABELS = {
    "fear": "страх · fear",
    "pain": "боль · pain",
    "comfort": "комфорт · comfort",
    "energy": "бодрость · energy",
    "boredom": "скука · boredom",
    "interest": "интерес · interest",
}
AFFECT_COLORS = {
    "fear": (235, 80, 80),
    "pain": (245, 145, 55),
    "comfort": (80, 205, 125),
    "energy": (90, 165, 245),
    "interest": (235, 210, 70),
    "boredom": (175, 140, 225),
}
TRAIT_LABELS = {
    "bravery": "храбрость · bravery",
    "curiosity": "любопытство · curiosity",
    "pain_tolerance": "терпимость к боли · pain_tolerance",
    "sensitivity": "чувствительность · sensitivity",
}
SRC_KEYS = ("img", "video", "cam", "url", "esp32", "pool")


def _to_qimage(rgb: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape
    return QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class ImageView(QLabel):
    def __init__(self, placeholder: str) -> None:
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 200)
        self.setStyleSheet(
            "background:#181818; color:#999; border:1px solid #404040;"
        )
        self._image: QImage | None = None
        self._placeholder = placeholder

    def set_rgb(self, rgb: np.ndarray) -> None:
        self._image = _to_qimage(rgb)
        self._refresh()

    def clear_image(self) -> None:
        self._image = None
        self.setPixmap(QPixmap())
        self.setText(self._placeholder)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        if self._image is None:
            return
        size = self.contentsRect().size()
        if size.width() < 2 or size.height() < 2:
            return
        pix = QPixmap.fromImage(self._image).scaled(
            QSize(size.width() - 2, size.height() - 2),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(pix)


class AffectPanel(QWidget):
    def __init__(self) -> None:
        super().__init__()
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(3)
        self.bars: dict[str, QProgressBar] = {}
        self.values: dict[str, QLabel] = {}
        for row, name in enumerate(AFFECT_NAMES):
            lbl = QLabel(AFFECT_LABELS[name])
            lbl.setMinimumWidth(150)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setTextVisible(False)
            bar.setFixedHeight(14)
            val = QLabel("0.000")
            val.setFont(QFont("Consolas", 9))
            val.setMinimumWidth(42)
            grid.addWidget(lbl, row, 0)
            grid.addWidget(bar, row, 1)
            grid.addWidget(val, row, 2)
            self.bars[name] = bar
            self.values[name] = val
        grid.setColumnStretch(1, 1)

    def update_affects(self, affects: dict[str, float]) -> None:
        for name in AFFECT_NAMES:
            v = float(affects.get(name, 0.0))
            self.bars[name].setValue(int(round(v * 1000)))
            self.values[name].setText(f"{v:.3f}")


class AffectPlot(QWidget):
    def __init__(self, maxlen: int = 400) -> None:
        super().__init__()
        self.setMinimumHeight(170)
        self._data: dict[str, deque] = {n: deque(maxlen=maxlen) for n in AFFECT_NAMES}

    def clear(self) -> None:
        for d in self._data.values():
            d.clear()
        self.update()

    def set_single(self, affects: dict[str, float]) -> None:
        self.clear()
        self.push(affects)

    def push(self, affects: dict[str, float]) -> None:
        for name in AFFECT_NAMES:
            self._data[name].append(float(affects.get(name, 0.0)))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(24, 24, 24))
        left, top, right, bottom = 34, 10, 128, 20
        pw = max(10, w - left - right)
        ph = max(10, h - top - bottom)
        grid_pen = QPen(QColor(70, 70, 70))
        grid_pen.setWidth(1)
        p.setPen(grid_pen)
        font = QFont("Consolas", 7)
        p.setFont(font)
        for k in range(5):
            y = top + int(ph * k / 4)
            p.drawLine(left, y, left + pw, y)
            p.setPen(QPen(QColor(190, 190, 190)))
            p.drawText(2, y + 4, f"{1.0 - k * 0.25:.2f}")
            p.setPen(grid_pen)
        p.drawRect(left, top, pw, ph)
        n = max((len(self._data[k]) for k in AFFECT_NAMES), default=0)
        if n == 0:
            p.setPen(QPen(QColor(150, 150, 150)))
            p.drawText(left + 12, top + ph // 2, "нет данных")
            return
        for idx, name in enumerate(AFFECT_NAMES):
            d = self._data[name]
            if not d:
                continue
            color = QColor(*AFFECT_COLORS[name])
            p.setPen(QPen(color, 2))
            pts = []
            for i, v in enumerate(d):
                x = left + (pw - 1) * (i / max(1, d.maxlen - 1)) if len(d) == d.maxlen else left + (pw - 1) * (i / max(1, n - 1))
                y = top + ph - 1 - int(max(0.0, min(1.0, v)) * (ph - 1))
                pts.append((int(x), int(y)))
            for i in range(1, len(pts)):
                p.drawLine(pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1])
            if len(pts) == 1:
                p.drawEllipse(pts[0][0] - 2, pts[0][1] - 2, 4, 4)
            # legend
            ly = top + 6 + idx * 18
            p.fillRect(left + pw + 8, ly, 10, 3, color)
            p.setPen(QPen(QColor(210, 210, 210)))
            p.drawText(left + pw + 22, ly + 5, name)


class Joystick(QWidget):
    """Self-centering 2D joystick: x = turn (-1..1), y = forward (-1..1)."""

    moved = pyqtSignal(float, float)

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(150, 150)
        self._vx = 0.0
        self._vy = 0.0
        self._active = False

    def _radius(self) -> float:
        return self.width() * 0.34

    def _update_from_pos(self, pos) -> None:
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        r = self._radius()
        dx = (pos.x() - cx) / r
        dy = (cy - pos.y()) / r
        mag = math.hypot(dx, dy)
        if mag > 1.0:
            dx /= mag
            dy /= mag
        self._vx, self._vy = float(dx), float(dy)
        self.update()
        self.moved.emit(self._vx, self._vy)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._active = True
            self._update_from_pos(event.position())

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._active:
            self._update_from_pos(event.position())

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._active and event.button() == Qt.MouseButton.LeftButton:
            self._active = False
            self._vx = 0.0
            self._vy = 0.0
            self.update()
            self.moved.emit(0.0, 0.0)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        cx, cy = w / 2.0, h / 2.0
        r = self._radius()
        p.setPen(QPen(QColor(120, 120, 120), 1))
        p.setBrush(QColor(34, 34, 38))
        p.drawRoundedRect(2, 2, w - 4, h - 4, 12, 12)
        p.setPen(QPen(QColor(80, 80, 84), 1))
        p.drawLine(int(cx), int(cy - r), int(cx), int(cy + r))
        p.drawLine(int(cx - r), int(cy), int(cx + r), int(cy))
        p.drawEllipse(int(cx - r), int(cy - r), int(2 * r), int(2 * r))
        kx = cx + self._vx * r
        ky = cy - self._vy * r
        p.setPen(QPen(QColor(230, 230, 230), 1))
        p.setBrush(QColor(90, 160, 240) if self._active else QColor(70, 120, 190))
        p.drawEllipse(int(kx - 12), int(ky - 12), 24, 24)


class BenchWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("NyaAILib — тестовый стенд")
        self.resize(1320, 860)
        self.session = ModelSession()
        self.source: FrameSource | None = None
        self.playing = False
        self.last_source_frame: SourceFrame | None = None
        self.last_result = None
        self.last_processed_ts: float | None = None
        self.last_loop_ms: float = 0.0
        self.processed_count = 0
        self.smoke_target: int | None = None
        self._joy_x = 0.0
        self._joy_y = 0.0
        self._pool_vertical = 0.0
        self.follower = LineFollower()
        self.approacher = MarkerApproacher()
        self.ring_passer = RingPasser()
        self._ring_done = False
        self.preset_names = list(self.session.psyche.presets.keys())
        self.trait_names = list(self.session.psyche.trait_names)

        self.timer = QTimer(self)
        self.timer.setInterval(15)
        self.timer.timeout.connect(self._on_tick)

        self._build_ui()
        self._sync_trait_widgets()
        self._sync_preset_combo()
        self.btn_pause.setEnabled(False)
        self.btn_step.setEnabled(False)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main = QHBoxLayout(root)

        left = QVBoxLayout()
        images = QHBoxLayout()
        self.source_view = ImageView("Источник (кадр камеры / файла)")
        self.model_view = ImageView("Взгляд модели: 36×24 YUV + зоны и линия")
        images.addWidget(self.source_view, 1)
        images.addWidget(self.model_view, 1)
        left.addLayout(images, 1)

        bottom = QHBoxLayout()
        affect_box = QGroupBox("Аффекты (текущий характер)")
        affect_lay = QVBoxLayout(affect_box)
        self.affect_panel = AffectPanel()
        affect_lay.addWidget(self.affect_panel)
        affect_lay.addStretch(1)
        bottom.addWidget(affect_box, 0)
        plot_box = QGroupBox("История реакций (последние кадры)")
        plot_lay = QVBoxLayout(plot_box)
        self.affect_plot = AffectPlot()
        plot_lay.addWidget(self.affect_plot)
        bottom.addWidget(plot_box, 1)
        left.addLayout(bottom, 0)
        main.addLayout(left, 1)

        right_wrap = QScrollArea()
        right_wrap.setWidgetResizable(True)
        right_wrap.setFixedWidth(390)
        right = QWidget()
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(6, 6, 6, 6)

        # --- source group ---
        src_box = QGroupBox("Источник")
        src_lay = QVBoxLayout(src_box)
        self.src_combo = QComboBox()
        for key, title in (
            ("img", "Изображение (файл)"),
            ("video", "Видео (файл)"),
            ("cam", "USB-камера"),
            ("url", "URL-поток (MJPEG/RTSP)"),
            ("esp32", "ESP32 Wi-Fi (UDP-поток)"),
            ("pool", "3D-бассейн (симулятор)"),
        ):
            self.src_combo.addItem(title, key)
        self.src_combo.currentIndexChanged.connect(self._on_src_kind_changed)
        src_lay.addWidget(self.src_combo)

        self.src_stack = QStackedWidget()
        # 0 image
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        self.ed_path = QLineEdit()
        self.ed_path.setPlaceholderText("путь к изображению")
        btn = QPushButton("…")
        btn.setFixedWidth(30)
        btn.clicked.connect(lambda: self._browse(self.ed_path, True))
        lay.addWidget(self.ed_path, 1)
        lay.addWidget(btn)
        self.src_stack.addWidget(w)
        # 1 video
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        self.ed_video = QLineEdit()
        self.ed_video.setPlaceholderText("путь к видеофайлу")
        btn = QPushButton("…")
        btn.setFixedWidth(30)
        btn.clicked.connect(lambda: self._browse(self.ed_video, False))
        lay.addWidget(self.ed_video, 1)
        lay.addWidget(btn)
        self.src_stack.addWidget(w)
        # 2 camera
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QLabel("Индекс камеры:"))
        self.spin_cam = QSpinBox()
        self.spin_cam.setRange(0, 16)
        lay.addWidget(self.spin_cam)
        lay.addStretch(1)
        self.src_stack.addWidget(w)
        # 3 URL
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        self.ed_url = QLineEdit()
        self.ed_url.setPlaceholderText("http://192.168.1.50:81/stream")
        lay.addWidget(self.ed_url, 1)
        self.src_stack.addWidget(w)
        # 4 ESP32 Wi-Fi
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        self.ed_esp_host = QLineEdit("192.168.4.1")
        self.ed_esp_host.setToolTip("IP платы: 192.168.4.1 (AP NyaCam) или STA-IP в LAN")
        self.spin_esp_port = QSpinBox()
        self.spin_esp_port.setRange(1, 65535)
        self.spin_esp_port.setValue(3333)
        lay.addWidget(QLabel("IP:"))
        lay.addWidget(self.ed_esp_host, 2)
        lay.addWidget(QLabel("порт:"))
        lay.addWidget(self.spin_esp_port, 1)
        self.src_stack.addWidget(w)
        # 5: 3D pool simulator
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        pool_defaults = PoolConfig()
        pool_specs = [
            ("visibility", "Видимость воды, м", 5, 200,
             int(round(pool_defaults.visibility * 10)), lambda v: f"{v / 10:.1f}"),
            ("noise", "Шум камеры", 0, 250,
             int(round(pool_defaults.noise * 10)), lambda v: f"{v / 10:.1f}"),
            ("pitch", "Угол камеры вниз, °", 0, 700,
             int(round(pool_defaults.cam_pitch_deg * 10)), lambda v: f"{v / 10:.0f}"),
            ("width", "Ширина бассейна, м", 20, 120,
             int(round(pool_defaults.width * 10)), lambda v: f"{v / 10:.1f}"),
            ("length", "Длина бассейна, м", 20, 200,
             int(round(pool_defaults.length * 10)), lambda v: f"{v / 10:.1f}"),
            ("depth", "Глубина, м", 5, 60,
             int(round(pool_defaults.depth * 10)), lambda v: f"{v / 10:.1f}"),
            ("sway", "Тряска робота, %", 0, 100,
             int(round(pool_defaults.sway * 100)), lambda v: f"{v}"),
            ("pattern_contrast", "Контраст фона, %", 0, 150,
             int(round(pool_defaults.pattern_contrast * 100)), lambda v: f"{v}"),
        ]
        self.pool_sliders: dict[str, QSlider] = {}
        self._pool_formats: dict[str, tuple[QLabel, object]] = {}
        for key, label, lo, hi, default, fmt in pool_specs:
            row = QHBoxLayout()
            lbl = QLabel(label)
            lbl.setMinimumWidth(145)
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(lo, hi)
            sl.setValue(default)
            val = QLabel(fmt(default))
            val.setFont(QFont("Consolas", 9))
            val.setMinimumWidth(34)
            sl.valueChanged.connect(lambda v, k=key: self._on_pool_slider(k, v))
            row.addWidget(lbl)
            row.addWidget(sl, 1)
            row.addWidget(val)
            lay.addLayout(row)
            self.pool_sliders[key] = sl
            self._pool_formats[key] = (val, fmt)
        lrow = QHBoxLayout()
        lrow.addWidget(QLabel("Цвет линии:"))
        self.pool_line_color = QComboBox()
        for key, title in (
            ("yellow", "жёлтая"),
            ("red", "красная"),
            ("green", "зелёная"),
            ("blue", "синяя"),
            ("white", "белая"),
            ("black", "чёрная"),
        ):
            self.pool_line_color.addItem(title, key)
        self.pool_line_color.currentIndexChanged.connect(
            lambda _i: self._on_pool_setting_changed()
        )
        lrow.addWidget(self.pool_line_color, 1)
        lay.addLayout(lrow)
        rrow = QHBoxLayout()
        rrow.addWidget(QLabel("Форма линии:"))
        self.pool_line_path = QComboBox()
        self.pool_line_path.addItem("прямая", "straight")
        self.pool_line_path.addItem("S-кривая (змейка)", "s")
        self.pool_line_path.currentIndexChanged.connect(
            lambda _i: self._on_pool_setting_changed()
        )
        rrow.addWidget(self.pool_line_path, 1)
        lay.addLayout(rrow)
        brow = QHBoxLayout()
        brow.addWidget(QLabel("Фон:"))
        self.pool_bg_style = QComboBox()
        for key, title in (
            ("tiles", "плитка"),
            ("plain", "гладкий (без плитки)"),
            ("stripes", "полосы"),
            ("bricks", "кирпичная кладка"),
        ):
            self.pool_bg_style.addItem(title, key)
        self.pool_bg_style.currentIndexChanged.connect(
            lambda _i: self._on_pool_setting_changed()
        )
        brow.addWidget(self.pool_bg_style, 1)
        lay.addLayout(brow)
        self.chk_pool_markers = QCheckBox("Метки-отвлечения на полу/стенах")
        self.chk_pool_markers.setChecked(True)
        self.chk_pool_markers.stateChanged.connect(
            lambda _state: self._on_pool_setting_changed()
        )
        lay.addWidget(self.chk_pool_markers)
        self.chk_auto_line = QCheckBox("Авто по линии (модель рулит роботом)")
        self.chk_auto_line.setChecked(False)
        self.chk_auto_line.stateChanged.connect(lambda _state: self._on_auto_line_toggled())
        lay.addWidget(self.chk_auto_line)
        self.chk_auto_marker = QCheckBox("Авто к метке (страшно → стоп)")
        self.chk_auto_marker.setChecked(False)
        self.chk_auto_marker.stateChanged.connect(
            lambda _state: self._on_auto_marker_toggled()
        )
        lay.addWidget(self.chk_auto_marker)
        self.chk_auto_ring = QCheckBox("Авто в кольцо (центр → пройти)")
        self.chk_auto_ring.setChecked(False)
        self.chk_auto_ring.stateChanged.connect(
            lambda _state: self._on_auto_ring_toggled()
        )
        lay.addWidget(self.chk_auto_ring)
        jrow = QHBoxLayout()
        self.joystick = Joystick()
        self.joystick.moved.connect(self._on_joystick)
        jrow.addWidget(self.joystick)
        jcol = QVBoxLayout()
        hint = QLabel("Тяните джойстик:\nвперёд/назад и поворот")
        hint.setStyleSheet("color:#aaa;")
        jcol.addWidget(hint)
        self.btn_up = QPushButton("▲ Вверх")
        self.btn_down = QPushButton("▼ Вниз")
        self.btn_up.pressed.connect(lambda: self._set_pool_vertical(1.0))
        self.btn_up.released.connect(lambda: self._set_pool_vertical(0.0))
        self.btn_down.pressed.connect(lambda: self._set_pool_vertical(-1.0))
        self.btn_down.released.connect(lambda: self._set_pool_vertical(0.0))
        self.btn_reset_robot = QPushButton("Сброс позиции робота")
        self.btn_reset_robot.clicked.connect(self._reset_pool_robot)
        jcol.addWidget(self.btn_up)
        jcol.addWidget(self.btn_down)
        jcol.addWidget(self.btn_reset_robot)
        jcol.addStretch(1)
        jrow.addLayout(jcol, 1)
        lay.addLayout(jrow)
        self.src_stack.addWidget(w)
        src_lay.addWidget(self.src_stack)

        row = QHBoxLayout()
        self.btn_open = QPushButton("Открыть / Старт")
        self.btn_open.clicked.connect(self.open_selected_source)
        self.btn_pause = QPushButton("Пауза")
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_step = QPushButton("Шаг")
        self.btn_step.clicked.connect(self.step_once)
        row.addWidget(self.btn_open)
        row.addWidget(self.btn_pause)
        row.addWidget(self.btn_step)
        src_lay.addLayout(row)
        self.btn_reset = QPushButton("Сброс психики")
        self.btn_reset.clicked.connect(self.reset_psyche)
        src_lay.addWidget(self.btn_reset)
        self.chk_overlay = QCheckBox("Оверлеи на исходном кадре (кроп/зоны/линия)")
        self.chk_overlay.setChecked(False)
        self.chk_overlay.stateChanged.connect(lambda _state: self._refresh_source_view())
        src_lay.addWidget(self.chk_overlay)
        right_lay.addWidget(src_box)

        # --- character ---
        ch_box = QGroupBox("Характер")
        ch_lay = QVBoxLayout(ch_box)
        prow = QHBoxLayout()
        prow.addWidget(QLabel("Пресет:"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(self.preset_names)
        self.preset_combo.addItem("custom (свои черты)")
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        prow.addWidget(self.preset_combo, 1)
        ch_lay.addLayout(prow)
        self.sliders: dict[str, QSlider] = {}
        self.trait_vals: dict[str, QLabel] = {}
        for name in self.trait_names:
            row = QHBoxLayout()
            lbl = QLabel(TRAIT_LABELS.get(name, name))
            lbl.setMinimumWidth(180)
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(0, 100)
            sl.valueChanged.connect(lambda val, n=name: self._on_trait_slider(n, val))
            val_lbl = QLabel("0.50")
            val_lbl.setFont(QFont("Consolas", 9))
            val_lbl.setMinimumWidth(36)
            row.addWidget(lbl)
            row.addWidget(sl, 1)
            row.addWidget(val_lbl)
            ch_lay.addLayout(row)
            self.sliders[name] = sl
            self.trait_vals[name] = val_lbl
        right_lay.addWidget(ch_box)

        # --- status ---
        st_box = QGroupBox("Состояние")
        st_lay = QVBoxLayout(st_box)
        mono = QFont("Consolas", 8)
        self.lbl_source = QLabel("источник не открыт")
        self.lbl_format = QLabel("")
        self.lbl_stats = QLabel("")
        self.lbl_device = QLabel("")
        for lbl in (self.lbl_source, self.lbl_format, self.lbl_stats, self.lbl_device):
            lbl.setFont(mono)
            lbl.setWordWrap(True)
            st_lay.addWidget(lbl)
        self.lbl_device.setStyleSheet("color:#8fd18f;")
        right_lay.addWidget(st_box)
        right_lay.addStretch(1)
        right_wrap.setWidget(right)
        main.addWidget(right_wrap, 0)

    # ------------------------------------------------------------- helpers
    def _browse(self, edit: QLineEdit, image: bool) -> None:
        if image:
            flt = "Изображения (*.png *.jpg *.jpeg *.bmp *.webp);;Все файлы (*.*)"
        else:
            flt = "Видео (*.mp4 *.avi *.mkv *.mov *.mjpeg);;Все файлы (*.*)"
        path, _ = QFileDialog.getOpenFileName(self, "Выбрать файл", "", flt)
        if path:
            edit.setText(path)

    def _on_src_kind_changed(self, idx: int) -> None:
        self.src_stack.setCurrentIndex(idx)

    def _sync_trait_widgets(self) -> None:
        for name in self.trait_names:
            v = float(self.session.traits.get(name, 0.5))
            sl = self.sliders[name]
            sl.blockSignals(True)
            sl.setValue(int(round(v * 100)))
            sl.blockSignals(False)
            self.trait_vals[name].setText(f"{v:.2f}")

    def _sync_preset_combo(self) -> None:
        self.preset_combo.blockSignals(True)
        if self.session.preset in self.preset_names:
            self.preset_combo.setCurrentIndex(self.preset_names.index(self.session.preset))
        else:
            self.preset_combo.setCurrentIndex(len(self.preset_names))
        self.preset_combo.blockSignals(False)

    def _set_error(self, text: str) -> None:
        self.lbl_source.setText(f"ошибка: {text}")
        if not self.smoke_target:
            QMessageBox.warning(self, "Ошибка источника", text)

    def _selected_kind(self) -> str:
        return str(self.src_combo.currentData())

    def _make_source(self) -> FrameSource:
        kind = self._selected_kind()
        if kind == "img":
            path = self.ed_path.text().strip()
            if not path:
                raise ValueError("укажите путь к изображению")
            return ImageSource(path)
        if kind == "video":
            path = self.ed_video.text().strip()
            if not path:
                raise ValueError("укажите путь к видео")
            return VideoFileSource(path)
        if kind == "cam":
            return CameraSource(int(self.spin_cam.value()))
        if kind == "url":
            url = self.ed_url.text().strip()
            if not url:
                raise ValueError("укажите URL потока")
            return UrlStreamSource(url)
        if kind == "esp32":
            host = self.ed_esp_host.text().strip()
            if not host:
                raise ValueError("укажите IP ESP32")
            return WiFiStreamSource(host, int(self.spin_esp_port.value()))
        if kind == "pool":
            return PoolSimSource(self._pool_config_from_ui())
        raise ValueError(f"неизвестный тип источника {kind!r}")

    # -- 3D pool simulator controls -----------------------------------------
    def _pool_config_from_ui(self) -> PoolConfig:
        sv = lambda k: int(self.pool_sliders[k].value())  # noqa: E731
        width = sv("width") / 10.0
        length = sv("length") / 10.0
        depth = sv("depth") / 10.0
        line_path = None
        if str(self.pool_line_path.currentData()) == "s":
            line_path = s_curve_path(width, length)
        markers = None if self.chk_pool_markers.isChecked() else ()
        line_width = 0.12
        rings = ()
        if self.chk_auto_marker.isChecked():
            pool = PoolConfig(width=width, length=length, depth=depth)
            markers = (default_target_marker(pool),)
            line_width = 0.0
        elif self.chk_auto_ring.isChecked():
            pool = PoolConfig(width=width, length=length, depth=depth)
            rings = (default_ring(pool),)
            markers = ()
            line_width = 0.0
        return PoolConfig(
            visibility=sv("visibility") / 10.0,
            noise=sv("noise") / 10.0,
            cam_pitch_deg=sv("pitch") / 10.0,
            width=width,
            length=length,
            depth=depth,
            sway=sv("sway") / 100.0,
            line_color_name=str(self.pool_line_color.currentData()),
            line_width=line_width,
            line_path=line_path,
            background_style=str(self.pool_bg_style.currentData()),
            pattern_contrast=sv("pattern_contrast") / 100.0,
            markers=markers,
            rings=rings,
        )

    def _on_pool_slider(self, key: str, value: int) -> None:
        val_lbl, fmt = self._pool_formats[key]
        val_lbl.setText(fmt(value))
        self._on_pool_setting_changed()

    def _on_pool_setting_changed(self) -> None:
        if not isinstance(self.source, PoolSimSource):
            return
        old = self.source.sim.cfg
        old_key = (old.width, old.length, old.depth, old.line_path is not None,
                   tuple((r.x, r.y, r.z, r.radius) for r in (old.rings or ())))
        cfg = self._pool_config_from_ui()
        try:
            self.source.sim.set_config(
                visibility=cfg.visibility,
                noise=cfg.noise,
                cam_pitch_deg=cfg.cam_pitch_deg,
                width=cfg.width,
                length=cfg.length,
                depth=cfg.depth,
                sway=cfg.sway,
                line_color_name=cfg.line_color_name,
                line_width=cfg.line_width,
                line_path=cfg.line_path,
                background_style=cfg.background_style,
                pattern_contrast=cfg.pattern_contrast,
                markers=cfg.markers,
                rings=cfg.rings,
            )
        except Exception as exc:
            self._set_error(str(exc))
            return
        new_key = (cfg.width, cfg.length, cfg.depth, cfg.line_path is not None,
                   tuple((r.x, r.y, r.z, r.radius) for r in (cfg.rings or ())))
        if new_key != old_key:
            if self.chk_auto_ring.isChecked():
                self._place_robot_for_ring()
            elif self.chk_auto_marker.isChecked():
                self._place_robot_for_marker()
            elif self.chk_auto_line.isChecked() and cfg.line_path is not None:
                self.source.sim.place_on_line(0.15)
                self.follower.reset()
        self.lbl_source.setText(self.source.describe())

    def _on_joystick(self, x: float, y: float) -> None:
        self._joy_x, self._joy_y = x, y
        self._apply_pool_control()

    def _set_pool_vertical(self, value: float) -> None:
        self._pool_vertical = float(value)
        self._apply_pool_control()

    def _apply_pool_control(self) -> None:
        if isinstance(self.source, PoolSimSource):
            self.source.set_control(
                forward=self._joy_y, turn=self._joy_x, vertical=self._pool_vertical
            )

    def _place_robot_for_marker(self) -> None:
        if not isinstance(self.source, PoolSimSource):
            return
        sim = self.source.sim
        sx, sy = default_start_pose(sim.cfg)
        sim.x = float(sx)
        sim.y = float(sy)
        sim.z = 0.58 * sim.cfg.depth
        sim.yaw_deg = 0.0
        sim._clamp_robot()
        self.approacher.reset()

    def _place_robot_for_ring(self) -> None:
        if not isinstance(self.source, PoolSimSource):
            return
        sim = self.source.sim
        sim.x = 0.0
        sim.y = -0.30 * sim.cfg.length
        sim.z = 0.58 * sim.cfg.depth
        sim.yaw_deg = 0.0
        sim._clamp_robot()
        self.ring_passer.reset()
        self._ring_done = False

    def _reset_pool_robot(self) -> None:
        if isinstance(self.source, PoolSimSource):
            self.follower.reset()
            self.approacher.reset()
            self.ring_passer.reset()
            self._ring_done = False
            if self.chk_auto_ring.isChecked():
                self._place_robot_for_ring()
            elif self.chk_auto_marker.isChecked():
                self._place_robot_for_marker()
            elif self.chk_auto_line.isChecked() and self.source.sim.cfg.line_path is not None:
                self.source.sim.place_on_line(0.15)
            else:
                self.source.reset_robot()

    def _sync_auto_mode(self) -> None:
        if not isinstance(self.source, PoolSimSource):
            return
        self._on_pool_setting_changed()
        if self.chk_auto_ring.isChecked():
            self._place_robot_for_ring()
        elif self.chk_auto_marker.isChecked():
            self._place_robot_for_marker()
        elif self.chk_auto_line.isChecked() and self.source.sim.cfg.line_path is not None:
            self.source.sim.place_on_line(0.15)
        else:
            self._apply_pool_control()

    def _on_auto_line_toggled(self) -> None:
        if self.chk_auto_line.isChecked():
            if self.chk_auto_marker.isChecked():
                self.chk_auto_marker.setChecked(False)
            if self.chk_auto_ring.isChecked():
                self.chk_auto_ring.setChecked(False)
        self.follower.reset()
        self.approacher.reset()
        self.ring_passer.reset()
        self._ring_done = False
        self._sync_auto_mode()

    def _on_auto_marker_toggled(self) -> None:
        if self.chk_auto_marker.isChecked():
            if self.chk_auto_line.isChecked():
                self.chk_auto_line.setChecked(False)
            if self.chk_auto_ring.isChecked():
                self.chk_auto_ring.setChecked(False)
        self.follower.reset()
        self.approacher.reset()
        self.ring_passer.reset()
        self._ring_done = False
        self._sync_auto_mode()

    def _on_auto_ring_toggled(self) -> None:
        if self.chk_auto_ring.isChecked():
            if self.chk_auto_line.isChecked():
                self.chk_auto_line.setChecked(False)
            if self.chk_auto_marker.isChecked():
                self.chk_auto_marker.setChecked(False)
            # ring task looks more horizontally: default pitch 12 deg
            self.pool_sliders["pitch"].setValue(120)
        self.follower.reset()
        self.approacher.reset()
        self.ring_passer.reset()
        self._ring_done = False
        self._sync_auto_mode()

    def _close_source(self) -> None:
        self.timer.stop()
        self.playing = False
        if self.source is not None:
            try:
                self.source.close()
            except Exception:
                pass
            self.source = None

    # ------------------------------------------------------------- actions
    def open_selected_source(self) -> None:
        self._close_source()
        try:
            src = self._make_source()
        except Exception as exc:
            self._set_error(str(exc))
            return
        self.source = src
        if isinstance(src, PoolSimSource):
            if self.chk_auto_ring.isChecked():
                self._place_robot_for_ring()
            elif self.chk_auto_marker.isChecked():
                self._place_robot_for_marker()
            elif self.chk_auto_line.isChecked() and src.sim.cfg.line_path is not None:
                src.sim.place_on_line(0.15)
            self._apply_pool_control()
        self.session.reset()
        self.affect_plot.clear()
        self.last_source_frame = None
        self.last_result = None
        self.last_processed_ts = None
        self.processed_count = 0
        self.lbl_source.setText(f"{src.describe()}")
        self.lbl_format.setText("")
        self.lbl_stats.setText("")
        self.lbl_device.setText("")
        self.source_view.clear_image()
        self.model_view.clear_image()
        if src.static:
            self.btn_pause.setEnabled(False)
            self.btn_pause.setText("Пауза")
            self.btn_step.setEnabled(True)
            try:
                frame = src.read()
            except Exception as exc:
                self._set_error(str(exc))
                return
            if frame is not None:
                self.process_frame(frame, reset=True)
        else:
            self.playing = True
            self.btn_pause.setEnabled(True)
            self.btn_pause.setText("Пауза")
            self.btn_step.setEnabled(False)
            self.timer.start()

    def toggle_pause(self) -> None:
        if self.source is None or self.source.static:
            return
        if self.playing:
            self.playing = False
            self.timer.stop()
            self.btn_pause.setText("Продолжить")
            self.btn_step.setEnabled(True)
        else:
            self.playing = True
            self.last_processed_ts = time.perf_counter()
            self.timer.start()
            self.btn_pause.setText("Пауза")
            self.btn_step.setEnabled(False)

    def step_once(self) -> None:
        if self.source is None:
            return
        if self.source.static:
            if self.last_source_frame is not None:
                self.process_frame(self.last_source_frame, reset=True)
            else:
                frame = self.source.read()
                if frame is not None:
                    self.process_frame(frame, reset=True)
            return
        try:
            frame = self.source.read()
        except Exception as exc:
            self._set_error(str(exc))
            return
        if frame is not None:
            self.process_frame(frame, reset=False)

    def reset_psyche(self) -> None:
        self.session.reset()
        self.affect_plot.clear()
        self.last_processed_ts = None
        if self.last_source_frame is not None and (self.source is None or self.source.static or not self.playing):
            self.process_frame(self.last_source_frame, reset=True)

    def _on_preset_changed(self, idx: int) -> None:
        if idx < 0 or idx >= len(self.preset_names):
            return
        self.session.apply_preset(self.preset_names[idx])
        self._sync_trait_widgets()
        self._reprocess_if_paused()

    def _on_trait_slider(self, name: str, value: int) -> None:
        v = value / 100.0
        self.session.set_trait(name, v)
        self.trait_vals[name].setText(f"{v:.2f}")
        self._sync_preset_combo()
        self._reprocess_if_paused()

    def _reprocess_if_paused(self) -> None:
        if self.last_source_frame is None:
            return
        if self.source is None or self.source.static or not self.playing:
            self.process_frame(self.last_source_frame, reset=True)

    def _on_tick(self) -> None:
        if not self.playing or self.source is None:
            return
        try:
            frame = self.source.read()
        except Exception as exc:
            self.timer.stop()
            self.playing = False
            self._set_error(str(exc))
            return
        if frame is None:
            return
        self.process_frame(frame, reset=False)

    # ----------------------------------------------------------- processing
    def process_frame(self, frame: SourceFrame, *, reset: bool) -> None:
        now = time.perf_counter()
        if reset or self.last_processed_ts is None:
            dt = 0.1
        else:
            dt = min(max(now - self.last_processed_ts, 0.01), 0.5)
        loop_ms = 0.0 if self.last_processed_ts is None else (now - self.last_processed_ts) * 1000.0
        result = self.session.process(frame.model_yuv, dt=dt, reset=reset)
        self.last_processed_ts = now
        self.last_source_frame = frame
        self.last_result = result
        self.last_loop_ms = loop_ms
        self.processed_count += 1

        if reset:
            self.follower.reset()
            self.approacher.reset()
            self.ring_passer.reset()
            self._ring_done = False
        if isinstance(self.source, PoolSimSource):
            if self.chk_auto_ring.isChecked():
                if not self._ring_done:
                    fwd, turn, vert = self.ring_passer.update(
                        result.ring_present,
                        result.ring_dx,
                        result.ring_dy,
                        result.ring_radius,
                        result.zone_interest,
                        result.zone_size,
                        dt,
                    )
                    rings = self.source.sim.cfg.rings
                    if (self.ring_passer.passed_count >= len(rings) and rings
                            and self.source.sim.y > rings[-1].y + 0.05):
                        self._ring_done = True
                        fwd = turn = vert = 0.0
                else:
                    fwd = turn = vert = 0.0
                self.source.set_control(forward=fwd, turn=turn, vertical=vert)
            elif self.chk_auto_marker.isChecked():
                fwd, turn = self.approacher.update(
                    result.zone_interest,
                    result.zone_size,
                    result.affects.get("fear", 0.0),
                    dt,
                )
                self.source.set_control(forward=fwd, turn=turn, vertical=0.0)
            elif self.chk_auto_line.isChecked():
                fwd, turn = self.follower.update(result.line_present, result.line_offset, dt)
                self.source.set_control(forward=fwd, turn=turn, vertical=0.0)

        self.model_view.set_rgb(render_model_view(frame.model_yuv, result, scale=10))
        self._refresh_source_view()

        self.affect_panel.update_affects(result.affects)
        if reset:
            self.affect_plot.set_single(result.affects)
        else:
            self.affect_plot.push(result.affects)

        if frame.rgb is not None:
            sh, sw = frame.rgb.shape[:2]
            self.lbl_format.setText(f"кадр {sw}×{sh} RGB → 36×24 YUV (кроп 3:2 + box)")
        else:
            self.lbl_format.setText("кадр 36×24 YUV (с устройства)")

        if reset or self.last_loop_ms <= 0:
            stats = f"модель {result.model_ms:.1f} мс | пресет: {result.preset}"
        else:
            fps = 1000.0 / self.last_loop_ms
            stats = (
                f"модель {result.model_ms:.1f} мс | цикл {self.last_loop_ms:.0f} мс "
                f"({fps:.1f} FPS) | пресет: {result.preset}"
            )
        self.lbl_stats.setText(stats)

        dev = frame.device
        if dev is not None:
            match = np.array_equal(result.vision_q, dev["vision_q"])
            t = dev["timings"]
            self.lbl_device.setText(
                f"ESP32 seq={dev['seq']}  cap={t['cap_ms']:.1f}  vis={t['vis_ms']:.1f}  "
                f"psy={t['psy_ms']:.1f} мс\n"
                f"vision host/device: {'совпадает' if match else 'РАСХОЖДЕНИЕ'}"
            )
        else:
            self.lbl_device.setText("")

        if self.smoke_target is not None and self.processed_count >= self.smoke_target:
            r = result
            extra = ""
            if isinstance(self.source, PoolSimSource):
                extra = f" pool_x={self.source.sim.x:.3f} pool_y={self.source.sim.y:.3f}"
            print(
                f"SMOKE_OK processed={self.processed_count} preset={r.preset} "
                f"fear={r.affects['fear']:.3f} interest={r.affects['interest']:.3f} "
                f"line_present={r.line_present:.2f} line_color={r.line_color} "
                f"model_ms={r.model_ms:.1f}{extra}"
            )
            self.timer.stop()
            app = QApplication.instance()
            if app is not None:
                QTimer.singleShot(0, app.quit)

    def _refresh_source_view(self) -> None:
        fr = self.last_source_frame
        res = self.last_result
        if fr is None or res is None:
            return
        if fr.rgb is not None:
            if self.chk_overlay.isChecked():
                self.source_view.set_rgb(render_source_view(fr.rgb, res))
            else:
                # clean camera/source frame with real colours (no overlays)
                self.source_view.set_rgb(fr.rgb)
        else:
            preview = yuv36x24_to_rgb(fr.model_yuv)
            self.source_view.set_rgb(np.repeat(np.repeat(preview, 10, axis=0), 10, axis=1))

    def closeEvent(self, event) -> None:  # noqa: N802
        self._close_source()
        super().closeEvent(event)


def apply_cli_defaults(win: BenchWindow, args) -> None:
    if args.preset and args.preset in win.preset_names:
        win.session.apply_preset(args.preset)
        win._sync_trait_widgets()
        win._sync_preset_combo()
    if args.image:
        win.src_combo.setCurrentIndex(SRC_KEYS.index("img"))
        win.ed_path.setText(args.image)
    elif args.video:
        win.src_combo.setCurrentIndex(SRC_KEYS.index("video"))
        win.ed_video.setText(args.video)
    elif args.camera is not None:
        win.src_combo.setCurrentIndex(SRC_KEYS.index("cam"))
        win.spin_cam.setValue(int(args.camera))
    elif args.url:
        win.src_combo.setCurrentIndex(SRC_KEYS.index("url"))
        win.ed_url.setText(args.url)
    elif args.esp32:
        win.src_combo.setCurrentIndex(SRC_KEYS.index("esp32"))
        host, port = args.esp32, 3333
        if ":" in args.esp32:
            host, p = args.esp32.rsplit(":", 1)
            port = int(p)
        win.ed_esp_host.setText(host)
        win.spin_esp_port.setValue(port)
    elif args.pool:
        win.src_combo.setCurrentIndex(SRC_KEYS.index("pool"))
    if getattr(args, "curve", False):
        win.pool_line_path.setCurrentIndex(1)
    if getattr(args, "no_markers", False):
        win.chk_pool_markers.setChecked(False)
    if getattr(args, "auto_line", False):
        win.chk_auto_line.setChecked(True)
    if getattr(args, "auto_marker", False):
        win.chk_auto_marker.setChecked(True)
    if getattr(args, "auto_ring", False):
        win.chk_auto_ring.setChecked(True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--image", help="image file")
    g.add_argument("--video", help="video file")
    g.add_argument("--camera", type=int, help="USB camera index")
    g.add_argument("--url", help="MJPEG/RTSP URL")
    g.add_argument("--esp32", help="ESP32 stream HOST[:PORT]")
    g.add_argument("--pool", action="store_true", help="3D underwater pool simulator")
    parser.add_argument("--auto-line", action="store_true",
                        help="pool: let the vision model steer the robot along the line")
    parser.add_argument("--auto-marker", action="store_true",
                        help="pool: approach the target marker and stop when big/scary "
                             "(uses the single red wall marker; overrides auto-line)")
    parser.add_argument("--auto-ring", action="store_true",
                        help="pool: steer through an upright ring (sets pitch 12 deg, "
                             "one orange ring, no line/markers; overrides other auto modes)")
    parser.add_argument("--no-markers", action="store_true",
                        help="pool: hide floor/wall markers (line only)")
    parser.add_argument("--curve", action="store_true",
                        help="pool: S-curved floor line instead of a straight one")
    parser.add_argument("--preset", default="neutral")
    parser.add_argument(
        "--smoke-test",
        type=int,
        default=None,
        metavar="N",
        help="process N frames, print SMOKE_OK and exit (GUI tests)",
    )
    args = parser.parse_args(argv)

    app = QApplication(sys.argv[:1])
    win = BenchWindow()
    apply_cli_defaults(win, args)
    if args.smoke_test is not None:
        win.smoke_target = max(1, int(args.smoke_test))
        # allow a few seconds for network/video sources to deliver frames
        guard = QTimer(win)
        guard.setSingleShot(True)
        guard.timeout.connect(lambda: (print(f"SMOKE_TIMEOUT processed={win.processed_count}"), app.quit()))
        guard.start(15000)
    if any([args.image, args.video, args.camera is not None, args.url, args.esp32, args.pool]):
        win.open_selected_source()
    win.show()
    rc = app.exec()
    if args.smoke_test is not None and win.processed_count < win.smoke_target:
        return 2
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
