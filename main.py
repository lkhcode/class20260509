import ast
import sys
from dataclasses import dataclass

import numpy as np
from PyQt5 import QtCore, QtWidgets
from matplotlib import rcParams
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, fontManager


# -----------------------------
# Signal definitions
# -----------------------------

def rect(t, width=1.0):
    half = width / 2.0
    return np.where(np.abs(t) <= half, 1.0, 0.0)


def tri(t, width=1.0):
    half = width / 2.0
    return np.maximum(1.0 - np.abs(t) / half, 0.0)


def exp_decay(t, a=1.0):
    return np.exp(-a * t) * (t >= 0)


def sinusoid(t, f=1.0):
    return np.sin(2.0 * np.pi * f * t)


def impulse(t, dt):
    return np.where(np.abs(t) <= (dt / 2.0), 1.0 / dt, 0.0)


# -----------------------------
# Safe expression evaluation
# -----------------------------

_ALLOWED_FUNCS = {
    "sin": np.sin,
    "cos": np.cos,
    "exp": np.exp,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "heaviside": np.heaviside,
    "rect": rect,
    "tri": tri,
    "exp_decay": exp_decay,
    "sinusoid": sinusoid,
}

_ALLOWED_NAMES = {"t", "pi"}

SIGNAL_KEYS = ["rect", "tri", "exp", "sin", "impulse", "custom"]
TEMPLATE_KEYS = ["manual", "impulse", "unit_step", "rect5", "tri5", "exp08"]

STRINGS = {
    "en": {
        "app_title": "Convolution Visualizer",
        "tab_cont": "Continuous",
        "tab_disc": "Discrete",
        "lang_label": "Language",
        "lang_en": "English",
        "lang_zh": "Simplified Chinese",
        "sig_x": "Signal x(t)",
        "sig_h": "Signal h(t)",
        "p1_label": "p1 (width/decay/freq)",
        "p2_label": "p2 (extra, optional)",
        "expr_x": "Custom x(t) expression",
        "expr_h": "Custom h(t) expression",
        "t_range": "t range",
        "dt": "dt",
        "explanation": "Explanation",
        "cont_slider": "Current t",
        "disc_slider": "Current n",
        "play": "Play",
        "pause": "Pause",
        "step": "Step",
        "reset": "Reset",
        "signal_rect": "Rect",
        "signal_tri": "Tri",
        "signal_exp": "Exp",
        "signal_sin": "Sin",
        "signal_impulse": "Impulse",
        "signal_custom": "Custom",
        "cont_title_1": "Original signals",
        "cont_title_2": "Flip, shift, and multiply",
        "cont_title_3": "Convolution output",
        "cont_info_head": "Continuous convolution",
        "cont_info_eq": "y(t) = integral x(lambda) h(t-lambda) dlambda",
        "cont_info_t": "Current t = {tau:.3f}",
        "cont_info_y": "y(t) = {y:.6f}",
        "cont_info_steps": "Steps: flip h(t) -> shift to h(t-lambda) -> multiply -> integrate",
        "x_template": "x[n] template",
        "x_values": "x[n] values",
        "h_template": "h[n] template",
        "h_values": "h[n] values",
        "tmpl_manual": "Manual",
        "tmpl_impulse": "Impulse",
        "tmpl_unit_step": "UnitStep",
        "tmpl_rect5": "Rect(5)",
        "tmpl_tri5": "Triangle(5)",
        "tmpl_exp08": "Exp(0.8)",
        "disc_title_1": "Flip and shift for discrete convolution",
        "disc_title_2": "Pointwise product",
        "disc_title_3": "Convolution output",
        "disc_info_head": "Discrete convolution",
        "disc_info_eq": "y[n] = sum x[k] h[n-k]",
        "disc_info_n": "Current n = {n}",
        "disc_info_y": "y[n] = {y:.6f}",
        "disc_info_steps": "Steps: flip h[n] -> shift to h[n-k] -> multiply -> sum",
        "signal_error": "Signal error: {err}",
        "sequence_error": "Sequence error: {err}",
    },
    "zh": {
        "app_title": "卷积可视化",
        "tab_cont": "连续卷积",
        "tab_disc": "离散卷积",
        "lang_label": "语言",
        "lang_en": "English",
        "lang_zh": "简体中文",
        "sig_x": "信号 x(t)",
        "sig_h": "信号 h(t)",
        "p1_label": "p1 (宽度/衰减/频率)",
        "p2_label": "p2 (额外参数，可选)",
        "expr_x": "自定义 x(t) 表达式",
        "expr_h": "自定义 h(t) 表达式",
        "t_range": "t 范围",
        "dt": "dt",
        "explanation": "说明",
        "cont_slider": "当前 t",
        "disc_slider": "当前 n",
        "play": "播放",
        "pause": "暂停",
        "step": "步进",
        "reset": "复位",
        "signal_rect": "矩形",
        "signal_tri": "三角",
        "signal_exp": "指数",
        "signal_sin": "正弦",
        "signal_impulse": "脉冲",
        "signal_custom": "自定义",
        "cont_title_1": "原始信号",
        "cont_title_2": "翻转、平移与相乘",
        "cont_title_3": "卷积输出",
        "cont_info_head": "连续卷积",
        "cont_info_eq": "y(t) = integral x(lambda) h(t-lambda) dlambda",
        "cont_info_t": "当前 t = {tau:.3f}",
        "cont_info_y": "y(t) = {y:.6f}",
        "cont_info_steps": "步骤：翻转 h(t) -> 平移成 h(t-lambda) -> 相乘 -> 积分",
        "x_template": "x[n] 模板",
        "x_values": "x[n] 序列",
        "h_template": "h[n] 模板",
        "h_values": "h[n] 序列",
        "tmpl_manual": "手动",
        "tmpl_impulse": "脉冲",
        "tmpl_unit_step": "单位阶跃",
        "tmpl_rect5": "矩形(5)",
        "tmpl_tri5": "三角(5)",
        "tmpl_exp08": "指数(0.8)",
        "disc_title_1": "离散卷积的翻转与平移",
        "disc_title_2": "逐点相乘",
        "disc_title_3": "卷积输出",
        "disc_info_head": "离散卷积",
        "disc_info_eq": "y[n] = sum x[k] h[n-k]",
        "disc_info_n": "当前 n = {n}",
        "disc_info_y": "y[n] = {y:.6f}",
        "disc_info_steps": "步骤：翻转 h[n] -> 平移成 h[n-k] -> 相乘 -> 求和",
        "signal_error": "信号错误：{err}",
        "sequence_error": "序列错误：{err}",
    },
}


def tr(lang, key):
    return STRINGS.get(lang, STRINGS["en"]).get(key, key)


def configure_matplotlib_fonts():
    preferred = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "Arial Unicode MS",
    ]
    available = {f.name for f in fontManager.ttflist}
    for name in preferred:
        if name in available:
            rcParams["font.family"] = FontProperties(family=name).get_name()
            break
    rcParams["axes.unicode_minus"] = False


class SafeExpression:
    def __init__(self, expr):
        self.expr = expr.strip()
        self._validate()

    def _validate(self):
        node = ast.parse(self.expr, mode="eval")
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                if not isinstance(sub.func, ast.Name):
                    raise ValueError("Only simple function calls are allowed")
                if sub.func.id not in _ALLOWED_FUNCS:
                    raise ValueError(f"Function not allowed: {sub.func.id}")
            elif isinstance(sub, ast.Name):
                if sub.id not in _ALLOWED_NAMES and sub.id not in _ALLOWED_FUNCS:
                    raise ValueError(f"Name not allowed: {sub.id}")
            elif isinstance(sub, (ast.BinOp, ast.UnaryOp, ast.Expression, ast.Load, ast.Constant)):
                continue
            elif isinstance(sub, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)):
                continue
            else:
                raise ValueError("Expression contains unsupported syntax")

    def eval(self, t):
        local_env = {"t": t, "pi": np.pi}
        local_env.update(_ALLOWED_FUNCS)
        return eval(self.expr, {"__builtins__": {}}, local_env)


@dataclass
class ContSignal:
    kind: str
    p1: float
    p2: float
    expr: str


@dataclass
class DiscSignal:
    values: np.ndarray


# -----------------------------
# Plot widgets
# -----------------------------

class MplCanvas(FigureCanvas):
    def __init__(self, nrows=1, ncols=1, figsize=(7, 5)):
        self.figure = Figure(figsize=figsize, tight_layout=True)
        self.axes = self.figure.subplots(nrows, ncols)
        if not isinstance(self.axes, np.ndarray):
            self.axes = np.array([self.axes])
        super().__init__(self.figure)


# -----------------------------
# Continuous convolution panel
# -----------------------------

class ContinuousPanel(QtWidgets.QWidget):
    def __init__(self, lang="en"):
        super().__init__()
        self.lang = lang
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._step_animation)
        self.anim_index = 0
        self.anim_step = 2

        self._build_ui()
        self._connect_signals()
        self._compute_and_draw()

    def _build_ui(self):
        layout = QtWidgets.QHBoxLayout(self)
        control = QtWidgets.QVBoxLayout()

        self.sig1_combo = QtWidgets.QComboBox()
        self.sig2_combo = QtWidgets.QComboBox()

        self.sig1_p1 = QtWidgets.QLineEdit("1.0")
        self.sig1_p2 = QtWidgets.QLineEdit("1.0")
        self.sig1_expr = QtWidgets.QLineEdit("sin(2*pi*1.0*t)")

        self.sig2_p1 = QtWidgets.QLineEdit("1.0")
        self.sig2_p2 = QtWidgets.QLineEdit("1.0")
        self.sig2_expr = QtWidgets.QLineEdit("rect(t,1.0)")

        self.t_min = QtWidgets.QLineEdit("-5.0")
        self.t_max = QtWidgets.QLineEdit("5.0")
        self.dt = QtWidgets.QLineEdit("0.01")

        self.play_btn = QtWidgets.QPushButton()
        self.step_btn = QtWidgets.QPushButton()
        self.reset_btn = QtWidgets.QPushButton()
        self.slider_label = QtWidgets.QLabel()
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setEnabled(False)
        self.slider.setMinimum(0)
        self.slider.setMaximum(0)

        self.info = QtWidgets.QTextEdit()
        self.info.setReadOnly(True)
        self.info.setMinimumHeight(160)

        self.label_sig1 = QtWidgets.QLabel()
        self.label_sig1_p1 = QtWidgets.QLabel()
        self.label_sig1_p2 = QtWidgets.QLabel()
        self.label_sig1_expr = QtWidgets.QLabel()
        self.label_sig2 = QtWidgets.QLabel()
        self.label_sig2_p1 = QtWidgets.QLabel()
        self.label_sig2_p2 = QtWidgets.QLabel()
        self.label_sig2_expr = QtWidgets.QLabel()
        self.label_trange = QtWidgets.QLabel()
        self.label_dt = QtWidgets.QLabel()
        self.label_info = QtWidgets.QLabel()

        control.addWidget(self.label_sig1)
        control.addWidget(self.sig1_combo)
        control.addWidget(self.label_sig1_p1)
        control.addWidget(self.sig1_p1)
        control.addWidget(self.label_sig1_p2)
        control.addWidget(self.sig1_p2)
        control.addWidget(self.label_sig1_expr)
        control.addWidget(self.sig1_expr)

        control.addWidget(self.label_sig2)
        control.addWidget(self.sig2_combo)
        control.addWidget(self.label_sig2_p1)
        control.addWidget(self.sig2_p1)
        control.addWidget(self.label_sig2_p2)
        control.addWidget(self.sig2_p2)
        control.addWidget(self.label_sig2_expr)
        control.addWidget(self.sig2_expr)

        control.addWidget(self.label_trange)
        control.addWidget(self.t_min)
        control.addWidget(self.t_max)
        control.addWidget(self.label_dt)
        control.addWidget(self.dt)

        control.addWidget(self.play_btn)
        control.addWidget(self.step_btn)
        control.addWidget(self.reset_btn)
        control.addWidget(self.slider_label)
        control.addWidget(self.slider)
        control.addWidget(self.label_info)
        control.addWidget(self.info)
        control.addStretch(1)

        self.canvas = MplCanvas(nrows=3, ncols=1, figsize=(7, 7))
        layout.addLayout(control, 2)
        layout.addWidget(self.canvas, 5)

        self._set_texts()

    def _connect_signals(self):
        for w in [
            self.sig1_combo,
            self.sig2_combo,
            self.sig1_p1,
            self.sig1_p2,
            self.sig1_expr,
            self.sig2_p1,
            self.sig2_p2,
            self.sig2_expr,
            self.t_min,
            self.t_max,
            self.dt,
        ]:
            if isinstance(w, QtWidgets.QComboBox):
                w.currentIndexChanged.connect(self._compute_and_draw)
            else:
                w.editingFinished.connect(self._compute_and_draw)

        self.play_btn.clicked.connect(self._toggle_play)
        self.step_btn.clicked.connect(self._step_once)
        self.reset_btn.clicked.connect(self._reset_anim)
        self.slider.valueChanged.connect(self._on_slider_change)

    def _read_float(self, line_edit, default):
        try:
            return float(line_edit.text())
        except ValueError:
            return default

    def _get_signal(self, kind, p1, p2, expr, t, dt):
        if kind == "rect":
            return rect(t, p1)
        if kind == "tri":
            return tri(t, p1)
        if kind == "exp":
            return exp_decay(t, p1)
        if kind == "sin":
            return sinusoid(t, p1)
        if kind == "impulse":
            return impulse(t, dt)
        if kind == "custom":
            safe = SafeExpression(expr)
            return safe.eval(t)
        raise ValueError("Unknown signal type")

    def _compute_and_draw(self):
        t_min = self._read_float(self.t_min, -5.0)
        t_max = self._read_float(self.t_max, 5.0)
        dt = self._read_float(self.dt, 0.01)
        if t_max <= t_min or dt <= 0:
            return

        t = np.arange(t_min, t_max + dt, dt)

        s1 = ContSignal(
            self.sig1_combo.currentData(),
            self._read_float(self.sig1_p1, 1.0),
            self._read_float(self.sig1_p2, 1.0),
            self.sig1_expr.text(),
        )
        s2 = ContSignal(
            self.sig2_combo.currentData(),
            self._read_float(self.sig2_p1, 1.0),
            self._read_float(self.sig2_p2, 1.0),
            self.sig2_expr.text(),
        )

        try:
            x = self._get_signal(s1.kind, s1.p1, s1.p2, s1.expr, t, dt)
            h = self._get_signal(s2.kind, s2.p1, s2.p2, s2.expr, t, dt)
        except Exception as exc:
            self.info.setPlainText(tr(self.lang, "signal_error").format(err=exc))
            return

        self.t = t
        self.x = x
        self.h = h

        # Compute full convolution for reference curve
        conv = np.zeros_like(t)
        for i, tau in enumerate(t):
            h_shift = np.interp(tau - t, t, h, left=0.0, right=0.0)
            conv[i] = np.trapezoid(x * h_shift, t)
        self.conv = conv

        self.anim_index = 0
        self._refresh_slider_range()
        self._draw_frame(0)

    def _draw_frame(self, idx):
        t = self.t
        x = self.x
        h = self.h
        tau = t[idx]

        self.slider.blockSignals(True)
        self.slider.setValue(idx)
        self.slider.blockSignals(False)

        h_flip = np.interp(-t, t, h, left=0.0, right=0.0)
        h_shift = np.interp(tau - t, t, h, left=0.0, right=0.0)
        product = x * h_shift
        y_tau = np.trapezoid(product, t)

        ax1, ax2, ax3 = self.canvas.axes
        ax1.clear()
        ax2.clear()
        ax3.clear()

        ax1.plot(t, x, label="x(t)")
        ax1.plot(t, h, label="h(t)")
        ax1.set_title(tr(self.lang, "cont_title_1"))
        ax1.legend(loc="upper right")
        ax1.grid(True, alpha=0.3)

        ax2.plot(t, x, label="x(t)")
        ax2.plot(t, h_flip, label="h(-t)", linestyle="--", alpha=0.6)
        ax2.plot(t, h_shift, label=f"h({tau:+.2f}-t)")
        ax2.plot(t, product, label="x(t) * h(tau-t)")
        ax2.fill_between(t, 0.0, product, where=product >= 0.0, color="C2", alpha=0.2)
        ax2.fill_between(t, 0.0, product, where=product < 0.0, color="C3", alpha=0.2)
        ax2.set_title(tr(self.lang, "cont_title_2"))
        ax2.legend(loc="upper right")
        ax2.grid(True, alpha=0.3)

        ax3.plot(t, self.conv, label="y(t) = x * h")
        ax3.axvline(tau, color="C3", linestyle=":", alpha=0.6)
        ax3.plot([tau], [y_tau], "ro")
        ax3.set_title(tr(self.lang, "cont_title_3"))
        ax3.legend(loc="upper right")
        ax3.grid(True, alpha=0.3)

        self.canvas.draw()

        self.info.setPlainText(
            "\n".join(
                [
                    tr(self.lang, "cont_info_head"),
                    tr(self.lang, "cont_info_eq"),
                    "",
                    tr(self.lang, "cont_info_t").format(tau=tau),
                    tr(self.lang, "cont_info_y").format(y=y_tau),
                    tr(self.lang, "cont_info_steps"),
                ]
            )
        )

    def _toggle_play(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play_btn.setText(tr(self.lang, "play"))
            self.slider.setEnabled(True)
        else:
            self.timer.start(30)
            self.play_btn.setText(tr(self.lang, "pause"))
            self.slider.setEnabled(False)

    def _step_animation(self):
        self.anim_index = (self.anim_index + self.anim_step) % len(self.t)
        self._draw_frame(self.anim_index)

    def _step_once(self):
        self.anim_index = (self.anim_index + self.anim_step) % len(self.t)
        self._draw_frame(self.anim_index)

    def _reset_anim(self):
        self.anim_index = 0
        self._draw_frame(self.anim_index)

    def _refresh_slider_range(self):
        if hasattr(self, "t"):
            self.slider.setMinimum(0)
            self.slider.setMaximum(max(len(self.t) - 1, 0))
            self.slider.setEnabled(not self.timer.isActive())

    def _on_slider_change(self, value):
        if not self.timer.isActive() and hasattr(self, "t"):
            self.anim_index = int(value)
            self._draw_frame(self.anim_index)

    def _set_combo_items(self, combo):
        current = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        for key in SIGNAL_KEYS:
            combo.addItem(tr(self.lang, f"signal_{key}"), key)
        if current is not None:
            index = combo.findData(current)
            if index >= 0:
                combo.setCurrentIndex(index)
        combo.blockSignals(False)

    def _set_texts(self):
        self.label_sig1.setText(tr(self.lang, "sig_x"))
        self.label_sig1_p1.setText(tr(self.lang, "p1_label"))
        self.label_sig1_p2.setText(tr(self.lang, "p2_label"))
        self.label_sig1_expr.setText(tr(self.lang, "expr_x"))
        self.label_sig2.setText(tr(self.lang, "sig_h"))
        self.label_sig2_p1.setText(tr(self.lang, "p1_label"))
        self.label_sig2_p2.setText(tr(self.lang, "p2_label"))
        self.label_sig2_expr.setText(tr(self.lang, "expr_h"))
        self.label_trange.setText(tr(self.lang, "t_range"))
        self.label_dt.setText(tr(self.lang, "dt"))
        self.label_info.setText(tr(self.lang, "explanation"))
        self.slider_label.setText(tr(self.lang, "cont_slider"))
        if self.timer.isActive():
            self.play_btn.setText(tr(self.lang, "pause"))
        else:
            self.play_btn.setText(tr(self.lang, "play"))
        self.step_btn.setText(tr(self.lang, "step"))
        self.reset_btn.setText(tr(self.lang, "reset"))
        self._refresh_slider_range()
        self._set_combo_items(self.sig1_combo)
        self._set_combo_items(self.sig2_combo)

    def set_language(self, lang):
        self.lang = lang
        self._set_texts()
        self._draw_frame(self.anim_index)


# -----------------------------
# Discrete convolution panel
# -----------------------------

class DiscretePanel(QtWidgets.QWidget):
    def __init__(self, lang="en"):
        super().__init__()
        self.lang = lang
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._step_animation)
        self.anim_index = 0
        self.anim_step = 1

        self._build_ui()
        self._connect_signals()
        self._compute_and_draw()

    def _build_ui(self):
        layout = QtWidgets.QHBoxLayout(self)
        control = QtWidgets.QVBoxLayout()

        self.template_x = QtWidgets.QComboBox()
        self.template_h = QtWidgets.QComboBox()

        self.input_x = QtWidgets.QLineEdit("1,2,3,2,1")
        self.input_h = QtWidgets.QLineEdit("1,1,1")

        self.play_btn = QtWidgets.QPushButton()
        self.step_btn = QtWidgets.QPushButton()
        self.reset_btn = QtWidgets.QPushButton()
        self.slider_label = QtWidgets.QLabel()
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setEnabled(False)
        self.slider.setMinimum(0)
        self.slider.setMaximum(0)

        self.info = QtWidgets.QTextEdit()
        self.info.setReadOnly(True)
        self.info.setMinimumHeight(160)

        self.label_x_template = QtWidgets.QLabel()
        self.label_x_values = QtWidgets.QLabel()
        self.label_h_template = QtWidgets.QLabel()
        self.label_h_values = QtWidgets.QLabel()
        self.label_info = QtWidgets.QLabel()

        control.addWidget(self.label_x_template)
        control.addWidget(self.template_x)
        control.addWidget(self.label_x_values)
        control.addWidget(self.input_x)

        control.addWidget(self.label_h_template)
        control.addWidget(self.template_h)
        control.addWidget(self.label_h_values)
        control.addWidget(self.input_h)

        control.addWidget(self.play_btn)
        control.addWidget(self.step_btn)
        control.addWidget(self.reset_btn)
        control.addWidget(self.slider_label)
        control.addWidget(self.slider)
        control.addWidget(self.label_info)
        control.addWidget(self.info)
        control.addStretch(1)

        self.canvas = MplCanvas(nrows=3, ncols=1, figsize=(7, 7))
        layout.addLayout(control, 2)
        layout.addWidget(self.canvas, 5)

        self._set_texts()

    def _connect_signals(self):
        self.template_x.currentIndexChanged.connect(self._apply_template_x)
        self.template_h.currentIndexChanged.connect(self._apply_template_h)
        self.input_x.editingFinished.connect(self._compute_and_draw)
        self.input_h.editingFinished.connect(self._compute_and_draw)

        self.play_btn.clicked.connect(self._toggle_play)
        self.step_btn.clicked.connect(self._step_once)
        self.reset_btn.clicked.connect(self._reset_anim)
        self.slider.valueChanged.connect(self._on_slider_change)

    def _apply_template_x(self):
        key = self.template_x.currentData()
        if key != "manual":
            self.input_x.setText(self._template_values(key))
        self._compute_and_draw()

    def _apply_template_h(self):
        key = self.template_h.currentData()
        if key != "manual":
            self.input_h.setText(self._template_values(key))
        self._compute_and_draw()

    def _template_values(self, key):
        if key == "impulse":
            return "1"
        if key == "unit_step":
            return "1,1,1,1,1"
        if key == "rect5":
            return "1,1,1,1,1"
        if key == "tri5":
            return "1,2,3,2,1"
        if key == "exp08":
            return "1,0.8,0.64,0.512,0.4096"
        return ""

    def _parse_sequence(self, text):
        parts = [p.strip() for p in text.split(",") if p.strip()]
        return np.array([float(p) for p in parts], dtype=float)

    def _compute_and_draw(self):
        try:
            x = self._parse_sequence(self.input_x.text())
            h = self._parse_sequence(self.input_h.text())
        except Exception as exc:
            self.info.setPlainText(tr(self.lang, "sequence_error").format(err=exc))
            return

        if len(x) == 0 or len(h) == 0:
            return

        self.x = x
        self.h = h
        self.y = np.convolve(x, h)
        self.anim_index = 0
        self._refresh_slider_range()
        self._draw_frame(0)

    def _draw_frame(self, idx):
        x = self.x
        h = self.h
        y = self.y

        self.slider.blockSignals(True)
        self.slider.setValue(idx)
        self.slider.blockSignals(False)

        n_x = np.arange(len(x))
        n_h = np.arange(len(h))
        n_y = np.arange(len(y))

        h_flip = h[::-1]
        shift = idx - (len(h) - 1)
        n_h_shift = n_h + shift

        ax1, ax2, ax3 = self.canvas.axes
        ax1.clear()
        ax2.clear()
        ax3.clear()

        ax1.stem(n_x, x, basefmt=" ", linefmt="C0-", markerfmt="C0o", label="x[n]")
        ax1.stem(n_h_shift, h_flip, basefmt=" ", linefmt="C1-", markerfmt="C1s", label="h[-n+k]")
        ax1.set_title(tr(self.lang, "disc_title_1"))
        ax1.legend(loc="upper right")
        ax1.grid(True, alpha=0.3)

        prod = np.zeros_like(n_x, dtype=float)
        overlap = np.zeros_like(n_x, dtype=bool)
        for i, n in enumerate(n_h_shift):
            if 0 <= n < len(x):
                prod[n] = x[n] * h_flip[i]
                overlap[n] = True

        ax2.stem(n_x, prod, basefmt=" ", linefmt="C2-", markerfmt="C2^", label="x[n] * h[n-k]")
        ax2.plot(n_x[overlap], prod[overlap], "o", color="C2")
        ax2.set_title(tr(self.lang, "disc_title_2"))
        ax2.legend(loc="upper right")
        ax2.grid(True, alpha=0.3)

        ax3.stem(n_y, y, basefmt=" ", linefmt="C3-", markerfmt="C3s", label="y[n]")
        ax3.plot([idx], [y[idx]], "ro")
        ax3.set_title(tr(self.lang, "disc_title_3"))
        ax3.legend(loc="upper right")
        ax3.grid(True, alpha=0.3)

        self.canvas.draw()

        self.info.setPlainText(
            "\n".join(
                [
                    tr(self.lang, "disc_info_head"),
                    tr(self.lang, "disc_info_eq"),
                    "",
                    tr(self.lang, "disc_info_n").format(n=idx),
                    tr(self.lang, "disc_info_y").format(y=y[idx]),
                    tr(self.lang, "disc_info_steps"),
                ]
            )
        )

    def _toggle_play(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play_btn.setText(tr(self.lang, "play"))
            self.slider.setEnabled(True)
        else:
            self.timer.start(150)
            self.play_btn.setText(tr(self.lang, "pause"))
            self.slider.setEnabled(False)

    def _step_animation(self):
        if self._has_y_data():
            self.anim_index = (self.anim_index + self.anim_step) % len(self.y)
            self._draw_frame(self.anim_index)

    def _step_once(self):
        if self._has_y_data():
            self.anim_index = (self.anim_index + self.anim_step) % len(self.y)
            self._draw_frame(self.anim_index)

    def _reset_anim(self):
        self.anim_index = 0
        self._draw_frame(self.anim_index)

    def _refresh_slider_range(self):
        if self._has_y_data():
            self.slider.setMinimum(0)
            self.slider.setMaximum(max(len(self.y) - 1, 0))
            self.slider.setEnabled(not self.timer.isActive())

    def _on_slider_change(self, value):
        if not self.timer.isActive() and self._has_y_data():
            self.anim_index = int(value)
            self._draw_frame(self.anim_index)

    def _has_y_data(self):
        return isinstance(getattr(self, "y", None), np.ndarray)

    def _set_template_items(self, combo):
        current = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(tr(self.lang, "tmpl_manual"), "manual")
        combo.addItem(tr(self.lang, "tmpl_impulse"), "impulse")
        combo.addItem(tr(self.lang, "tmpl_unit_step"), "unit_step")
        combo.addItem(tr(self.lang, "tmpl_rect5"), "rect5")
        combo.addItem(tr(self.lang, "tmpl_tri5"), "tri5")
        combo.addItem(tr(self.lang, "tmpl_exp08"), "exp08")
        if current is not None:
            index = combo.findData(current)
            if index >= 0:
                combo.setCurrentIndex(index)
        combo.blockSignals(False)

    def _set_texts(self):
        self.label_x_template.setText(tr(self.lang, "x_template"))
        self.label_x_values.setText(tr(self.lang, "x_values"))
        self.label_h_template.setText(tr(self.lang, "h_template"))
        self.label_h_values.setText(tr(self.lang, "h_values"))
        self.label_info.setText(tr(self.lang, "explanation"))
        self.slider_label.setText(tr(self.lang, "disc_slider"))
        if self.timer.isActive():
            self.play_btn.setText(tr(self.lang, "pause"))
        else:
            self.play_btn.setText(tr(self.lang, "play"))
        self.step_btn.setText(tr(self.lang, "step"))
        self.reset_btn.setText(tr(self.lang, "reset"))
        self._refresh_slider_range()
        self._set_template_items(self.template_x)
        self._set_template_items(self.template_h)

    def set_language(self, lang):
        self.lang = lang
        self._set_texts()
        self._draw_frame(self.anim_index)


# -----------------------------
# Main window
# -----------------------------

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.lang = "en"
        self.setWindowTitle(tr(self.lang, "app_title"))
        self.resize(1200, 780)

        self.cont_panel = ContinuousPanel(self.lang)
        self.disc_panel = DiscretePanel(self.lang)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self.cont_panel, tr(self.lang, "tab_cont"))
        self.tabs.addTab(self.disc_panel, tr(self.lang, "tab_disc"))

        top = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(top)
        lang_row = QtWidgets.QHBoxLayout()

        self.lang_label = QtWidgets.QLabel(tr(self.lang, "lang_label"))
        self.lang_combo = QtWidgets.QComboBox()
        self.lang_combo.addItem(tr(self.lang, "lang_en"), "en")
        self.lang_combo.addItem(tr(self.lang, "lang_zh"), "zh")
        self.lang_combo.currentIndexChanged.connect(self._on_lang_change)

        lang_row.addWidget(self.lang_label)
        lang_row.addWidget(self.lang_combo)
        lang_row.addStretch(1)

        layout.addLayout(lang_row)
        layout.addWidget(self.tabs)
        self.setCentralWidget(top)

    def _on_lang_change(self):
        self.lang = self.lang_combo.currentData()
        self.setWindowTitle(tr(self.lang, "app_title"))
        self.lang_label.setText(tr(self.lang, "lang_label"))

        self.lang_combo.blockSignals(True)
        current = self.lang_combo.currentData()
        self.lang_combo.clear()
        self.lang_combo.addItem(tr(self.lang, "lang_en"), "en")
        self.lang_combo.addItem(tr(self.lang, "lang_zh"), "zh")
        index = self.lang_combo.findData(current)
        if index >= 0:
            self.lang_combo.setCurrentIndex(index)
        self.lang_combo.blockSignals(False)

        self.tabs.setTabText(0, tr(self.lang, "tab_cont"))
        self.tabs.setTabText(1, tr(self.lang, "tab_disc"))
        self.cont_panel.set_language(self.lang)
        self.disc_panel.set_language(self.lang)


def main():
    configure_matplotlib_fonts()
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
