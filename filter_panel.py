"""
Панель фильтров — левая колонка главного окна.
"""

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QCheckBox, QLabel,
    QSlider, QPushButton, QScrollArea, QFrame
)

from detector import VideoDetector, DetectionFilters
from color_detector import ALL_COLORS


# Цвет-точка рядом с чекбоксом
COLOR_DOTS = {
    "красный":    "#e53935",
    "оранжевый":  "#fb8c00",
    "жёлтый":     "#fdd835",
    "зелёный":    "#43a047",
    "голубой":    "#00acc1",
    "синий":      "#1e88e5",
    "фиолетовый": "#8e24aa",
    "белый":      "#f5f5f5",
    "серый":      "#9e9e9e",
    "чёрный":     "#212121",
}


def _color_label(color_name: str) -> QWidget:
    """Строка: цветной квадрат + название."""
    w = QWidget()
    row = QHBoxLayout(w)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)
    dot = QLabel("■")
    hex_c = COLOR_DOTS.get(color_name, "#888")
    dot.setStyleSheet(f"color:{hex_c}; font-size:16px;")
    row.addWidget(dot)
    row.addWidget(QLabel(color_name))
    row.addStretch()
    return w


class FilterPanel(QWidget):
    """Панель с чекбоксами фильтров."""

    def __init__(self, detector: VideoDetector):
        super().__init__()
        self.detector = detector
        self.setFixedWidth(240)
        self._type_checks: dict[str, QCheckBox] = {}
        self._color_checks_car: dict[str, QCheckBox] = {}
        self._color_checks_top: dict[str, QCheckBox] = {}
        self._color_checks_bot: dict[str, QCheckBox] = {}
        self._color_checks_headwear: dict[str, QCheckBox] = {}
        self._color_checks_shoes: dict[str, QCheckBox] = {}
        self._confidence_slider: QSlider | None = None
        self._build_ui()

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(6)

        title = QLabel("⚙  Фильтры")
        title.setStyleSheet("font-size:15px; font-weight:bold; padding:4px 0;")
        outer.addWidget(title)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(8)

        # --- Тип объекта ---
        layout.addWidget(self._section_types())
        # --- Цвет машины ---
        layout.addWidget(self._section_colors(
            "Цвет машины", self._color_checks_car
        ))
        # --- Цвет одежды (верх) ---
        layout.addWidget(self._section_colors(
            "Одежда — верх", self._color_checks_top
        ))
        # --- Цвет одежды (низ) ---
        layout.addWidget(self._section_colors(
            "Одежда — низ", self._color_checks_bot
        ))
        # --- Цвет головного убора ---
        layout.addWidget(self._section_colors(
            "Головной убор", self._color_checks_headwear
        ))
        # --- Цвет обуви ---
        layout.addWidget(self._section_colors(
            "Обувь", self._color_checks_shoes
        ))
        # --- Уверенность ---
        layout.addWidget(self._section_confidence())
        layout.addStretch()

        scroll_area.setWidget(container)
        outer.addWidget(scroll_area)

        # Кнопка сброса
        btn_reset = QPushButton("↺  Сбросить все фильтры")
        btn_reset.clicked.connect(self.reset_all)
        btn_reset.setStyleSheet("padding:6px;")
        outer.addWidget(btn_reset)

    # ------------------------------------------------------------------ #
    #  Секции                                                              #
    # ------------------------------------------------------------------ #

    def _section_types(self) -> QGroupBox:
        grp = QGroupBox("Тип объекта")
        layout = QVBoxLayout(grp)
        layout.setSpacing(2)

        items = [
            ("Человек",   "show_person",     True),
            ("Легковая",  "show_car",        True),
            ("Грузовик",  "show_truck",      True),
            ("Автобус",   "show_bus",        True),
            ("Мотоцикл",  "show_motorcycle", False),
        ]
        for label, attr, default in items:
            cb = QCheckBox(label)
            cb.setChecked(default)
            cb.stateChanged.connect(lambda state, a=attr: self._set_filter(a, bool(state)))
            self._type_checks[attr] = cb
            layout.addWidget(cb)
        return grp

    def _section_colors(self, title: str, checks_dict: dict) -> QGroupBox:
        grp = QGroupBox(title)
        layout = QVBoxLayout(grp)
        layout.setSpacing(1)

        for color in ALL_COLORS:
            row = QHBoxLayout()
            cb = QCheckBox()
            cb.stateChanged.connect(
                lambda state, c=color, d=checks_dict, t=title:
                    self._on_color_changed(c, bool(state), t)
            )
            checks_dict[color] = cb

            row.addWidget(cb)
            row.addWidget(_color_label(color))
            layout.addLayout(row)

        return grp

    def _section_confidence(self) -> QGroupBox:
        grp = QGroupBox("Уверенность детекции")
        layout = QVBoxLayout(grp)

        self._conf_label = QLabel("45%")
        self._conf_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._conf_label)

        self._confidence_slider = QSlider(Qt.Orientation.Horizontal)
        self._confidence_slider.setRange(20, 95)
        self._confidence_slider.setValue(45)
        self._confidence_slider.setTickInterval(5)
        self._confidence_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self._confidence_slider.valueChanged.connect(self._on_conf_changed)
        layout.addWidget(self._confidence_slider)
        return grp

    # ------------------------------------------------------------------ #
    #  Логика обновления фильтров                                         #
    # ------------------------------------------------------------------ #

    def _set_filter(self, attr: str, value):
        setattr(self.detector.filters, attr, value)

    def _on_color_changed(self, color: str, checked: bool, section_title: str):
        if "машины" in section_title:
            lst = self.detector.filters.car_colors
        elif "Головной убор" in section_title:
            lst = self.detector.filters.headwear_colors
        elif "Обувь" in section_title:
            lst = self.detector.filters.shoes_colors
        elif "верх" in section_title:
            lst = self.detector.filters.clothing_top_colors
        else:
            lst = self.detector.filters.clothing_bottom_colors

        if checked and color not in lst:
            lst.append(color)
        elif not checked and color in lst:
            lst.remove(color)

    def _on_conf_changed(self, value: int):
        self.detector.filters.confidence = value / 100
        self._conf_label.setText(f"{value}%")

    def reset_all(self):
        """Сбрасывает фильтры к значениям по умолчанию."""
        self.detector.filters = DetectionFilters()

        defaults = DetectionFilters()
        for attr, cb in self._type_checks.items():
            cb.blockSignals(True)
            cb.setChecked(getattr(defaults, attr))
            cb.blockSignals(False)

        # Перерисовываем — проще пересоздать виджет нельзя,
        # поэтому просто снимаем чекбоксы
        for d in (self._color_checks_car,
                  self._color_checks_top,
                  self._color_checks_bot,
                  self._color_checks_headwear,
                  self._color_checks_shoes):
            for cb in d.values():
                cb.blockSignals(True)
                cb.setChecked(False)
                cb.blockSignals(False)

        self._gender_group.button(0).setChecked(True)
        if self._confidence_slider is not None:
            self._confidence_slider.blockSignals(True)
            self._confidence_slider.setValue(int(defaults.confidence * 100))
            self._confidence_slider.blockSignals(False)
        self._conf_label.setText(f"{int(defaults.confidence * 100)}%")
