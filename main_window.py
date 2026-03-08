"""
Главное окно приложения.
"""

import os
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout,
    QMenuBar, QMenu, QStatusBar, QFileDialog, QMessageBox
)
from PyQt6.QtGui import QAction
from PyQt6.QtCore import Qt

from app_logging import get_logger
from detector import VideoDetector
from video_widget import VideoWidget
from filter_panel import FilterPanel

SAVE_DIR = "results"
logger = get_logger()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        logger.info("Initializing MainWindow")
        self.setWindowTitle("Video Object Detector")
        self.resize(1280, 720)
        self.setMinimumSize(900, 600)

        # Центральный детектор (общий для панели и видео)
        self.detector = VideoDetector(model_size="m")

        # Виджеты
        self.filter_panel = FilterPanel(self.detector)
        self.video_widget  = VideoWidget(self.detector, save_dir=SAVE_DIR)

        # Компоновка
        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)
        layout.addWidget(self.filter_panel)
        layout.addWidget(self.video_widget, stretch=1)
        self.setCentralWidget(central)

        self._build_menu()
        self.statusBar().showMessage(
            f"Готов  |  Устройство: {self._device_label()}  |  Результаты сохраняются в: {os.path.abspath(SAVE_DIR)}"
        )
        logger.info("MainWindow initialized")

    def _device_label(self) -> str:
        return "CUDA" if self.detector.device == "cuda" else "CPU"

    def _build_menu(self):
        menubar = self.menuBar()

        # Файл
        file_menu = menubar.addMenu("Файл")

        act_open = QAction("📂 Открыть видео...", self)
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self.video_widget.open_file)
        file_menu.addAction(act_open)

        act_results = QAction("📁 Открыть папку результатов", self)
        act_results.triggered.connect(self._open_results)
        file_menu.addAction(act_results)

        file_menu.addSeparator()

        act_exit = QAction("Выход", self)
        act_exit.setShortcut("Ctrl+Q")
        act_exit.triggered.connect(self.close)
        file_menu.addAction(act_exit)

        # Модель
        model_menu = menubar.addMenu("Модель YOLO")
        for size, label in [("n", "Nano (быстрее)"), ("s", "Small"),
                             ("m", "Medium ✓"), ("l", "Large"), ("x", "XLarge (точнее)")]:
            act = QAction(label, self)
            act.triggered.connect(lambda _, s=size: self._change_model(s))
            model_menu.addAction(act)

        # Справка
        help_menu = menubar.addMenu("Справка")
        act_about = QAction("О программе", self)
        act_about.triggered.connect(self._about)
        help_menu.addAction(act_about)

    def _open_results(self):
        path = os.path.abspath(SAVE_DIR)
        os.makedirs(path, exist_ok=True)
        import subprocess, sys
        if sys.platform == "win32":
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])

    def _change_model(self, size: str):
        self.video_widget.stop()
        self.detector.set_model_size(size)
        logger.info("YOLO model changed to yolov8%s on %s", size, self.detector.device)
        self.statusBar().showMessage(
            f"Модель изменена на YOLOv8{size}  |  Устройство: {self._device_label()}"
        )

    def _about(self):
        QMessageBox.information(self, "О программе",
            "Video Object Detector v1.0\n\n"
            "Стек: YOLOv8 + PyQt6 + OpenCV\n"
            "Детекция: машины, грузовики, автобусы, люди\n"
            "Фильтры: тип, пол, цвет машины, цвет одежды\n"
            "ROI: рисуется мышью прямо на видео\n\n"
            "Результаты сохраняются в папку /results"
        )

    def closeEvent(self, event):
        self.video_widget.stop()
        super().closeEvent(event)
