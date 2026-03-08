"""
Ядро детектора: YOLOv8 + фильтры + ROI
"""

import cv2
import numpy as np
import torch
from dataclasses import dataclass, field
from typing import Optional
from ultralytics import YOLO

from color_detector import detect_color

# Маппинг COCO-классов YOLOv8
YOLO_CLASSES = {
    0:  "человек",
    2:  "легковая",
    3:  "мотоцикл",
    5:  "автобус",
    7:  "грузовик",
}

# Цвет рамки для каждого типа объекта (BGR)
BOX_COLORS = {
    "человек":   (0, 255, 0),
    "легковая":  (255, 128, 0),
    "грузовик":  (0, 128, 255),
    "автобус":   (255, 0, 255),
    "мотоцикл":  (0, 255, 255),
}


@dataclass
class DetectionFilters:
    """Набор активных фильтров."""
    # Типы объектов
    show_person: bool = True
    show_car: bool = True
    show_truck: bool = True
    show_bus: bool = True
    show_motorcycle: bool = False

    # Цвет машины (пустой список = любой)
    car_colors: list = field(default_factory=list)

    # Цвет одежды (пустой = любой)
    clothing_top_colors: list = field(default_factory=list)
    clothing_bottom_colors: list = field(default_factory=list)
    headwear_colors: list = field(default_factory=list)
    shoes_colors: list = field(default_factory=list)

    # Порог уверенности
    confidence: float = 0.45


@dataclass
class Detection:
    """Один найденный объект."""
    type: str
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    car_color: Optional[str] = None
    clothing_top: Optional[str] = None
    clothing_bottom: Optional[str] = None
    headwear_color: Optional[str] = None
    shoes_color: Optional[str] = None

    @property
    def label(self) -> str:
        parts = [self.type]
        if self.car_color:
            parts.append(self.car_color)
        if self.clothing_top:
            parts.append(f"верх:{self.clothing_top}")
        if self.clothing_bottom:
            parts.append(f"низ:{self.clothing_bottom}")
        if self.headwear_color:
            parts.append(f"голова:{self.headwear_color}")
        if self.shoes_color:
            parts.append(f"обувь:{self.shoes_color}")
        parts.append(f"{self.confidence:.0%}")
        return " | ".join(parts)


class VideoDetector:
    """
    Детектор объектов на видео.
    Использует YOLOv8 с CUDA и применяет пользовательские фильтры.
    """

    def __init__(self, model_size: str = "m"):
        """
        model_size: n | s | m | l | x
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_size = model_size
        self.model = self._load_model(model_size)

        self.filters = DetectionFilters()

        # ROI: None = вся картинка, иначе (x1, y1, x2, y2)
        self.roi: Optional[tuple] = None

        # Для рисования ROI мышью
        self._roi_drawing = False
        self._roi_start = None

    def _load_model(self, model_size: str):
        model = YOLO(f"yolov8{model_size}.pt")
        model.to(self.device)
        self.model_size = model_size
        return model

    def set_model_size(self, model_size: str):
        self.model = self._load_model(model_size)

    def _matches_selected_label(self, detected_color: Optional[str], selected_colors: list[str]) -> bool:
        if not selected_colors:
            return True
        return detected_color in selected_colors

    # ------------------------------------------------------------------ #
    #  ROI                                                                 #
    # ------------------------------------------------------------------ #

    def start_roi(self, x: int, y: int):
        self._roi_drawing = True
        self._roi_start = (x, y)
        self.roi = None

    def update_roi(self, x: int, y: int) -> Optional[tuple]:
        if self._roi_drawing and self._roi_start:
            x0, y0 = self._roi_start
            self.roi = (min(x0, x), min(y0, y), max(x0, x), max(y0, y))
        return self.roi

    def end_roi(self, x: int, y: int):
        self.update_roi(x, y)
        self._roi_drawing = False

    def clear_roi(self):
        self.roi = None
        self._roi_drawing = False
        self._roi_start = None

    # ------------------------------------------------------------------ #
    #  Основная обработка кадра                                           #
    # ------------------------------------------------------------------ #

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, list[Detection]]:
        """
        Обрабатывает один кадр.
        Возвращает (кадр с отрисовкой, список Detection).
        """
        output = frame.copy()
        detections: list[Detection] = []

        # Определяем зону анализа
        if self.roi:
            rx1, ry1, rx2, ry2 = self.roi
            roi_frame = frame[ry1:ry2, rx1:rx2]
            offset = (rx1, ry1)
        else:
            roi_frame = frame
            offset = (0, 0)

        if roi_frame.size == 0:
            self._draw_roi(output)
            return output, detections

        # YOLO inference
        results = self.model(
            roi_frame,
            conf=self.filters.confidence,
            verbose=False,
            device=self.device
        )

        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                if cls_id not in YOLO_CLASSES:
                    continue
                obj_type = YOLO_CLASSES[cls_id]

                # Проверяем, включён ли этот тип
                if not self._type_enabled(obj_type):
                    continue

                conf = float(box.conf[0])
                bx1, by1, bx2, by2 = map(int, box.xyxy[0])

                # Переводим координаты в глобальные
                gx1 = bx1 + offset[0]
                gy1 = by1 + offset[1]
                gx2 = bx2 + offset[0]
                gy2 = by2 + offset[1]

                # Вырезаем объект для анализа
                crop = frame[gy1:gy2, gx1:gx2]
                if crop.size == 0:
                    continue

                det = Detection(
                    type=obj_type,
                    x1=gx1, y1=gy1, x2=gx2, y2=gy2,
                    confidence=conf
                )

                # Анализ для машин
                if obj_type in ("легковая", "грузовик", "автобус", "мотоцикл"):
                    det.car_color = detect_color(crop, region="car")
                    if not self._matches_selected_label(det.car_color, self.filters.car_colors):
                        continue

                # Анализ для людей
                if obj_type == "человек":
                    det.clothing_top = detect_color(crop, region="top")
                    det.clothing_bottom = detect_color(crop, region="bottom")
                    det.headwear_color = detect_color(crop, region="headwear")
                    det.shoes_color = detect_color(crop, region="shoes")

                    if not self._matches_selected_label(det.clothing_top, self.filters.clothing_top_colors):
                        continue
                    if not self._matches_selected_label(det.clothing_bottom, self.filters.clothing_bottom_colors):
                        continue
                    if not self._matches_selected_label(det.headwear_color, self.filters.headwear_colors):
                        continue
                    if not self._matches_selected_label(det.shoes_color, self.filters.shoes_colors):
                        continue

                detections.append(det)
                self._draw_detection(output, det)

        self._draw_roi(output)
        self._draw_stats(output, detections)
        return output, detections

    # ------------------------------------------------------------------ #
    #  Вспомогательные методы отрисовки                                   #
    # ------------------------------------------------------------------ #

    def _type_enabled(self, obj_type: str) -> bool:
        mapping = {
            "человек":  self.filters.show_person,
            "легковая": self.filters.show_car,
            "грузовик": self.filters.show_truck,
            "автобус":  self.filters.show_bus,
            "мотоцикл": self.filters.show_motorcycle,
        }
        return mapping.get(obj_type, False)

    def _draw_detection(self, frame: np.ndarray, det: Detection):
        color = BOX_COLORS.get(det.type, (200, 200, 200))
        cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)

        # Подпись над рамкой
        label = det.label
        (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(det.y1 - 5, lh + 5)
        cv2.rectangle(frame, (det.x1, ty - lh - baseline), (det.x1 + lw, ty), color, -1)
        cv2.putText(frame, label, (det.x1, ty - baseline),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    def _draw_roi(self, frame: np.ndarray):
        if self.roi:
            x1, y1, x2, y2 = self.roi
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, "ROI", (x1 + 4, y1 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    def _draw_stats(self, frame: np.ndarray, detections: list[Detection]):
        h = frame.shape[0]
        counts = {}
        for d in detections:
            counts[d.type] = counts.get(d.type, 0) + 1
        lines = [f"{k}: {v}" for k, v in counts.items()]
        lines.insert(0, f"Всего: {len(detections)}")
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (10, h - 15 - i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, line, (10, h - 15 - i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
