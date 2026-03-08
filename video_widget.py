"""
Виджет видеоплеера с поддержкой рисования ROI мышью.
"""

import os
import time
import cv2
import numpy as np
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QMouseEvent
from PyQt6.QtWidgets import (
    QWidget, QLabel, QVBoxLayout, QHBoxLayout,
    QPushButton, QSlider, QFileDialog, QSizePolicy
)

from app_logging import get_logger
from detector import VideoDetector, Detection


logger = get_logger()


class FrameWorker(QThread):
    """
    Фоновый поток: читает кадры из видео и запускает детектор.
    """
    frame_ready = pyqtSignal(np.ndarray, list)   # (кадр BGR, список Detection)
    finished    = pyqtSignal()
    progress    = pyqtSignal(int, int)            # (текущий кадр, всего кадров)

    def __init__(self, detector: VideoDetector, video_path: str, save_dir: str, display_updates: bool = False):
        super().__init__()
        self.detector  = detector
        self.video_path = video_path
        self.save_dir  = save_dir
        self.display_updates = display_updates
        self._paused   = False
        self._stop     = False
        self._seek_to  = None  # номер кадра для перемотки
        self._tracks = []
        self._next_track_id = 1

    def pause(self):  self._paused = True
    def resume(self): self._paused = False
    def stop(self):   self._stop   = True

    def seek(self, frame_no: int):
        self._seek_to = frame_no

    def run(self):
        logger.info("FrameWorker started for %s", self.video_path)
        cap = cv2.VideoCapture(self.video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(os.path.join(self.save_dir, "people"), exist_ok=True)
        os.makedirs(os.path.join(self.save_dir, "cars"), exist_ok=True)

        frame_count = 0
        while cap.isOpened() and not self._stop:
            # Перемотка
            if self._seek_to is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, self._seek_to)
                self._seek_to = None

            if self._paused:
                time.sleep(0.05)
                continue

            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            frame_no = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            self.progress.emit(frame_no, total)

            try:
                # Детекция
                annotated, detections = self.detector.process_frame(frame)

                # Сохраняем только уникальные объекты, уже прошедшие фильтры.
                if detections:
                    self._save_individual_objects(frame, detections, frame_no, fps)

                if self.display_updates:
                    self.frame_ready.emit(annotated, detections)
            except Exception:
                logger.exception("Frame processing failed at frame %s", frame_no)

        cap.release()
        logger.info("FrameWorker finished, processed %s frames", frame_count)
        self.finished.emit()

    def _save_individual_objects(self, frame: np.ndarray, detections: list, frame_no: int, fps: float):
        """Сохраняет один crop на объект за весь ролик."""
        for det in detections:
            track = self._match_existing_track(det)
            if track is None:
                track = {
                    "id": self._next_track_id,
                    "bbox": (det.x1, det.y1, det.x2, det.y2),
                    "signature": self._detection_signature(det),
                    "last_frame": frame_no,
                }
                self._next_track_id += 1
                self._tracks.append(track)
                self._save_object_crop(frame, det, frame_no, fps, track["id"])
            else:
                track["bbox"] = (det.x1, det.y1, det.x2, det.y2)
                track["last_frame"] = frame_no

    def _save_object_crop(self, frame: np.ndarray, det: Detection, frame_no: int, fps: float, track_id: int):
        """Сохраняет crop одного объекта."""
        x1 = max(0, det.x1)
        y1 = max(0, det.y1)
        x2 = min(frame.shape[1], det.x2)
        y2 = min(frame.shape[0], det.y2)
        obj_crop = frame[y1:y2, x1:x2].copy()
        if obj_crop.size == 0:
            return

        if det.type == "человек":
            folder = os.path.join(self.save_dir, "people")
        elif det.type in ("легковая", "грузовик", "автобус", "мотоцикл"):
            folder = os.path.join(self.save_dir, "cars")
        else:
            return

        os.makedirs(folder, exist_ok=True)

        parts = [det.type]
        if det.car_color:
            parts.append(det.car_color)
        if det.clothing_top:
            parts.append(f"top_{det.clothing_top}")
        if det.clothing_bottom:
            parts.append(f"bot_{det.clothing_bottom}")
        if det.headwear_color:
            parts.append(f"head_{det.headwear_color}")
        if det.shoes_color:
            parts.append(f"shoes_{det.shoes_color}")

        obj_name = "_".join(parts).replace(" ", "_")
        timestamp_text = self._format_video_timestamp(frame_no, fps)
        fname = os.path.join(folder, f"obj{track_id:04d}_{timestamp_text.replace(':', '-').replace('.', '_')}_{obj_name}.jpg")
        cv2.imwrite(fname, obj_crop)

    def _match_existing_track(self, det: Detection):
        bbox = (det.x1, det.y1, det.x2, det.y2)

        best_track = None
        best_iou = 0.0
        for track in self._tracks:
            if track["signature"] != self._detection_signature(det):
                continue
            iou = self._bbox_iou(track["bbox"], bbox)
            if iou > best_iou:
                best_iou = iou
                best_track = track
            elif self._boxes_likely_same_object(track["bbox"], bbox):
                return track

        if best_iou >= 0.35:
            return best_track
        return None

    def _detection_signature(self, det: Detection):
        return (
            det.type,
        )

    def _boxes_likely_same_object(self, box_a, box_b) -> bool:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        aw = max(1, ax2 - ax1)
        ah = max(1, ay2 - ay1)
        bw = max(1, bx2 - bx1)
        bh = max(1, by2 - by1)

        acx = ax1 + aw / 2
        acy = ay1 + ah / 2
        bcx = bx1 + bw / 2
        bcy = by1 + bh / 2

        dx = abs(acx - bcx)
        dy = abs(acy - bcy)
        max_w = max(aw, bw)
        max_h = max(ah, bh)

        similar_size = 0.55 <= (aw / bw) <= 1.8 and 0.55 <= (ah / bh) <= 1.8
        close_centers = dx <= max_w * 0.45 and dy <= max_h * 0.45
        return similar_size and close_centers

    def _bbox_iou(self, box_a, box_b) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        if inter_area == 0:
            return 0.0

        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        denom = area_a + area_b - inter_area
        if denom <= 0:
            return 0.0
        return inter_area / denom

    def _format_video_timestamp(self, frame_no: int, fps: float) -> str:
        seconds = max(0.0, (frame_no - 1) / max(fps, 1e-6))
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int(round((seconds - int(seconds)) * 1000))
        if millis == 1000:
            secs += 1
            millis = 0
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"

class VideoWidget(QWidget):
    """
    Виджет: видео + управление + рисование ROI.
    """

    def __init__(self, detector: VideoDetector, save_dir: str = "results"):
        super().__init__()
        self.detector  = detector
        self.save_dir  = save_dir
        self.worker    = None
        self._video_path = None
        self._total_frames = 0
        self._slider_moving = False

        # Состояние рисования ROI
        self._roi_active = False
        self._roi_press  = None

        self._clear_saved_images()
        self._build_ui()

    # ------------------------------------------------------------------ #
    #  UI                                                                  #
    # ------------------------------------------------------------------ #

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # Экран
        self.screen = QLabel("Откройте видеофайл →  Файл → Открыть видео")
        self.screen.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.screen.setMinimumSize(640, 480)
        self.screen.setStyleSheet("background:#111; color:#aaa; font-size:14px;")
        self.screen.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.screen.setMouseTracking(True)
        self.screen.mousePressEvent   = self._mouse_press
        self.screen.mouseMoveEvent    = self._mouse_move
        self.screen.mouseReleaseEvent = self._mouse_release
        layout.addWidget(self.screen)

        # Прогресс-бар
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.sliderPressed.connect(lambda: setattr(self, '_slider_moving', True))
        self.slider.sliderReleased.connect(self._on_seek)
        layout.addWidget(self.slider)

        # Кнопки
        btn_row = QHBoxLayout()

        self.btn_open  = QPushButton("📂 Открыть видео")
        self.btn_play  = QPushButton("▶ Обработать")
        self.btn_pause = QPushButton("⏸ Пауза")
        self.btn_stop  = QPushButton("⏹ Стоп")
        self.btn_roi   = QPushButton("🔲 Рисовать зону (ROI)")
        self.btn_clrroi= QPushButton("✖ Сбросить зону")

        self.btn_play.setEnabled(False)
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)

        self.btn_open.clicked.connect(self.open_file)
        self.btn_play.clicked.connect(self.play)
        self.btn_pause.clicked.connect(self.pause)
        self.btn_stop.clicked.connect(self.stop)
        self.btn_roi.clicked.connect(self._enable_roi_draw)
        self.btn_clrroi.clicked.connect(self._clear_roi)

        for btn in (self.btn_open, self.btn_play, self.btn_pause,
                    self.btn_stop, self.btn_roi, self.btn_clrroi):
            btn_row.addWidget(btn)

        layout.addLayout(btn_row)

        # Статус
        self.status_label = QLabel("Готов")
        self.status_label.setStyleSheet("color:#888; font-size:11px; padding:2px 4px;")
        layout.addWidget(self.status_label)

    # ------------------------------------------------------------------ #
    #  Управление воспроизведением                                        #
    # ------------------------------------------------------------------ #

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть видео", "",
            "Видео (*.mp4 *.avi *.mov *.mkv *.wmv *.flv);;Все файлы (*)"
        )
        if path:
            self._video_path = path
            self.btn_play.setEnabled(True)
            self.status_label.setText(f"Файл: {os.path.basename(path)}")
            cap = cv2.VideoCapture(path)
            self._total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self._video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
            self._video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
            ok, frame = cap.read()
            cap.release()
            if ok:
                self._on_frame(frame, [])

    def play(self):
        if not self._video_path:
            return
        self.stop()
        self.worker = FrameWorker(
            self.detector,
            self._video_path,
            self.save_dir,
            display_updates=False,
        )
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.finished.connect(self._on_finished)
        self.worker.progress.connect(self._on_progress)
        self.worker.start()
        self.btn_play.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.btn_stop.setEnabled(True)
        self.status_label.setText("Обработка видео...")

    def pause(self):
        if self.worker:
            if self.worker._paused:
                self.worker.resume()
                self.btn_pause.setText("⏸ Пауза")
                self.status_label.setText("Обработка видео...")
            else:
                self.worker.pause()
                self.btn_pause.setText("▶ Продолжить обработку")
                self.status_label.setText("Пауза")

    def stop(self):
        if self.worker:
            self.worker.stop()
            self.worker.wait(2000)
            self.worker = None
        self.btn_play.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.btn_pause.setText("⏸ Пауза")
        self.status_label.setText("Остановлено")

    # ------------------------------------------------------------------ #
    #  Слоты воркера                                                       #
    # ------------------------------------------------------------------ #

    def _on_frame(self, frame: np.ndarray, detections: list):
        self._video_h, self._video_w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pix  = QPixmap.fromImage(qimg).scaled(
            self.screen.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.screen.setPixmap(pix)

    def _on_progress(self, current: int, total: int):
        if total > 0 and not self._slider_moving:
            self.slider.setValue(int(current / total * 1000))
        saved = self._count_saved_images()
        self.status_label.setText(
            f"Обработка: кадр {current}/{total}  |  Сохранено объектов: {saved}  →  {self.save_dir}"
        )

    def _on_finished(self):
        self.status_label.setText("Готово ✓")
        self.btn_play.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)

    def _on_seek(self):
        self._slider_moving = False
        if self.worker and self._total_frames > 0:
            frame_no = int(self.slider.value() / 1000 * self._total_frames)
            self.worker.seek(frame_no)

    # ------------------------------------------------------------------ #
    #  ROI — рисование мышью                                              #
    # ------------------------------------------------------------------ #

    def _enable_roi_draw(self):
        self._roi_active = True
        self.screen.setCursor(Qt.CursorShape.CrossCursor)
        self.status_label.setText("Нарисуйте зону: зажмите левую кнопку мыши на видео")

    def _clear_roi(self):
        self.detector.clear_roi()
        self._roi_active = False
        self.screen.setCursor(Qt.CursorShape.ArrowCursor)
        self.status_label.setText("Зона сброшена — анализируется всё видео")

    def _screen_to_video(self, sx: int, sy: int):
        """Переводит координаты виджета в координаты видео."""
        pix = self.screen.pixmap()
        if pix is None:
            return None
        pw, ph = pix.width(), pix.height()
        sw, sh = self.screen.width(), self.screen.height()
        ox = (sw - pw) // 2
        oy = (sh - ph) // 2
        # масштаб
        # Нужен оригинальный размер видео — храним при открытии
        vw = getattr(self, '_video_w', pw)
        vh = getattr(self, '_video_h', ph)
        if pw == 0 or ph == 0:
            return None
        if not (ox <= sx < ox + pw and oy <= sy < oy + ph):
            return None
        vx = int((sx - ox) / pw * vw)
        vy = int((sy - oy) / ph * vh)
        return min(max(0, vx), max(0, vw - 1)), min(max(0, vy), max(0, vh - 1))

    def _mouse_press(self, e: QMouseEvent):
        if self._roi_active and e.button() == Qt.MouseButton.LeftButton:
            pos = self._screen_to_video(e.position().x(), e.position().y())
            if pos is None:
                return
            vx, vy = pos
            self._roi_press = (vx, vy)
            self.detector.start_roi(vx, vy)

    def _mouse_move(self, e: QMouseEvent):
        if self._roi_active and self._roi_press:
            pos = self._screen_to_video(e.position().x(), e.position().y())
            if pos is None:
                return
            vx, vy = pos
            self.detector.update_roi(vx, vy)

    def _mouse_release(self, e: QMouseEvent):
        if self._roi_active and e.button() == Qt.MouseButton.LeftButton:
            pos = self._screen_to_video(e.position().x(), e.position().y())
            if pos is None:
                self._roi_press = None
                self._roi_active = False
                self.detector.clear_roi()
                self.screen.setCursor(Qt.CursorShape.ArrowCursor)
                self.status_label.setText("Зона не задана: отпустите кнопку над изображением")
                return
            vx, vy = pos
            self.detector.end_roi(vx, vy)
            self._roi_press  = None
            self._roi_active = False
            self.screen.setCursor(Qt.CursorShape.ArrowCursor)
            roi = self.detector.roi
            self.status_label.setText(
                f"Зона задана: {roi}  |  Детекция только внутри зоны"
            )

    def _count_saved_images(self) -> int:
        if not os.path.exists(self.save_dir):
            return 0
        count = 0
        for _, _, files in os.walk(self.save_dir):
            count += sum(1 for name in files if name.lower().endswith((".jpg", ".jpeg", ".png")))
        return count

    def _clear_saved_images(self):
        if not os.path.exists(self.save_dir):
            return
        for root, _, files in os.walk(self.save_dir):
            for name in files:
                if name.lower().endswith((".jpg", ".jpeg", ".png")):
                    path = os.path.join(root, name)
                    try:
                        os.remove(path)
                    except OSError:
                        logger.exception("Failed to remove saved image %s", path)
