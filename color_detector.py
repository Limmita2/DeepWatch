"""
Определение доминирующего цвета объекта в кадре (HSV-анализ)
"""

import cv2
import numpy as np

# Диапазоны цветов в HSV
COLOR_RANGES = {
    "красный":   [((0,   70,  50), (10,  255, 255)),
                  ((170, 70,  50), (180, 255, 255))],
    "оранжевый": [((11,  70,  50), (25,  255, 255))],
    "жёлтый":    [((26,  70,  50), (34,  255, 255))],
    "зелёный":   [((35,  40,  40), (85,  255, 255))],
    "голубой":   [((86,  40,  40), (102, 255, 255))],
    "синий":     [((103, 50,  50), (130, 255, 255))],
    "фиолетовый":[((131, 40,  40), (155, 255, 255))],
    "белый":     [((0,   0,   200),(180, 30,  255))],
    "серый":     [((0,   0,   80), (180, 30,  199))],
    "чёрный":    [((0,   0,   0),  (180, 255, 79))],
}

ALL_COLORS = list(COLOR_RANGES.keys())


def _extract_region(image_bgr: np.ndarray, region: str) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    if h < 10 or w < 10:
        return image_bgr[:0, :0]

    x1 = int(w * 0.2)
    x2 = int(w * 0.8)

    if region == "top":
        return image_bgr[int(h * 0.2):int(h * 0.55), x1:x2]
    if region == "bottom":
        return image_bgr[int(h * 0.55):int(h * 0.95), x1:x2]
    if region == "headwear":
        return image_bgr[:max(1, int(h * 0.18)), int(w * 0.25):int(w * 0.75)]
    if region == "shoes":
        return image_bgr[max(0, int(h * 0.88)):, int(w * 0.15):int(w * 0.85)]
    if region == "car":
        y1, y2 = int(h * 0.15), int(h * 0.75)
        return image_bgr[y1:y2, int(w * 0.1):int(w * 0.9)]
    return image_bgr


def color_scores(image_bgr: np.ndarray, region: str = "full") -> dict[str, float]:
    """Возвращает долю пикселей по каждому цвету в диапазоне 0..1."""
    crop = _extract_region(image_bgr, region)
    if crop.size == 0:
        return {}

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    if region != "car":
        # Убираем часть кожи и малонасыщенный фон, чтобы одежда не тонула в фоне bbox.
        skin_mask = cv2.inRange(hsv, np.array((0, 20, 60)), np.array((25, 180, 255)))
        bg_mask = cv2.inRange(hsv, np.array((0, 0, 0)), np.array((180, 25, 40)))
        valid_mask = cv2.bitwise_not(cv2.bitwise_or(skin_mask, bg_mask))
    else:
        valid_mask = np.full(hsv.shape[:2], 255, dtype=np.uint8)

    valid_pixels = int(np.sum(valid_mask > 0))
    if valid_pixels <= 0:
        return {}

    scores = {}

    # Нейтральные цвета отделяем по низкой насыщенности и яркости,
    # чтобы белая одежда не падала в "чёрный" из-за теней внутри bbox.
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    neutral_mask = cv2.bitwise_and(
        cv2.inRange(sat, 0, 45),
        valid_mask,
    )
    white_mask = cv2.bitwise_and(cv2.inRange(val, 185, 255), neutral_mask)
    gray_mask = cv2.bitwise_and(cv2.inRange(val, 75, 184), neutral_mask)
    black_mask = cv2.bitwise_and(cv2.inRange(val, 0, 74), neutral_mask)

    for color_name, ranges in COLOR_RANGES.items():
        if color_name == "белый":
            mask = white_mask
        elif color_name == "серый":
            mask = gray_mask
        elif color_name == "чёрный":
            mask = black_mask
        else:
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for (lo, hi) in ranges:
                mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
            # Цветные диапазоны не должны забирать нейтральные пиксели.
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(neutral_mask))
            mask = cv2.bitwise_and(mask, valid_mask)
        scores[color_name] = float(np.sum(mask > 0)) / valid_pixels

    if region in {"top", "bottom", "headwear", "shoes"}:
        bright_neutral = float(np.sum(white_mask > 0)) / valid_pixels
        mid_neutral = float(np.sum(gray_mask > 0)) / valid_pixels
        dark_neutral = float(np.sum(black_mask > 0)) / valid_pixels

        # Для одежды светлые нейтральные цвета должны выигрывать у теней внутри bbox.
        if bright_neutral >= 0.12:
            scores["белый"] *= 1.35
            scores["чёрный"] *= 0.72
        if mid_neutral >= 0.14:
            scores["серый"] *= 1.18
        if bright_neutral >= 0.08 and dark_neutral <= bright_neutral * 1.15:
            scores["белый"] *= 1.15
            scores["чёрный"] *= 0.82

    return scores


def matches_selected_colors(
    image_bgr: np.ndarray,
    selected_colors: list[str],
    region: str = "full",
    min_ratio: float = 0.03,
) -> bool:
    """Проверяет, что выбранный цвет действительно заметен в нужной зоне."""
    if not selected_colors:
        return True

    scores = color_scores(image_bgr, region)
    if not scores:
        return False

    best_ratio = max(scores.values(), default=0.0)
    if best_ratio < min_ratio:
        return False

    selected_best = max((scores.get(color, 0.0) for color in selected_colors), default=0.0)
    if selected_best >= min_ratio:
        return True

    # Разрешаем близкое совпадение только если выбранный цвет почти доминирует.
    if best_ratio > 0 and selected_best >= best_ratio * 0.82 and selected_best >= min_ratio * 0.7:
        return True

    for color in selected_colors:
        ratio = scores.get(color, 0.0)
        if ratio >= min_ratio:
            return True
    return False


def detect_color(image_bgr: np.ndarray, region: str = "full") -> str:
    """
    Определяет доминирующий цвет в регионе изображения.

    region:
        "full"  — всё изображение
        "top"   — верхняя половина (одежда сверху / кузов машины)
        "bottom"— нижняя половина (одежда снизу)
        "headwear" — верхняя часть головы / капюшона
        "shoes" — нижняя часть с обувью
        "car"   — центральная полоса (кузов авто)
    """
    crop = _extract_region(image_bgr, region)
    if crop.size == 0:
        return "неизвестно"

    scores = color_scores(image_bgr, region)
    if not scores:
        return "неизвестно"
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_color, best_ratio = ranked[0]
    if best_ratio < 0.08:
        return "неизвестно"
    second_ratio = ranked[1][1] if len(ranked) > 1 else 0.0
    if best_ratio - second_ratio < 0.025:
        return "неизвестно"
    if best_color == "чёрный" and best_ratio < 0.16:
        return "неизвестно"
    return best_color
