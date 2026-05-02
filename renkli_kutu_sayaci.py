#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kurulum - Raspberry Pi OS:
    sudo apt update
    sudo apt install -y python3-opencv python3-numpy python3-picamera2

USB kamera veya masaustu test icin alternatif:
    python3 -m pip install opencv-python numpy

Calistirma:
    python3 renkli_kutu_sayaci.py

Cikis:
    q veya ESC
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np


# Kamera ve performans ayarlari.
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FRAME_FPS = 30

# Kutular referans goruntudeki gibi ust kisimdaysa bu oran performansi ve
# yanlis pozitifleri iyilestirir. Tum goruntuyu taramak icin 1.0 yapin.
TOP_ROI_RATIO = 0.60

# Kucuk kutulari kacirmamak icin dusuk tutuldu. Kameraya/mesafeye gore ayarlayin.
MIN_BOX_AREA = 80
MIN_BOX_WIDTH = 5
MIN_BOX_HEIGHT = 5
MAX_BOX_AREA_RATIO = 0.18

# Dikdortgen kontrolu.
MIN_ASPECT_RATIO = 0.18
MAX_ASPECT_RATIO = 8.0
MIN_RECT_EXTENT = 0.45
MIN_SOLIDITY = 0.70

# Mask temizligi. Kernel buyurse yan yana kutular birbirine yapisabilir.
GAUSSIAN_KERNEL = (3, 3)
MORPH_KERNEL = np.ones((3, 3), np.uint8)

# Bir kutunun birden fazla renkten yakalanmasini engellemek icin NMS esikleri.
NMS_IOU_THRESHOLD = 0.35
NMS_INTERSECTION_THRESHOLD = 0.60


# OpenCV HSV araligi: H 0-179, S 0-255, V 0-255
# Baslangic degerleridir; en alttaki kalibrasyon notlarina gore ortaminiza
# uyarlayin.
COLOR_RANGES: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {
    "Kirmizi": [
        (np.array([0, 70, 45]), np.array([10, 255, 255])),
        (np.array([170, 70, 45]), np.array([179, 255, 255])),
    ],
    "Yesil": [
        (np.array([35, 45, 45]), np.array([88, 255, 255])),
    ],
    "Mavi": [
        (np.array([90, 50, 45]), np.array([135, 255, 255])),
    ],
    "Beyaz": [
        (np.array([0, 0, 170]), np.array([179, 60, 255])),
    ],
    "Siyah": [
        (np.array([0, 0, 0]), np.array([179, 120, 65])),
    ],
}

COUNTED_COLORS = ("Kirmizi", "Yesil", "Mavi", "Beyaz", "Siyah")

DRAW_COLORS_BGR = {
    "Kirmizi": (0, 0, 255),
    "Yesil": (0, 200, 0),
    "Mavi": (255, 80, 0),
    "Beyaz": (245, 245, 245),
    "Siyah": (70, 70, 70),
    "Bilinmeyen": (0, 220, 255),
}


@dataclass
class CameraSource:
    kind: str
    handle: object
    picamera_error: Optional[str] = None


@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]
    color: str
    mean_hsv: Tuple[int, int, int]
    area: float


def open_camera() -> CameraSource:
    """Picamera2 varsa onu, yoksa USB kamera icin VideoCapture(0) kullanir."""
    picamera_error = None

    try:
        from picamera2 import Picamera2  # type: ignore

        picam2 = Picamera2()
        config = picam2.create_preview_configuration(
            main={"size": (FRAME_WIDTH, FRAME_HEIGHT), "format": "RGB888"},
            controls={"FrameRate": FRAME_FPS},
        )
        picam2.configure(config)
        picam2.start()
        time.sleep(0.35)
        print("Kamera: Picamera2 kullaniliyor.")
        return CameraSource(kind="picamera2", handle=picam2)
    except Exception as exc:  # Picamera2 olmayan sistemlerde normaldir.
        picamera_error = str(exc)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FRAME_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    if not cap.isOpened():
        raise RuntimeError(
            "Kamera acilamadi. Picamera2 hatasi: "
            f"{picamera_error or 'yok'}. USB kamera icin /dev/video0 ve kamera "
            "izinlerini kontrol edin."
        )

    print("Kamera: cv2.VideoCapture(0) kullaniliyor.")
    return CameraSource(kind="opencv", handle=cap, picamera_error=picamera_error)


def release_camera(camera: CameraSource) -> None:
    if camera.kind == "picamera2":
        camera.handle.stop()
    else:
        camera.handle.release()


def get_frame(camera: CameraSource) -> Optional[np.ndarray]:
    """Kameradan BGR formatinda tek kare alir."""
    if camera.kind == "picamera2":
        frame_rgb = camera.handle.capture_array()
        if frame_rgb is None:
            return None
        if frame_rgb.ndim == 3 and frame_rgb.shape[2] == 4:
            return cv2.cvtColor(frame_rgb, cv2.COLOR_RGBA2BGR)
        return cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

    ok, frame = camera.handle.read()
    if not ok or frame is None:
        return None
    return frame


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Maske uzerinde blur, open ve close uygular."""
    mask = cv2.GaussianBlur(mask, GAUSSIAN_KERNEL, 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, MORPH_KERNEL, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, MORPH_KERNEL, iterations=1)
    return mask


def apply_top_roi(mask: np.ndarray) -> np.ndarray:
    """Sadece goruntunun ust bolumunu aktif birakir."""
    if TOP_ROI_RATIO >= 1.0:
        return mask

    limited = np.zeros_like(mask)
    y_max = int(mask.shape[0] * TOP_ROI_RATIO)
    limited[:y_max, :] = mask[:y_max, :]
    return limited


def get_color_masks(hsv: np.ndarray) -> Dict[str, np.ndarray]:
    """Tanimli renk araliklari icin temizlenmis HSV maskeleri uretir."""
    masks: Dict[str, np.ndarray] = {}

    for color_name, ranges in COLOR_RANGES.items():
        combined = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in ranges:
            combined = cv2.bitwise_or(combined, cv2.inRange(hsv, lower, upper))

        masks[color_name] = clean_mask(apply_top_roi(combined))

    return masks


def get_generic_foreground_mask(hsv: np.ndarray) -> np.ndarray:
    """
    Tanimli renklerin disindaki parlak/doygun kutulari da bulmak icin genel
    on plan maskesi. Son siniflandirma yine sadece hedef renklere yapilir.
    """
    hue, sat, val = cv2.split(hsv)
    del hue

    saturated = ((sat > 45) & (val > 50)).astype(np.uint8) * 255
    bright_low_sat = ((sat < 85) & (val > 180)).astype(np.uint8) * 255
    foreground = cv2.bitwise_or(saturated, bright_low_sat)
    return clean_mask(apply_top_roi(foreground))


def contour_solidity(contour: np.ndarray) -> float:
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area <= 0:
        return 0.0
    return cv2.contourArea(contour) / hull_area


def is_rectangular_candidate(
    contour: np.ndarray,
    frame_shape: Tuple[int, int, int],
) -> Optional[Tuple[int, int, int, int, float]]:
    """Alan, oran, doluluk ve solidity ile dikdortgene yakin kutulari secer."""
    frame_h, frame_w = frame_shape[:2]
    area = cv2.contourArea(contour)
    if area < MIN_BOX_AREA:
        return None

    max_area = frame_h * frame_w * MAX_BOX_AREA_RATIO
    if area > max_area:
        return None

    x, y, w, h = cv2.boundingRect(contour)
    if w < MIN_BOX_WIDTH or h < MIN_BOX_HEIGHT:
        return None

    aspect = w / float(h)
    if aspect < MIN_ASPECT_RATIO or aspect > MAX_ASPECT_RATIO:
        return None

    bbox_area = float(w * h)
    extent = area / bbox_area if bbox_area else 0.0
    if extent < MIN_RECT_EXTENT:
        return None

    if contour_solidity(contour) < MIN_SOLIDITY:
        return None

    return x, y, w, h, area


def split_bbox_by_projection(
    mask: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> List[Tuple[int, int, int, int]]:
    """
    Ayni maskede yan yana duran kutular ince bosluklarla ayriliyorsa, kontur
    birlesse bile dikey projeksiyon ile parcalamayi dener.
    """
    x, y, w, h = bbox
    roi = mask[y : y + h, x : x + w]
    if roi.size == 0:
        return [bbox]

    min_active_pixels = max(1, int(h * 0.12))
    active_cols = np.count_nonzero(roi, axis=0) >= min_active_pixels

    runs: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for idx, active in enumerate(active_cols):
        if active and start is None:
            start = idx
        elif not active and start is not None:
            runs.append((start, idx - 1))
            start = None
    if start is not None:
        runs.append((start, len(active_cols) - 1))

    boxes: List[Tuple[int, int, int, int]] = []
    for left, right in runs:
        seg_w = right - left + 1
        if seg_w < MIN_BOX_WIDTH:
            continue

        seg_roi = roi[:, left : right + 1]
        active_rows = np.where(np.count_nonzero(seg_roi, axis=1) > 0)[0]
        if active_rows.size == 0:
            continue

        top = int(active_rows[0])
        bottom = int(active_rows[-1])
        seg_h = bottom - top + 1
        if seg_h < MIN_BOX_HEIGHT:
            continue

        boxes.append((x + left, y + top, seg_w, seg_h))

    return boxes if len(boxes) > 1 else [bbox]


def find_box_candidates(mask: np.ndarray, frame_shape: Tuple[int, int, int]) -> List[Tuple[int, int, int, int, float]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: List[Tuple[int, int, int, int, float]] = []

    for contour in contours:
        candidate = is_rectangular_candidate(contour, frame_shape)
        if candidate is None:
            continue

        x, y, w, h, area = candidate
        for sx, sy, sw, sh in split_bbox_by_projection(mask, (x, y, w, h)):
            seg_area = float(np.count_nonzero(mask[sy : sy + sh, sx : sx + sw]))
            if seg_area >= MIN_BOX_AREA:
                candidates.append((sx, sy, sw, sh, seg_area))

    return candidates


def box_area(box: Tuple[int, int, int, int]) -> int:
    return max(0, box[2]) * max(0, box[3])


def intersection_area(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> int:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    return max(0, x2 - x1) * max(0, y2 - y1)


def iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    inter = intersection_area(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / float(union) if union > 0 else 0.0


def is_same_object(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    inter = intersection_area(a, b)
    if inter <= 0:
        return False

    small = float(max(1, min(box_area(a), box_area(b))))
    return iou(a, b) >= NMS_IOU_THRESHOLD or (inter / small) >= NMS_INTERSECTION_THRESHOLD


def merge_box(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = min(ax, bx)
    y1 = min(ay, by)
    x2 = max(ax + aw, bx + bw)
    y2 = max(ay + ah, by + bh)
    return x1, y1, x2 - x1, y2 - y1


def merge_overlapping_candidates(
    candidates: Iterable[Tuple[int, int, int, int, float]]
) -> List[Tuple[int, int, int, int, float]]:
    """Ayni kutuya ait birden fazla aday kutuyu tek kutuda toplar."""
    sorted_candidates = sorted(candidates, key=lambda item: item[4], reverse=True)
    merged: List[Tuple[int, int, int, int, float]] = []

    for x, y, w, h, area in sorted_candidates:
        current_box = (x, y, w, h)
        merged_into_existing = False

        for idx, existing in enumerate(merged):
            existing_box = existing[:4]
            if is_same_object(current_box, existing_box):
                new_box = merge_box(current_box, existing_box)
                merged[idx] = (*new_box, max(area, existing[4]))
                merged_into_existing = True
                break

        if not merged_into_existing:
            merged.append((x, y, w, h, area))

    return merged


def circular_hue_mean(hue_values: np.ndarray) -> int:
    """OpenCV hue degerlerini 0-179 araliginda dairesel ortalar."""
    if hue_values.size == 0:
        return 0

    angles = hue_values.astype(np.float32) * (2.0 * np.pi / 180.0)
    mean_sin = float(np.mean(np.sin(angles)))
    mean_cos = float(np.mean(np.cos(angles)))
    angle = np.arctan2(mean_sin, mean_cos)
    if angle < 0:
        angle += 2.0 * np.pi
    return int(round(angle * 180.0 / (2.0 * np.pi))) % 180


def mean_hsv_in_bbox(hsv: np.ndarray, bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int]:
    x, y, w, h = bbox
    inset_x = max(1, int(w * 0.10)) if w > 8 else 0
    inset_y = max(1, int(h * 0.10)) if h > 8 else 0

    x1 = x + inset_x
    y1 = y + inset_y
    x2 = x + w - inset_x
    y2 = y + h - inset_y
    if x2 <= x1 or y2 <= y1:
        x1, y1, x2, y2 = x, y, x + w, y + h

    roi = hsv[y1:y2, x1:x2]
    if roi.size == 0:
        return 0, 0, 0

    h_mean = circular_hue_mean(roi[:, :, 0].reshape(-1))
    s_mean = int(round(float(np.mean(roi[:, :, 1]))))
    v_mean = int(round(float(np.mean(roi[:, :, 2]))))
    return h_mean, s_mean, v_mean


def hsv_in_range(hsv_value: Tuple[int, int, int], lower: np.ndarray, upper: np.ndarray) -> bool:
    h, s, v = hsv_value
    return (
        int(lower[0]) <= h <= int(upper[0])
        and int(lower[1]) <= s <= int(upper[1])
        and int(lower[2]) <= v <= int(upper[2])
    )


def classify_color(mean_hsv: Tuple[int, int, int]) -> str:
    """
    Ortalama HSV degerinden son rengi belirler. Sadece hedef renkler sayilir;
    digerleri Bilinmeyen olarak isaretlenir.
    """
    h, s, v = mean_hsv

    # Beyaz ve siyah hue'dan bagimsiz oldugu icin once kontrol edilir.
    if s <= 65 and v >= 165:
        return "Beyaz"
    if v <= 70 and s <= 130:
        return "Siyah"

    for color_name in ("Kirmizi", "Yesil", "Mavi"):
        for lower, upper in COLOR_RANGES[color_name]:
            if hsv_in_range((h, s, v), lower, upper):
                return color_name

    return "Bilinmeyen"


def detect_boxes(frame: np.ndarray) -> Tuple[List[Detection], Dict[str, int], int]:
    """
    Kare icindeki kutulari bulur, ortalama HSV ile siniflandirir ve sayar.
    Donus: tespitler, hedef renk sayilari, bilinmeyen sayisi.
    """
    blurred = cv2.GaussianBlur(frame, GAUSSIAN_KERNEL, 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    masks = get_color_masks(hsv)
    known_candidates: List[Tuple[int, int, int, int, float]] = []
    for mask in masks.values():
        known_candidates.extend(find_box_candidates(mask, frame.shape))
    known_candidates = merge_overlapping_candidates(known_candidates)

    # Hedef renk araliklarina girmeyen ama kutu seklinde olan renkli/parlak
    # alanlari Bilinmeyen olarak yakalamak icin genel on plan maskesi.
    generic_candidates = find_box_candidates(get_generic_foreground_mask(hsv), frame.shape)
    filtered_generic: List[Tuple[int, int, int, int, float]] = []
    known_boxes = [candidate[:4] for candidate in known_candidates]

    for generic in generic_candidates:
        generic_box = generic[:4]
        if any(is_same_object(generic_box, known_box) for known_box in known_boxes):
            continue
        filtered_generic.append(generic)

    all_candidates = merge_overlapping_candidates([*known_candidates, *filtered_generic])

    detections: List[Detection] = []
    for x, y, w, h, area in all_candidates:
        mean_hsv = mean_hsv_in_bbox(hsv, (x, y, w, h))
        color = classify_color(mean_hsv)
        detections.append(Detection(bbox=(x, y, w, h), color=color, mean_hsv=mean_hsv, area=area))

    detections.sort(key=lambda det: (det.bbox[1] // 40, det.bbox[0]))

    counts = {color: 0 for color in COUNTED_COLORS}
    unknown_count = 0
    for detection in detections:
        if detection.color in counts:
            counts[detection.color] += 1
        else:
            unknown_count += 1

    return detections, counts, unknown_count


def put_label(
    image: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    color: Tuple[int, int, int],
) -> None:
    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)

    x = max(0, min(x, image.shape[1] - text_w - 4))
    y = max(text_h + 6, y)
    bg1 = (x, y - text_h - baseline - 5)
    bg2 = (x + text_w + 6, y + baseline + 3)
    cv2.rectangle(image, bg1, bg2, (0, 0, 0), -1)
    cv2.rectangle(image, bg1, bg2, color, 1)
    cv2.putText(image, text, (x + 3, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_results(
    frame: np.ndarray,
    detections: List[Detection],
    counts: Dict[str, int],
    unknown_count: int,
) -> np.ndarray:
    """Bounding box, renk adi, sira numarasi ve ozet sayilari cizer."""
    output = frame.copy()
    per_color_index: Dict[str, int] = {}

    for detection in detections:
        x, y, w, h = detection.bbox
        color_name = detection.color
        draw_color = DRAW_COLORS_BGR.get(color_name, DRAW_COLORS_BGR["Bilinmeyen"])

        per_color_index[color_name] = per_color_index.get(color_name, 0) + 1
        label = f"{color_name} #{per_color_index[color_name]}"

        cv2.rectangle(output, (x, y), (x + w, y + h), draw_color, 2)
        put_label(output, label, (x, y - 6), draw_color)

    lines = [f"Toplam Kutu: {len(detections)}"]
    lines.extend(f"{color}: {counts[color]}" for color in COUNTED_COLORS)
    if unknown_count:
        lines.append(f"Bilinmeyen: {unknown_count}")

    panel_w = 190
    panel_h = 22 + len(lines) * 20
    overlay = output.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), (0, 0, 0), -1)
    output = cv2.addWeighted(overlay, 0.62, output, 0.38, 0)

    y = 32
    for line in lines:
        cv2.putText(output, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        y += 20

    return output


def format_console_summary(counts: Dict[str, int], unknown_count: int, total: int) -> str:
    parts = [f"Toplam Kutu: {total}"]
    parts.extend(f"{color}: {counts[color]}" for color in COUNTED_COLORS)
    if unknown_count:
        parts.append(f"Bilinmeyen: {unknown_count}")
    return " | ".join(parts)


def main() -> None:
    camera: Optional[CameraSource] = None
    last_summary = ""
    last_print_time = 0.0

    try:
        camera = open_camera()
        cv2.namedWindow("Renkli Kutu Tespiti", cv2.WINDOW_NORMAL)

        while True:
            frame = get_frame(camera)
            if frame is None:
                print("Kameradan goruntu alinamadi.")
                break

            detections, counts, unknown_count = detect_boxes(frame)
            output = draw_results(frame, detections, counts, unknown_count)

            summary = format_console_summary(counts, unknown_count, len(detections))
            now = time.time()
            if summary != last_summary or (now - last_print_time) > 2.0:
                print(summary)
                last_summary = summary
                last_print_time = now

            cv2.imshow("Renkli Kutu Tespiti", output)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

    except RuntimeError as exc:
        print(f"Hata: {exc}")
    except KeyboardInterrupt:
        print("\nKullanici tarafindan durduruldu.")
    finally:
        if camera is not None:
            release_camera(camera)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


"""
HSV kalibrasyonu:

1. Kamerayi kullanilacak isik kosullarinda sabitleyin.
2. Bir kutuyu goruntunun ust bolgesine koyun.
3. Gecici olarak bu satiri detect_boxes icinde acabilirsiniz:
       print(mean_hsv_in_bbox(hsv, (x, y, w, h)))
   veya OpenCV trackbar'li kucuk bir HSV kalibrasyon araci kullanabilirsiniz.
4. Her renk icin H/S/V ortalamasini okuyun.
5. COLOR_RANGES icindeki lower/upper degerlerini bu ortalamayi kapsayacak
   sekilde genisletin.
6. Kirmizi hue 0/179 sinirindan gectigi icin iki aralik kullanir:
       [0..10] ve [170..179]
7. Beyaz icin S dusuk, V yuksek olmalidir.
8. Siyah icin V dusuk olmalidir. Siyah kutu siyah arka plan uzerindeyse
   sadece HSV ile ayirmak fiziksel olarak zordur; kenar, parlama, cerceve veya
   daha kontrollu aydinlatma gerekebilir.
9. Yan yana kutular birbirine yapisiyorsa MORPH_KERNEL boyutunu buyutmeyin;
   gerekirse MIN_BOX_AREA degerini dusurun ve kamerayi daha net odaklayin.
"""
