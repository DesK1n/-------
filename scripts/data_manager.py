# -*- coding: utf-8 -*-
"""Клас для керування набором даних VisDrone та підготовки його до навчання.
Дотримується вимог ООП та правил кодування репозиторію.
"""
import os
import shutil
import zipfile
from typing import Any

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from config import (
    MODELS_DIR,
    OUTPUT_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    VISDRONE_ROOT,
)


class DatasetManager:
    """Клас для підготовки та конвертації локального набору даних VisDrone."""

    def __init__(self, root_dir: str = VISDRONE_ROOT) -> None:
        """Ініціалізує менеджер датасету.

        Args:
            root_dir: Шлях до робочої папки датасету VisDrone у проєкті.
        """
        self.root_dir = root_dir
        self.raw_dir = RAW_DIR
        self.demo_video_path = os.path.join(self.raw_dir, "demo_uav.mp4")

        # Створення необхідних каталогів
        os.makedirs(self.root_dir, exist_ok=True)
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        os.makedirs(MODELS_DIR, exist_ok=True)
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    def generate_mock_video(self) -> None:
        """Створює просте синтетичне відео для тестування (без завантаження з інтернету)."""
        if os.path.exists(self.demo_video_path):
            print(f"[INFO] Mock video already exists: {self.demo_video_path}")
            return

        print("[INFO] Creating mock drone video...")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(self.demo_video_path, fourcc, 25.0, (640, 480))
        for i in range(150):
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            # Симулюємо рух об'єктів (червоне та зелене кола)
            cv2.circle(frame, (100 + i * 3, 240), 15, (0, 0, 255), -1)
            cv2.rectangle(
                frame, (500 - i * 2, 120), (530 - i * 2, 150), (0, 255, 0), -1
            )
            # Додаємо сітку для орієнтиру БПЛА
            cv2.line(frame, (0, 0), (640, 480), (50, 50, 50), 1)
            out.write(frame)
        out.release()
        print(f"[SUCCESS] Synthetic video saved to {self.demo_video_path}")

    def prepare_visdrone_dataset(self, source_dir: str = "I:/DC++") -> None:
        """Підготовка та конвертація VisDrone з локальної директорії.

        Args:
            source_dir: Шлях до папки з завантаженими архівами чи розпакованими папками.

        Raises:
            FileNotFoundError: Якщо джерело даних не знайдено і немає локальної копії.
        """
        os.makedirs(self.root_dir, exist_ok=True)

        # Створення структури папок для YOLO
        for split in ["train", "val", "test"]:
            os.makedirs(os.path.join(self.root_dir, "images", split), exist_ok=True)
            os.makedirs(os.path.join(self.root_dir, "labels", split), exist_ok=True)

        splits_files = {
            "train": "VisDrone2019-DET-train.zip",
            "val": "VisDrone2019-DET-val.zip",
            "test": "VisDrone2019-DET-test-dev.zip",
        }

        # Також перевіряємо альтернативні назви архівів
        alt_splits_files = {
            "train": "VisDrone2019-DET-train",
            "val": "VisDrone2019-DET-val",
            "test": "VisDrone2019-DET-test-dev",
        }

        for split, zip_name in splits_files.items():
            zip_path = os.path.join(source_dir, zip_name)
            folder_name = alt_splits_files[split]
            extracted_folder_path = os.path.join(source_dir, folder_name)

            extract_dir = os.path.join(self.raw_dir, f"VisDrone_{split}_extracted")

            # 1. Перевіряємо, чи вже є розпакована папка в raw_dir
            if os.path.exists(extract_dir):
                print(f"[INFO] Extracted directory {extract_dir} already exists.")
                self._process_split(extract_dir, split)
                continue

            # 2. Якщо є розпакована папка в source_dir, копіюємо її
            if os.path.exists(extracted_folder_path):
                print(
                    f"[INFO] Found already extracted directory at {extracted_folder_path}. Copying..."
                )
                shutil.copytree(extracted_folder_path, extract_dir, dirs_exist_ok=True)
                self._process_split(extract_dir, split)
                continue

            # 3. Якщо є zip-архів у source_dir, розпаковуємо його
            if os.path.exists(zip_path):
                print(f"[INFO] Extracting {zip_path} to {extract_dir}...")
                try:
                    with zipfile.ZipFile(zip_path, "r") as zip_ref:
                        zip_ref.extractall(extract_dir)
                    print(f"[SUCCESS] Extracted to {extract_dir}")
                    self._process_split(extract_dir, split)
                except Exception as e:
                    print(f"[ERROR] Failed to extract {zip_path}: {e}")
                continue

            # 4. Якщо нічого не знайдено
            print(
                f"[WARNING] Source for '{split}' split not found in '{source_dir}'. "
                f"Searching inside '{self.raw_dir}'..."
            )

            # Перевіряємо, чи раптом папка вже лежить безпосередньо в raw_dir
            fallback_dir = os.path.join(self.raw_dir, folder_name)
            if os.path.exists(fallback_dir):
                print(f"[INFO] Found fallback folder at {fallback_dir}")
                self._process_split(fallback_dir, split)
            else:
                print(
                    f"[ERROR] Could not find dataset files for '{split}'. "
                    f"Expected zip at '{zip_path}' or folder at '{extracted_folder_path}'."
                )

        # Створення yaml конфігурації
        self.generate_yaml()

    def generate_yaml(self) -> None:
        """Створює конфігураційний YAML-файл для тренування YOLO."""
        yaml_path = os.path.join(self.root_dir, "data.yaml")
        yaml_content = f"""path: {self.root_dir.replace('\\', '/')}
train: images/train
val: images/val
test: images/val  # Використовуємо val для швидкого тестування після навчання

nc: 10
names:
  0: pedestrian
  1: people
  2: bicycle
  3: car
  4: van
  5: truck
  6: tricycle
  7: awning-tricycle
  8: bus
  9: motor
"""
        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write(yaml_content)
        print(f"[SUCCESS] Created dataset config: {yaml_path}")

    def _process_split(self, extract_dir: str, split: str) -> None:
        """Переносить зображення та конвертує анотації для вказаного спліту.

        Args:
            extract_dir: Шлях до розпакованого архіву.
            split: Назва спліту ('train', 'val' або 'test').
        """
        # Шукаємо підкаталог, який зазвичай з'являється після розпакування
        subdirs = [
            d
            for d in os.listdir(extract_dir)
            if os.path.isdir(os.path.join(extract_dir, d))
        ]
        source_dir = os.path.join(extract_dir, subdirs[0]) if subdirs else extract_dir

        images_src = os.path.join(source_dir, "images")
        annotations_src = os.path.join(source_dir, "annotations")

        if not os.path.exists(images_src):
            print(
                f"[WARNING] Images directory not found in {source_dir}. Skipping folder relocation."
            )
            return

        # Перенесення зображень
        print(f"[INFO] Copying images for split '{split}'...")
        image_files = [
            f
            for f in os.listdir(images_src)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        for f in tqdm(image_files, desc=f"Moving {split} images"):
            src = os.path.join(images_src, f)
            dest = os.path.join(self.root_dir, "images", split, f)
            if not os.path.exists(dest):
                shutil.copy2(src, dest)

        # Конвертація анотацій
        if os.path.exists(annotations_src):
            print(f"[INFO] Converting annotations for split '{split}'...")
            anno_files = [
                f for f in os.listdir(annotations_src) if f.lower().endswith(".txt")
            ]

            for f in tqdm(anno_files, desc=f"Converting {split} labels"):
                img_name = f.replace(".txt", ".jpg")
                img_path = os.path.join(self.root_dir, "images", split, img_name)

                # Зчитуємо розміри для нормалізації
                if os.path.exists(img_path):
                    with Image.open(img_path) as img:
                        w, h = img.size
                else:
                    w, h = 1920, 1080

                src_anno_path = os.path.join(annotations_src, f)
                dest_anno_path = os.path.join(self.root_dir, "labels", split, f)

                self._convert_single_annotation(src_anno_path, dest_anno_path, w, h)
        else:
            print(
                f"[INFO] Annotations folder not found for split '{split}' (можливо, це тестова вибірка без GT)."
            )

    def _convert_single_annotation(
        self, src: str, dest: str, img_w: int, img_h: int
    ) -> None:
        """Конвертує один файл анотації з VisDrone до YOLO формату.

        Формат VisDrone:
        bbox_left, bbox_top, bbox_width, bbox_height, score, object_category, truncation, occlusion

        Формат YOLO:
        class_id x_center y_center width height (все нормалізовано)
        """
        converted_lines = []
        with open(src, "r") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 6:
                    continue

                try:
                    box_l = float(parts[0])
                    box_t = float(parts[1])
                    box_w = float(parts[2])
                    box_h = float(parts[3])
                    cat = int(parts[5])
                except ValueError:
                    continue

                # Класи 0 (ignored regions) та 11 (others) ігноруються в YOLO VisDrone
                if cat == 0 or cat == 11:
                    continue

                # Відображення VisDrone класів (1-10) на YOLO індекси (0-9)
                yolo_class = cat - 1

                # Перетворення координат в нормалізовані YOLO [0.0, 1.0]
                cx, cy, nw, nh = self._convert_box(
                    box_l, box_t, box_w, box_h, img_w, img_h
                )

                converted_lines.append(
                    f"{yolo_class} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
                )

        with open(dest, "w") as f:
            f.write("\n".join(converted_lines) + "\n")

    @staticmethod
    def _convert_box(
        box_l: float, box_t: float, box_w: float, box_h: float, img_w: int, img_h: int
    ) -> tuple[float, float, float, float]:
        """Конвертує координати боксу у формат YOLO [0.0, 1.0].

        Args:
            box_l: Лівий край.
            box_t: Верхній край.
            box_w: Ширина боксу.
            box_h: Висота боксу.
            img_w: Ширина зображення.
            img_h: Висота зображення.

        Returns:
            Кортеж (x_center, y_center, width, height) нормалізованих значень.
        """
        cx = box_l + box_w / 2.0
        cy = box_t + box_h / 2.0

        ncx = cx / img_w
        ncy = cy / img_h
        nw = box_w / img_w
        nh = box_h / img_h

        ncx = min(max(ncx, 0.0), 1.0)
        ncy = min(max(ncy, 0.0), 1.0)
        nw = min(max(nw, 0.0), 1.0)
        nh = min(max(nh, 0.0), 1.0)

        return ncx, ncy, nw, nh
