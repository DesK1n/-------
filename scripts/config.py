# -*- coding: utf-8 -*-
"""Конфігураційні шляхи та глобальні константи для проєкту «Трекінг об'єктів з БПЛА».
"""
import os

# === Шляхи до папок ===
BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR: str = os.path.join(BASE_DIR, "data")
RAW_DIR: str = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR: str = os.path.join(DATA_DIR, "processed")
MODELS_DIR: str = os.path.join(BASE_DIR, "models")
OUTPUT_DIR: str = os.path.join(BASE_DIR, "output")
VISDRONE_ROOT: str = os.path.join(RAW_DIR, "VisDrone")

# === Константи відображення трекінгу ===
COLORS: list[tuple[int, int, int]] = [
    (255, 0, 0),      # 0: pedestrian (синій)
    (255, 127, 0),    # 1: people (помаранчевий)
    (0, 255, 0),      # 2: bicycle (зелений)
    (0, 0, 255),      # 3: car (червоний)
    (0, 255, 255),    # 4: van (жовтий)
    (255, 0, 255),    # 5: truck (рожевий)
    (127, 0, 255),    # 6: tricycle (фіолетовий)
    (0, 127, 255),    # 7: awning-tricycle (блакитний)
    (127, 127, 127),  # 8: bus (сірий)
    (0, 100, 0)       # 9: motor (темно-зелений)
]

CLASS_NAMES: list[str] = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor"
]
