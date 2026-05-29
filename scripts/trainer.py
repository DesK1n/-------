# -*- coding: utf-8 -*-
"""Клас для навчання (fine-tuning) та валідації моделей сімейства YOLO.
Дотримується вимог ООП та правил кодування репозиторію.
"""
from datetime import datetime
import os
import shutil
import time
from typing import Any

import yaml
from ultralytics import YOLO, RTDETR

from config import MODELS_DIR, OUTPUT_DIR


class ModelTrainer:
    """Клас для навчання (fine-tuning) та валідації моделей сімейства YOLO."""

    def __init__(self, model_type: str = "yolo26n.pt") -> None:
        """Ініціалізує тренажер моделі.

        Args:
            model_type: Назва базової моделі (за замовчуванням yolo26n.pt).
        """
        self.model_type = model_type
        if "rtdetr" in model_type.lower():
            self.model = RTDETR(model_type)
        else:
            self.model = YOLO(model_type)

    def train_model(
        self,
        data_yaml: str,
        epochs: int = 50,
        batch_size: int = 8,
        device: str | Any = "cpu",
        imgsz: int = 640,
        lr0: float = 0.01,
    ) -> dict[str, Any]:
        """Запускає навчання моделі на вказаних параметрах.

        Args:
            data_yaml: Шлях до конфігураційного файлу YAML.
            epochs: Кількість епох навчання.
            batch_size: Розмір батчу.
            device: Пристрій для обчислень ('cpu', '0', 'cuda', 'dml' тощо).
            imgsz: Розмір вхідних зображень.
            lr0: Початковий learning rate.

        Returns:
            Словник із результатами та метриками навчання.
        """
        if device == "dml":
            import torch_directml

            device = torch_directml.device()

        model_family = "rtdetr" if "rtdetr" in self.model_type.lower() else "yolo26"

        print(
            f"[INFO] Starting training of {self.model_type} for {epochs} epochs on device={device}..."
        )

        start_time = time.time()
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size,
            device=device,
            imgsz=imgsz,
            lr0=lr0,
            project=MODELS_DIR,
            name=f"uav_{model_family}",
            exist_ok=True,
            workers=(
                0 if os.name == "nt" else 4
            ),  # Запобігання помилкам багатопоточності на Windows
        )
        elapsed_time = time.time() - start_time
        print(f"[SUCCESS] Training completed in {elapsed_time:.2f} seconds.")

        # Валідація моделі після навчання
        print("[INFO] Evaluating model on validation split...")
        val_results = self.model.val(device=device, workers=0 if os.name == "nt" else 4)

        # Збереження результатів у структурованому вигляді
        metrics_dict: dict[str, float] = {}
        if hasattr(val_results, "results_dict"):
            for k, v in val_results.results_dict.items():
                clean_key = k.replace("metrics/", "").replace("(", "").replace(")", "")
                metrics_dict[clean_key] = float(v)

        # Переміщення найкращих ваг у головну папку моделей
        best_weights_src = os.path.join(MODELS_DIR, f"uav_{model_family}", "weights", "best.pt")
        target_weights = os.path.join(
            MODELS_DIR, f"uav_{self.model_type.replace('.pt', '')}_best.pt"
        )
        if os.path.exists(best_weights_src):
            if os.path.exists(target_weights):
                os.remove(target_weights)
            shutil.copy2(best_weights_src, target_weights)
            print(f"[SUCCESS] Best weights copied to {target_weights}")

        log_data = {
            "experiment": {
                "name": f"UAV_Tracking_{self.model_type.replace('.pt','')}",
                "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            },
            "model": {
                "architecture": self.model_type,
                "params": (
                    "Real-Time Detection Transformer"
                    if "rtdetr" in self.model_type.lower()
                    else (
                        "Native End-to-End, DFL-free, MuSGD optimizer"
                        if "26" in self.model_type
                        else "Standard YOLOv8"
                    )
                ),
            },
            "dataset": {
                "name": "VisDrone2019-DET Full",
                "classes": [
                    "pedestrian",
                    "people",
                    "bicycle",
                    "car",
                    "van",
                    "truck",
                    "tricycle",
                    "awning-tricycle",
                    "bus",
                    "motor",
                ],
            },
            "hyperparameters": {
                "lr": lr0,
                "batch_size": batch_size,
                "epochs": epochs,
                "imgsz": imgsz,
            },
            "training": {
                "device": str(device),
                "seed": 42,
            },
            "metrics": {
                "map50": metrics_dict.get("mAP50", 0.0),
                "map50-95": metrics_dict.get("mAP50-95", 0.0),
                "precision": metrics_dict.get("precision", 0.0),
                "recall": metrics_dict.get("recall", 0.0),
            },
            "training_time_seconds": elapsed_time,
        }

        self.save_log(log_data)
        return log_data

    def save_log(self, log_data: dict[str, Any]) -> None:
        """Записує інформацію про експеримент у лог-файл Markdown з YAML.

        Args:
            log_data: Словник з даними експерименту.
        """
        log_file_path = os.path.join(OUTPUT_DIR, "experiments_log.md")
        yaml_block = yaml.dump(log_data, default_flow_style=False, allow_unicode=True)

        markdown_content = f"""# Лог Експериментів машинного навчання (ML Experiment Log)

```yaml
{yaml_block}```
"""
        with open(log_file_path, "w", encoding="utf-8") as f:
            f.write(markdown_content)
        print(f"[SUCCESS] Saved experiment results to {log_file_path}")
