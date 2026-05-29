# -*- coding: utf-8 -*-
"""Клас для трекінгу об'єктів на відеозаписах з БПЛА з використанням YOLO та ByteTrack/BoT-SORT.
Дотримується вимог ООП та правил кодування репозиторію.
"""
import os
import time
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO, RTDETR

from config import CLASS_NAMES, COLORS, PROCESSED_DIR


class UAVTracker:
    """Клас для трекінгу об'єктів на відеозаписах з БПЛА з використанням YOLO та ByteTrack/BoT-SORT."""

    def __init__(self, weights_path: str, tracker_type: str = "bytetrack.yaml") -> None:
        """Ініціалізує трекер.

        Args:
            weights_path: Шлях до ваг навченої моделі.
            tracker_type: Тип трекера ('bytetrack.yaml' або 'botsort.yaml').
        """
        self.weights_path = weights_path
        
        # Якщо вказано кастомний трекер, розв'язуємо його шлях до папки scripts/
        if tracker_type.startswith("custom_"):
            scripts_dir = os.path.dirname(os.path.abspath(__file__))
            custom_path = os.path.join(scripts_dir, tracker_type)
            if os.path.exists(custom_path):
                self.tracker_type = custom_path
                print(f"[INFO] Using custom tracker config from: {custom_path}")
            else:
                self.tracker_type = tracker_type
        else:
            self.tracker_type = tracker_type
            
        print(f"[INFO] Loading tracking model with weights from {weights_path}...")
        if "rtdetr" in weights_path.lower():
            self.model = RTDETR(weights_path)
        else:
            self.model = YOLO(weights_path)

        self.colors = COLORS
        self.class_names = CLASS_NAMES

    def track_video(
        self, source_path: str, output_path: str, show_live: bool = False
    ) -> dict[str, Any]:
        """Запускає трекінг об'єктів на відеофайлі та записує результат.

        Args:
            source_path: Шлях до вхідного відео.
            output_path: Шлях для збереження обробленого відео.
            show_live: Прапорець для демонстрації вікна під час обробки.

        Returns:
            Словник зі статистикою трекінгу.

        Raises:
            FileNotFoundError: Якщо вхідне відео не знайдено.
        """
        if not os.path.exists(source_path):
            raise FileNotFoundError(f"Source video not found: {source_path}")

        cap = cv2.VideoCapture(source_path)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(
            f"[INFO] Input video: {width}x{height} @ {fps} FPS, Total frames: {total_frames}"
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))



        # Статистика трекінгу
        unique_track_ids: set[int] = set()
        class_counters: dict[str, int] = {name: 0 for name in self.class_names}
        class_track_ids: dict[str, set[int]] = {
            name: set() for name in self.class_names
        }

        # Для збереження "хвостів" (trails) залишку руху
        # {track_id: list of points}
        history: dict[int, list[tuple[int, int]]] = {}
        max_history_len = 15

        frame_count = 0
        start_time = time.time()

        print("[INFO] Processing frames...")

        with tqdm(total=total_frames, desc="Tracking objects") as pbar:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # Запуск моделі YOLO з трекером на конкретному кадрі
                results = self.model.track(
                    source=frame,
                    tracker=self.tracker_type,
                    persist=True,
                    verbose=False,
                    conf=0.25,
                )

                # Отримання детекцій та треків
                result = results[0]
                boxes = result.boxes

                # Малюємо кастомне HUD меню згори
                # Напівпрозора плашка для стилю Glassmorphism
                hud_overlay = frame.copy()
                cv2.rectangle(hud_overlay, (10, 10), (width - 10, 65), (20, 20, 20), -1)
                cv2.addWeighted(hud_overlay, 0.6, frame, 0.4, 0, frame)

                active_objects_in_frame = 0

                if boxes is not None and boxes.id is not None:
                    # Отримуємо бокси, класи та ідентифікатори трекінгу
                    xyxy = boxes.xyxy.cpu().numpy()
                    cls_ids = boxes.cls.cpu().numpy().astype(int)
                    track_ids = boxes.id.cpu().numpy().astype(int)
                    confs = boxes.conf.cpu().numpy()

                    active_objects_in_frame = len(track_ids)

                    for box, cls_id, track_id, conf in zip(
                        xyxy, cls_ids, track_ids, confs
                    ):
                        x1, y1, x2, y2 = map(int, box)

                        unique_track_ids.add(track_id)
                        class_name = (
                            self.class_names[cls_id]
                            if cls_id < len(self.class_names)
                            else "unknown"
                        )
                        class_track_ids[class_name].add(track_id)

                        # Розраховуємо центр боксу для малювання траєкторії руху
                        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                        if track_id not in history:
                            history[track_id] = []
                        history[track_id].append((cx, cy))
                        if len(history[track_id]) > max_history_len:
                            history[track_id].pop(0)



                        # Колір для даного класу
                        color = (
                            self.colors[cls_id]
                            if cls_id < len(self.colors)
                            else (255, 255, 255)
                        )

                        # Малювання траєкторії ("хвоста")
                        for pt_idx in range(1, len(history[track_id])):
                            cv2.line(
                                frame,
                                history[track_id][pt_idx - 1],
                                history[track_id][pt_idx],
                                color,
                                2,
                            )

                        # Малювання bounding box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                        # Текст підпису: ID та впевненість
                        label = f"{class_name} #{track_id} {conf:.2f}"
                        # Гарний фон підпису
                        text_size, _ = cv2.getTextSize(
                            label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1
                        )
                        cv2.rectangle(
                            frame, (x1, y1 - 15), (x1 + text_size[0] + 5, y1), color, -1
                        )
                        cv2.putText(
                            frame,
                            label,
                            (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            (255, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )



                # Відображення HUD статистики
                cv2.putText(
                    frame,
                    f"UAV Perception Engine - {self.tracker_type.upper()}",
                    (25, 33),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"Active: {active_objects_in_frame} | Cumulative Total: {len(unique_track_ids)}",
                    (25, 52),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

                # Додаємо лічильники для топ-4 класів на HUD
                top_classes = ["car", "pedestrian", "truck", "bus"]
                col_offset = 350
                for idx, t_cls in enumerate(top_classes):
                    count = len(class_track_ids[t_cls])
                    cv2.putText(
                        frame,
                        f"Total {t_cls}s: {count}",
                        (col_offset + idx * 130, 42),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (200, 200, 200),
                        1,
                        cv2.LINE_AA,
                    )

                # Запис кадру у вихідний файл
                out.write(frame)

                # Візуалізація у вікні (опціонально)
                if show_live:
                    cv2.imshow("UAV Tracking Live Demo", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("[INFO] Execution stopped by user.")
                        break

                pbar.update(1)

        cap.release()
        out.release()
        if show_live:
            cv2.destroyAllWindows()

        elapsed_time = time.time() - start_time
        fps_avg = frame_count / elapsed_time if elapsed_time > 0 else 0

        # Зберігаємо фінальну кількість унікальних треків по класах
        for name in self.class_names:
            class_counters[name] = len(class_track_ids[name])

        results_summary = {
            "source": source_path,
            "output": output_path,
            "total_frames": frame_count,
            "processing_time_sec": elapsed_time,
            "average_fps": fps_avg,
            "total_unique_tracked_objects": len(unique_track_ids),
            "class_distribution": class_counters,
        }

        print(f"\n[SUCCESS] Tracking finished. Output saved to {output_path}")
        print(f"[INFO] Processed at {fps_avg:.1f} FPS average.")
        print(f"[INFO] Total unique objects tracked: {len(unique_track_ids)}")
        for k, v in class_counters.items():
            if v > 0:
                print(f"  - {k}: {v}")

        return results_summary

    def track_frame(
        self,
        frame: np.ndarray,
        history: dict[int, list[tuple[int, int]]],
        unique_track_ids: set[int],
        class_track_ids: dict[str, set[int]],
        persist: bool = True,
        conf: float = 0.25,
    ) -> tuple[np.ndarray, int, dict[str, int]]:
        """Обробляє один кадр відео: виконує детекцію, трекінг та малює HUD.

        Args:
            frame: Вхідний кадр зображення (numpy array).
            history: Словник історій траєкторій (оновлюється in-place).
            unique_track_ids: Набір унікальних ID об'єктів (оновлюється in-place).
            class_track_ids: Словник унікальних ID по класах (оновлюється in-place).
            persist: Чи зберігати стан трекера між викликами.
            conf: Поріг впевненості.

        Returns:
            Кортеж (оброблений_кадр, к-ть_активних_об'єктів, к-ть_унікальних_об'єктів_по_класах).
        """
        results = self.model.track(
            source=frame,
            tracker=self.tracker_type,
            persist=persist,
            verbose=False,
            conf=conf,
        )

        result = results[0]
        boxes = result.boxes
        height, width = frame.shape[:2]

        # Малюємо HUD меню згори (Glassmorphism)
        hud_overlay = frame.copy()
        cv2.rectangle(hud_overlay, (10, 10), (width - 10, 65), (20, 20, 20), -1)
        cv2.addWeighted(hud_overlay, 0.6, frame, 0.4, 0, frame)

        active_objects_in_frame = 0
        max_history_len = 15

        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            track_ids = boxes.id.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()

            active_objects_in_frame = len(track_ids)

            for box, cls_id, track_id, val_conf in zip(xyxy, cls_ids, track_ids, confs):
                x1, y1, x2, y2 = map(int, box)

                unique_track_ids.add(track_id)
                class_name = (
                    self.class_names[cls_id]
                    if cls_id < len(self.class_names)
                    else "unknown"
                )
                class_track_ids[class_name].add(track_id)

                # Траєкторія
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                if track_id not in history:
                    history[track_id] = []
                history[track_id].append((cx, cy))
                if len(history[track_id]) > max_history_len:
                    history[track_id].pop(0)



                color = (
                    self.colors[cls_id]
                    if cls_id < len(self.colors)
                    else (255, 255, 255)
                )

                # Малювання траєкторії
                for pt_idx in range(1, len(history[track_id])):
                    cv2.line(
                        frame,
                        history[track_id][pt_idx - 1],
                        history[track_id][pt_idx],
                        color,
                        2,
                    )

                # Малювання bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Підпис
                label = f"{class_name} #{track_id} {val_conf:.2f}"
                text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                cv2.rectangle(
                    frame, (x1, y1 - 15), (x1 + text_size[0] + 5, y1), color, -1
                )
                cv2.putText(
                    frame,
                    label,
                    (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )



        # Статистика HUD
        cv2.putText(
            frame,
            f"UAV Perception Engine - {self.tracker_type.upper()} (LIVE)",
            (25, 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Active: {active_objects_in_frame} | Cumulative Total: {len(unique_track_ids)}",
            (25, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        top_classes = ["car", "pedestrian", "truck", "bus"]
        col_offset = 350
        for idx, t_cls in enumerate(top_classes):
            count = len(class_track_ids[t_cls])
            cv2.putText(
                frame,
                f"Total {t_cls}s: {count}",
                (col_offset + idx * 130, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

        # Формуємо поточний розподіл по класах для веб-інтерфейсу
        current_distribution = {
            name: len(class_track_ids[name]) for name in self.class_names
        }

        return frame, active_objects_in_frame, current_distribution
