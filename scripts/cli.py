# -*- coding: utf-8 -*-
"""Клас-інтерфейс (CLI) проєкту «Трекінг об'єктів з БПЛА» на базі YOLO26.
Слугує точкою входу та об'єднує модулі в єдину консольну утиліту.
Дотримується стандартів ООП та правил кодування репозиторію.
"""
import argparse
import os
import sys

# Додаємо поточний каталог до sys.path для коректного імпорту модулів
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Експортуємо класи для збереження зворотної сумісності з тестами та зовнішніми модулями
from config import VISDRONE_ROOT, PROCESSED_DIR
from data_manager import DatasetManager
from trainer import ModelTrainer
from tracker import UAVTracker


class CLIApp:
    """Клас диспетчера командного рядка для керування запуском проєкту.
    """

    def __init__(self) -> None:
        """Ініціалізує CLI додаток та налаштовує парсер аргументів.
        """
        self.parser = argparse.ArgumentParser(
            description="CLI для трекінгу об'єктів з БПЛА за допомогою YOLO26 (ООП Архітектура)"
        )
        self._setup_arguments()

    def _setup_arguments(self) -> None:
        """Налаштовує команди та аргументи CLI.
        """
        subparsers = self.parser.add_subparsers(dest="command", help="Доступні команди")

        # Команда prepare
        prepare_parser = subparsers.add_parser("prepare", help="Підготовка локального датасету VisDrone")
        prepare_parser.add_argument(
            "--source-dir",
            type=str,
            default="I:/DC++",
            help="Шлях до локальної папки з завантаженими архівами або папками VisDrone"
        )

        # Команда train
        train_parser = subparsers.add_parser("train", help="Навчання моделі YOLO або RT-DETR на датасеті VisDrone")
        train_parser.add_argument("--epochs", type=int, default=50, help="Кількість епох")
        train_parser.add_argument("--batch", type=int, default=8, help="Розмір батчу")
        train_parser.add_argument("--model", type=str, default="yolo26n.pt", help="Базова модель (наприклад, yolo26n.pt або rtdetr-l.pt)")
        train_parser.add_argument("--device", type=str, default="cpu", help="Пристрій (cpu, cuda, 0, і т.д.)")

        # Команда track
        track_parser = subparsers.add_parser("track", help="Запуск трекінгу об'єктів на відео")
        track_parser.add_argument("--source", type=str, required=True, help="Шлях до вхідного відео")
        track_parser.add_argument("--weights", type=str, required=True, help="Шлях до ваг моделі (.pt)")
        track_parser.add_argument(
            "--tracker",
            type=str,
            default="bytetrack.yaml",
            choices=["bytetrack.yaml", "botsort.yaml", "custom_bytetrack.yaml", "custom_botsort.yaml"],
            help="Алгоритм трекінгу"
        )
        track_parser.add_argument("--output", type=str, default="", help="Шлях для вихідного відео")
        track_parser.add_argument("--show", action="store_true", help="Показувати вікно візуалізації в реальному часі")

    def run(self, args_list: list[str] = None) -> None:
        """Парсить аргументи та запускає відповідні методи бізнес-логіки.

        Args:
            args_list: Опціональний список аргументів (для модульних тестів).
        """
        args = self.parser.parse_args(args_list)

        if args.command == "prepare":
            manager = DatasetManager()
            # Генеруємо синтетичне відео для офлайн тестів
            manager.generate_mock_video()
            print(f"[INFO] Preparing VisDrone dataset from local directory: {args.source_dir}...")
            manager.prepare_visdrone_dataset(source_dir=args.source_dir)
            print("[SUCCESS] Data preparation completed.")

        elif args.command == "train":
            data_yaml = os.path.join(VISDRONE_ROOT, "data.yaml")
            if not os.path.exists(data_yaml):
                print(f"[ERROR] Dataset configuration not found at {data_yaml}. Please run 'prepare' first.")
                return

            trainer = ModelTrainer(model_type=args.model)
            trainer.train_model(
                data_yaml=data_yaml,
                epochs=args.epochs,
                batch_size=args.batch,
                device=args.device
            )

        elif args.command == "track":
            output_file = args.output
            if not output_file:
                # Генеруємо назву вихідного файлу за замовчуванням
                base = os.path.basename(args.source)
                name, ext = os.path.splitext(base)
                output_file = os.path.join(PROCESSED_DIR, f"{name}_tracked{ext}")

            tracker = UAVTracker(weights_path=args.weights, tracker_type=args.tracker)
            tracker.track_video(
                source_path=args.source,
                output_path=output_file,
                show_live=args.show
            )
        else:
            self.parser.print_help()


if __name__ == "__main__":
    app = CLIApp()
    app.run()
