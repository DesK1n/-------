# -*- coding: utf-8 -*-
"""FastAPI Веб-сервер для живої демонстрації детекції та трекінгу об'єктів з БПЛА."""
import asyncio
import json
import os
import sys
from typing import Any

import cv2
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Додаємо каталог scripts до sys.path для імпорту модулів проєкту
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
)

from config import BASE_DIR, RAW_DIR, MODELS_DIR
from tracker import UAVTracker

app = FastAPI(title="UAV Perception Dashboard")

# Шлях до статичних файлів
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
os.makedirs(STATIC_DIR, exist_ok=True)

# Монтування статичних файлів
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def get_index() -> FileResponse:
    """Повертає головну сторінку веб-інтерфейсу."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        # Якщо файл ще не створено, повертаємо тимчасову відповідь
        return HTMLResponse(
            "<h2>Завантаження інтерфейсу... Будь ласка, оновіть сторінку.</h2>"
        )
    return FileResponse(index_path)


@app.get("/api/videos")
async def get_videos() -> JSONResponse:
    """Повертає список доступних відеофайлів у папці data/raw/."""
    if not os.path.exists(RAW_DIR):
        return JSONResponse([])

    videos = [
        f
        for f in os.listdir(RAW_DIR)
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ]
    return JSONResponse(videos)


@app.get("/api/models")
async def get_models() -> JSONResponse:
    """Повертає список доступних моделей (.pt) у папці models/."""
    models = ["yolo26n.pt", "yolov8n.pt", "rtdetr-l.pt"]  # Базові онлайн-моделі
    if os.path.exists(MODELS_DIR):
        local_models = [f for f in os.listdir(MODELS_DIR) if f.lower().endswith(".pt")]
        for lm in local_models:
            if lm not in models:
                models.append(lm)

        # Шукаємо у всіх вкладених папках uav_*/weights/
        for root_dir in os.listdir(MODELS_DIR):
            full_subdir = os.path.join(MODELS_DIR, root_dir)
            if os.path.isdir(full_subdir) and root_dir.startswith("uav_"):
                weights_dir = os.path.join(full_subdir, "weights")
                if os.path.exists(weights_dir):
                    nested_models = [
                        f for f in os.listdir(weights_dir) if f.lower().endswith(".pt")
                    ]
                    for nm in nested_models:
                        rel_path = os.path.join(root_dir, "weights", nm).replace(
                            "\\", "/"
                        )
                        if rel_path not in models:
                            models.append(rel_path)

    return JSONResponse(models)


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)) -> JSONResponse:
    """Завантажує користувацьке відео для обробки."""
    os.makedirs(RAW_DIR, exist_ok=True)
    file_path = os.path.join(RAW_DIR, file.filename)

    try:
        with open(file_path, "wb") as buffer:
            contents = await file.read()
            buffer.write(contents)
        return JSONResponse({"status": "success", "filename": file.filename})
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)


@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket) -> None:
    """Асинхронний WebSocket стримінг кадрів та метаданих детекції."""
    await websocket.accept()
    cap = None
    try:
        # Зчитуємо конфігурацію клієнта
        config_data = await websocket.receive_text()
        config = json.loads(config_data)

        video_name = config.get("video", "demo_uav.mp4")
        model_name = config.get("model", "yolo26n.pt")
        tracker_type = config.get("tracker", "bytetrack.yaml")
        conf_thresh = float(config.get("conf", 0.25))

        video_path = os.path.join(RAW_DIR, video_name)
        if not os.path.exists(video_path):
            await websocket.send_json(
                {"error": f"Відео {video_name} не знайдено в папці raw."}
            )
            await websocket.close()
            return

        # Визначаємо шлях до ваг моделі
        if "/" in model_name or "\\" in model_name:
            weights_path = os.path.join(MODELS_DIR, model_name)
        elif os.path.exists(os.path.join(MODELS_DIR, model_name)):
            weights_path = os.path.join(MODELS_DIR, model_name)
        else:
            weights_path = model_name  # Авто-завантаження стандартних ваг Ultralytics

        # Створюємо екземпляр трекера
        tracker = UAVTracker(weights_path=weights_path, tracker_type=tracker_type)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            await websocket.send_json({"error": "Не вдалося відкрити відеофайл."})
            await websocket.close()
            return

        history: dict[int, list[tuple[int, int]]] = {}
        unique_track_ids: set[int] = set()
        class_track_ids: dict[str, set[int]] = {
            name: set() for name in tracker.class_names
        }

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_delay = 1.0 / fps

        while cap.isOpened():
            start_time = asyncio.get_event_loop().time()
            ret, frame = cap.read()
            if not ret:
                break

            # Обробляємо кадр через трекер
            processed_frame, active_count, distribution = tracker.track_frame(
                frame=frame,
                history=history,
                unique_track_ids=unique_track_ids,
                class_track_ids=class_track_ids,
                persist=True,
                conf=conf_thresh,
            )

            # Кодуємо зображення в jpeg
            _, buffer = cv2.imencode(".jpg", processed_frame)
            frame_bytes = buffer.tobytes()

            # Надсилаємо JSON метадані
            meta = {
                "active_objects": active_count,
                "cumulative_objects": len(unique_track_ids),
                "distribution": distribution,
            }
            await websocket.send_json(meta)

            # Надсилаємо кадр як бінарні дані
            await websocket.send_bytes(frame_bytes)

            # Розрахунок затримки для збереження швидкості відео
            elapsed = asyncio.get_event_loop().time() - start_time
            sleep_time = max(0.001, frame_delay - elapsed)
            await asyncio.sleep(sleep_time)

        cap.release()
        await websocket.send_json({"status": "completed"})

    except WebSocketDisconnect:
        print("[INFO] WebSocket disconnected by client.")
    except Exception as e:
        print(f"[ERROR] WebSocket streaming error: {e}")
        try:
            await websocket.send_json({"error": str(e)})
        except:
            pass
    finally:
        if cap is not None:
            cap.release()


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
