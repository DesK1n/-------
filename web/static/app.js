// Клієнтська логіка для UAV Perception Dashboard
// Керує WebSocket стрімінгом відео, оновленням графіків та завантаженням файлів

let socket = null;
let classChart = null;
let lastFrameTime = performance.now();
const fpsValues = [];

// DOM елементи
const videoSelector = document.getElementById("video-selector");
const modelSelector = document.getElementById("model-selector");
const trackerSelector = document.getElementById("tracker-selector");
const confSlider = document.getElementById("conf-slider");
const confVal = document.getElementById("conf-val");
const startBtn = document.getElementById("start-btn");
const stopBtn = document.getElementById("stop-btn");
const statusBadge = document.getElementById("status-badge");
const statusText = document.getElementById("status-text");
const activeCount = document.getElementById("active-count");
const cumulativeCount = document.getElementById("cumulative-count");
const videoCanvas = document.getElementById("video-canvas");
const canvasCtx = videoCanvas.getContext("2d");
const videoPlaceholder = document.getElementById("video-placeholder");
const fpsBadge = document.getElementById("fps-badge");
const fpsVal = document.getElementById("fps-val");
const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("file-input");
const progressBar = document.getElementById("upload-progress-bar");
const progressFill = document.getElementById("upload-progress-fill");

// Нові елементи масштабування та кінотеатрального режиму
const sizeSlider = document.getElementById("size-slider");
const sizeVal = document.getElementById("size-val");
const sidebarToggle = document.getElementById("sidebar-toggle");
const canvasWrapper = document.querySelector(".canvas-wrapper");
const appContainer = document.getElementById("app-container");

// Ініціалізація сторінки
document.addEventListener("DOMContentLoaded", () => {
    loadVideos();
    loadModels();
    initChart();
    setupEventListeners();
});

// Завантаження списку відео з бекенду
async function loadVideos() {
    try {
        const response = await fetch("/api/videos");
        const videos = await response.json();
        
        videoSelector.innerHTML = "";
        if (videos.length === 0) {
            videoSelector.innerHTML = '<option value="" disabled selected>Завантажте відео...</option>';
            return;
        }
        
        videos.forEach((video) => {
            const option = document.createElement("option");
            option.value = video;
            option.innerText = video;
            // Вибираємо demo_uav.mp4 за замовчуванням
            if (video === "demo_uav.mp4") option.selected = true;
            videoSelector.appendChild(option);
        });
    } catch (e) {
        console.error("Помилка завантаження списку відео:", e);
    }
}

// Завантаження списку моделей з бекенду
async function loadModels() {
    try {
        const response = await fetch("/api/models");
        const models = await response.json();
        
        modelSelector.innerHTML = "";
        models.forEach((model) => {
            const option = document.createElement("option");
            option.value = model;
            // Показуємо коротку назву моделі
            option.innerText = model.split("/").pop();
            // Робимо найкращу модель за замовчуванням
            if (model.includes("best") || model === "yolo26n.pt") option.selected = true;
            modelSelector.appendChild(option);
        });
    } catch (e) {
        console.error("Помилка завантаження списку моделей:", e);
    }
}

// Налаштування слухачів подій
function setupEventListeners() {
    // Оновлення значення Conf
    confSlider.addEventListener("input", (e) => {
        confVal.innerText = e.target.value;
    });

    // Оновлення висоти плеєра
    sizeSlider.addEventListener("input", (e) => {
        sizeVal.innerText = `${e.target.value}px`;
        if (canvasWrapper) {
            canvasWrapper.style.height = `${e.target.value}px`;
        }
    });

    // Перемикання сайдбару
    sidebarToggle.addEventListener("click", () => {
        if (appContainer) {
            appContainer.classList.toggle("sidebar-collapsed");
        }
    });

    // Кнопки керування
    startBtn.addEventListener("click", startStreaming);
    stopBtn.addEventListener("click", stopStreaming);

    // Клік по плейсхолдеру також запускає стрімінг
    videoPlaceholder.addEventListener("click", startStreaming);

    // Drag and Drop завантаження відео
    dropZone.addEventListener("click", () => fileInput.click());
    
    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            uploadVideoFile(e.target.files[0]);
        }
    });

    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("dragover");
    });

    ["dragleave", "dragend"].forEach((type) => {
        dropZone.addEventListener(type, () => {
            dropZone.classList.remove("dragover");
        });
    });

    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
        if (e.dataTransfer.files.length > 0) {
            uploadVideoFile(e.dataTransfer.files[0]);
        }
    });
}

// Завантаження файлу на сервер
function uploadVideoFile(file) {
    const formData = new FormData();
    formData.append("file", file);

    progressBar.style.display = "block";
    progressFill.style.width = "0%";

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/upload", true);

    xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) {
            const percent = (e.loaded / e.total) * 100;
            progressFill.style.style = `width: ${percent}%`;
            progressFill.style.width = `${percent}%`;
        }
    };

    xhr.onload = async () => {
        progressBar.style.display = "none";
        if (xhr.status === 200) {
            const res = JSON.parse(xhr.responseText);
            console.log("Відео успішно завантажено:", res.filename);
            await loadVideos();
            videoSelector.value = res.filename;
        } else {
            alert("Помилка завантаження відео.");
        }
    };

    xhr.onerror = () => {
        progressBar.style.display = "none";
        alert("Помилка підключення при завантаженні.");
    };

    xhr.send(formData);
}

// Ініціалізація графіка розподілу об'єктів (Chart.js)
function initChart() {
    const ctx = document.getElementById("class-chart").getContext("2d");
    classChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"],
            datasets: [{
                label: 'Виявлено об\'єктів',
                data: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                backgroundColor: 'rgba(0, 242, 254, 0.4)',
                borderColor: '#00f2fe',
                borderWidth: 1.5,
                borderRadius: 5
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#94a3b8', font: { size: 9 } }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#94a3b8', precision: 0 }
                }
            }
        }
    });
}

// Запуск стрімінгу через WebSocket
function startStreaming() {
    if (socket) stopStreaming();

    const video = videoSelector.value;
    const model = modelSelector.value;
    const tracker = trackerSelector.value;
    const conf = confSlider.value;

    if (!video) {
        alert("Будь ласка, оберіть або завантажте відео.");
        return;
    }

    // Візуальні зміни інтерфейсу
    statusBadge.className = "live-status-badge active";
    statusText.innerText = "PROCESSING";
    startBtn.disabled = true;
    stopBtn.disabled = false;
    videoPlaceholder.style.display = "none";
    fpsBadge.style.display = "block";

    // Скидання лічильників
    activeCount.innerText = "0";
    cumulativeCount.innerText = "0";
    fpsValues.length = 0;

    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws/stream`;
    
    socket = new WebSocket(wsUrl);
    socket.binaryType = "blob";

    socket.onopen = () => {
        console.log("[WS] З'єднання встановлено. Відправляємо налаштування...");
        socket.send(JSON.stringify({ video, model, tracker, conf }));
    };

    socket.onmessage = (event) => {
        // Якщо отримано текстове повідомлення - це JSON метадані
        if (typeof event.data === "string") {
            const meta = JSON.parse(event.data);
            if (meta.status === "completed") {
                console.log("[WS] Відео повністю оброблено.");
                stopStreaming();
            } else if (meta.error) {
                alert(`Помилка бекенду: ${meta.error}`);
                stopStreaming();
            } else {
                updateDashboardData(meta);
            }
        }
        // Якщо отримано Blob - це кадр відео
        else if (event.data instanceof Blob) {
            const imgUrl = URL.createObjectURL(event.data);
            const img = new Image();
            img.onload = function () {
                // Малюємо кадр на Canvas
                if (videoCanvas.width !== img.width || videoCanvas.height !== img.height) {
                    videoCanvas.width = img.width;
                    videoCanvas.height = img.height;
                }
                canvasCtx.clearRect(0, 0, videoCanvas.width, videoCanvas.height);
                canvasCtx.drawImage(img, 0, 0);
                URL.revokeObjectURL(imgUrl);
                calculateFPS();
            };
            img.src = imgUrl;
        }
    };

    socket.onclose = () => {
        console.log("[WS] З'єднання закрите.");
        cleanupUIState();
    };

    socket.onerror = (e) => {
        console.error("[WS] Помилка з'єднання:", e);
        cleanupUIState();
    };
}

// Оновлення графіків та карт
function updateDashboardData(meta) {
    activeCount.innerText = meta.active_objects;
    cumulativeCount.innerText = meta.cumulative_objects;



    if (meta.distribution && classChart) {
        const labels = Object.keys(meta.distribution);
        const values = Object.values(meta.distribution);
        
        classChart.data.labels = labels;
        classChart.data.datasets[0].data = values;
        classChart.update("none"); // Швидке оновлення без пере-малювання анімації
    }
}

// Зупинка стрімінгу
function stopStreaming() {
    if (socket) {
        socket.close();
        socket = null;
    }
    cleanupUIState();
}

// Повернення інтерфейсу у вихідний стан
function cleanupUIState() {
    statusBadge.className = "live-status-badge inactive";
    statusText.innerText = "OFFLINE";
    startBtn.disabled = false;
    stopBtn.disabled = true;
    videoPlaceholder.style.display = "flex";
    fpsBadge.style.display = "none";
    canvasCtx.clearRect(0, 0, videoCanvas.width, videoCanvas.height);
}

// Розрахунок поточного FPS відтворення
function calculateFPS() {
    const now = performance.now();
    const delay = now - lastFrameTime;
    lastFrameTime = now;
    
    const fps = Math.round(1000 / delay);
    fpsValues.push(fps);
    
    if (fpsValues.length > 30) {
        fpsValues.shift();
    }
    
    const avgFps = Math.round(fpsValues.reduce((a, b) => a + b, 0) / fpsValues.length);
    fpsVal.innerText = avgFps;
}
