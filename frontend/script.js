const API_URL = "http://127.0.0.1:5000";

const video = document.getElementById("camera");
const blurCanvas = document.getElementById("blurCanvas");
const canvas = document.getElementById("canvas");
const status = document.getElementById("status");

// Match the 640x480 frames used by training/collect_data.py. Keeping this
// resolution avoids losing the small finger details needed by GOOD/READING.
const FRAME_WIDTH = 640;
const FRAME_HEIGHT = 480;
// Keep a steady stream of fresh frames. The backend accepts one clear frame,
// so this interval only controls retries after a completed request.
const RECOGNITION_INTERVAL_MS = 35;
// Preserve finger detail for MediaPipe while keeping the upload lightweight.
const JPEG_QUALITY = 0.85;
const SEGMENTATION_INTERVAL_MS = 90;

let stream = null;
let stateInterval = null;
let frameTimer = null;
let requestInFlight = false;
let stateRequestInFlight = false;
let latestFrameRequested = false;
let recognizeController = null;
let pipelineGeneration = 0;
let frameSequence = 0;
let lastAppliedRecognitionSequence = -1;
let recognitionActive = false;
let currentSession = 0;

let backgroundBlurEnabled = false;
let blurAnimationId = null;
let selfieSegmentation = null;
let segmentationBusy = false;
let latestSegmentationMask = null;
let lastSegmentationTime = 0;


async function startCamera() {
    if (stream) {
        return;
    }

    recognitionActive = true;
    lastAppliedRecognitionSequence = -1;
    resetDisplay();
    status.textContent = "Starting camera...";

    const startGeneration = ++pipelineGeneration;

    try {
        // Start a fresh server session before sending the first frame.
        const clearResponse = await fetch(`${API_URL}/clear`);
        const clearResult = await clearResponse.json();
        if (!recognitionActive || startGeneration !== pipelineGeneration) {
            return;
        }
        currentSession = clearResult.session;

        stream = await navigator.mediaDevices.getUserMedia({
            video: {
                // Collecting used a 640x480 (4:3) camera. Request the same
                // source shape so landmarks are not cropped or blurred before
                // the 640x480 upload.
                width: { ideal: 640, max: 1280 },
                height: { ideal: 480, max: 960 },
                aspectRatio: { ideal: 4 / 3 },
                facingMode: "user",
            },
        });

        if (!recognitionActive || startGeneration !== pipelineGeneration) {
            stream.getTracks().forEach(track => track.stop());
            stream = null;
            return;
        }

        video.srcObject = stream;
        status.textContent = "Camera connected";
        video.onloadedmetadata = () => scheduleRecognitionFrame(0);
        scheduleRecognitionFrame(0);

        stateInterval = window.setInterval(refreshState, 250);
        updateBackgroundBlur();
    } catch (error) {
        console.error(error);
        recognitionActive = false;
        status.textContent = "Camera permission denied or unavailable";
    }
}


function stopCamera() {
    recognitionActive = false;
    pipelineGeneration += 1;
    latestFrameRequested = false;

    if (frameTimer !== null) {
        window.clearTimeout(frameTimer);
        frameTimer = null;
    }
    if (recognizeController) {
        recognizeController.abort();
        recognizeController = null;
    }
    requestInFlight = false;

    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }

    if (stateInterval !== null) {
        window.clearInterval(stateInterval);
        stateInterval = null;
    }

    video.srcObject = null;
    video.onloadedmetadata = null;
    stopBackgroundBlurRenderer();
    latestSegmentationMask = null;
    status.textContent = "Camera stopped";
}


function sendFrame() {
    latestFrameRequested = true;
    scheduleRecognitionFrame(0);
}


function scheduleRecognitionFrame(delay = RECOGNITION_INTERVAL_MS) {
    if (!recognitionActive || frameTimer !== null) {
        return;
    }

    frameTimer = window.setTimeout(() => {
        frameTimer = null;
        sendLatestFrame();
    }, delay);
}


function sendLatestFrame() {
    if (!stream || !recognitionActive) {
        return;
    }

    // Exactly one recognition request is allowed. A timer/request that fires
    // while busy only asks for the newest frame after the current one ends.
    if (requestInFlight) {
        latestFrameRequested = true;
        return;
    }

    if (video.videoWidth === 0 || video.videoHeight === 0) {
        scheduleRecognitionFrame(50);
        return;
    }

    canvas.width = FRAME_WIDTH;
    canvas.height = FRAME_HEIGHT;
    const context = canvas.getContext("2d", {
        alpha: false,
        willReadFrequently: false,
    });
    // Keep the camera aspect ratio consistent with the 4:3 frames used when
    // the training landmarks were collected.
    drawImageCover(context, video, FRAME_WIDTH, FRAME_HEIGHT);

    const frameId = ++frameSequence;
    const requestGeneration = pipelineGeneration;
    latestFrameRequested = false;
    requestInFlight = true;

    canvas.toBlob(blob => {
        if (
            !blob
            || !stream
            || !recognitionActive
            || requestGeneration !== pipelineGeneration
        ) {
            if (requestGeneration === pipelineGeneration) {
                requestInFlight = false;
                scheduleRecognitionFrame(RECOGNITION_INTERVAL_MS);
            }
            return;
        }

        const formData = new FormData();
        formData.append("image", blob, "frame.jpg");
        formData.append("frame_id", String(frameId));
        formData.append("session", String(currentSession));

        recognizeController = new AbortController();

        fetch(`${API_URL}/recognize`, {
            method: "POST",
            body: formData,
            signal: recognizeController.signal,
        })
            .then(response => response.json())
            .then(result => {
                if (!recognitionActive) {
                    return;
                }
                if (
                    result.session !== undefined
                    && result.session !== currentSession
                ) {
                    return;
                }
                applyResult(result);
            })
            .catch(error => {
                if (error.name !== "AbortError") {
                    console.error("Recognition request failed:", error);
                }
            })
            .finally(() => {
                if (requestGeneration !== pipelineGeneration) {
                    return;
                }
                recognizeController = null;
                requestInFlight = false;
                if (recognitionActive) {
                    scheduleRecognitionFrame(
                        latestFrameRequested ? 0 : RECOGNITION_INTERVAL_MS
                    );
                }
            });
    }, "image/jpeg", JPEG_QUALITY);
}


async function clearSentence() {
    // Invalidate and abort the current request so an old response cannot
    // overwrite the newly cleared sentence.
    pipelineGeneration += 1;
    latestFrameRequested = false;
    if (frameTimer !== null) {
        window.clearTimeout(frameTimer);
        frameTimer = null;
    }
    if (recognizeController) {
        recognizeController.abort();
        recognizeController = null;
    }
    requestInFlight = false;
    lastAppliedRecognitionSequence = -1;
    resetDisplay();

    try {
        const response = await fetch(`${API_URL}/clear`);
        const result = await response.json();
        currentSession = result.session;
    } catch (error) {
        console.error("Clear request failed:", error);
    }

    if (recognitionActive) {
        scheduleRecognitionFrame(0);
    }
}


function resetDisplay() {
    document.getElementById("prediction").textContent = "Unknown";
    document.getElementById("english").textContent = "---";
    document.getElementById("kannada").textContent = "---";
    document.getElementById("hindi").textContent = "---";
}


function applyResult(result) {
    const resultSequence = Number(result.recognition_sequence);
    if (Number.isFinite(resultSequence)) {
        if (resultSequence < lastAppliedRecognitionSequence) {
            return;
        }
        lastAppliedRecognitionSequence = resultSequence;
    }

    document.getElementById("prediction").textContent =
        result.display_prediction || "Unknown";

    // The backend clears Kannada/Hindi as soon as English changes. Therefore
    // an older translation can never remain visible for a newer sentence.
    document.getElementById("english").textContent =
        result.english || "---";
    document.getElementById("kannada").textContent =
        result.kannada || "---";
    document.getElementById("hindi").textContent =
        result.hindi || "---";
}


function refreshState() {
    if (!recognitionActive || stateRequestInFlight) {
        return;
    }

    stateRequestInFlight = true;
    fetch(`${API_URL}/state`)
        .then(response => response.json())
        .then(result => {
            if (!recognitionActive) {
                return;
            }
            if (
                result.session !== undefined
                && result.session !== currentSession
            ) {
                return;
            }
            applyResult(result);
        })
        .catch(error => console.error("State request failed:", error))
        .finally(() => {
            stateRequestInFlight = false;
        });
}


function speakEnglish() {
    playSpeech("en", document.getElementById("english").innerText);
}


function speakKannada() {
    playSpeech("kn", document.getElementById("kannada").innerText);
}


function speakHindi() {
    playSpeech("hi", document.getElementById("hindi").innerText);
}


function playSpeech(language, text) {
    if (!text || text === "---") {
        return;
    }

    const audio = new Audio(
        `${API_URL}/speech?lang=${language}&text=${encodeURIComponent(text)}&t=${Date.now()}`
    );
    audio.play().catch(error => console.log("Speech playback blocked:", error));
}


function toggleBackgroundBlur() {
    backgroundBlurEnabled = !backgroundBlurEnabled;
    updateBackgroundBlur();
}


function updateBackgroundBlur() {
    const wrapper = document.querySelector(".video-wrapper");
    const blurToggle = document.getElementById("blurToggle");
    if (!wrapper || !blurToggle) {
        return;
    }

    wrapper.classList.toggle("privacy-blur", backgroundBlurEnabled);
    blurToggle.setAttribute(
        "aria-pressed",
        backgroundBlurEnabled ? "true" : "false"
    );
    blurToggle.textContent = backgroundBlurEnabled
        ? "Background Blur: ON"
        : "Background Blur: OFF";

    if (backgroundBlurEnabled && stream) {
        startBackgroundBlurRenderer();
    } else {
        stopBackgroundBlurRenderer();
    }
}


function startBackgroundBlurRenderer() {
    initializeSegmentation();
    if (!blurAnimationId) {
        renderBackgroundBlur();
    }
}


function stopBackgroundBlurRenderer() {
    if (blurAnimationId) {
        cancelAnimationFrame(blurAnimationId);
        blurAnimationId = null;
    }
}


function initializeSegmentation() {
    if (selfieSegmentation) {
        return;
    }
    if (typeof SelfieSegmentation === "undefined") {
        console.log("MediaPipe Selfie Segmentation is unavailable.");
        return;
    }

    selfieSegmentation = new SelfieSegmentation({
        locateFile: file =>
            `https://cdn.jsdelivr.net/npm/@mediapipe/selfie_segmentation/${file}`,
    });
    selfieSegmentation.setOptions({
        modelSelection: 1,
        selfieMode: false,
    });
    selfieSegmentation.onResults(results => {
        latestSegmentationMask = results.segmentationMask;
        segmentationBusy = false;
    });
}


function renderBackgroundBlur(timestamp = 0) {
    if (!backgroundBlurEnabled || !stream) {
        blurAnimationId = null;
        return;
    }

    if (video.videoWidth > 0 && video.videoHeight > 0) {
        drawBlurredCameraFrame();
        sendSegmentationFrame(timestamp);
    }
    blurAnimationId = requestAnimationFrame(renderBackgroundBlur);
}


function sendSegmentationFrame(timestamp) {
    if (!selfieSegmentation || segmentationBusy) {
        return;
    }
    if (timestamp - lastSegmentationTime < SEGMENTATION_INTERVAL_MS) {
        return;
    }

    lastSegmentationTime = timestamp;
    segmentationBusy = true;
    selfieSegmentation.send({ image: video }).catch(error => {
        segmentationBusy = false;
        console.log("Background blur segmentation failed:", error);
    });
}


function drawBlurredCameraFrame() {
    const width = Math.round(
        blurCanvas.clientWidth || video.clientWidth || FRAME_WIDTH
    );
    const height = Math.round(
        blurCanvas.clientHeight || video.clientHeight || FRAME_HEIGHT
    );

    if (blurCanvas.width !== width) {
        blurCanvas.width = width;
    }
    if (blurCanvas.height !== height) {
        blurCanvas.height = height;
    }

    const context = blurCanvas.getContext("2d");
    if (!latestSegmentationMask) {
        context.filter = "none";
        context.globalCompositeOperation = "source-over";
        drawImageCover(context, video, width, height);
        return;
    }

    const edgePadding = Math.max(width, height) * 0.04;
    context.clearRect(0, 0, width, height);
    context.filter = "blur(14px)";
    drawImageCover(context, video, width, height, edgePadding);
    context.filter = "none";
    context.globalCompositeOperation = "destination-out";
    drawImageCover(context, latestSegmentationMask, width, height);
    context.globalCompositeOperation = "destination-over";
    drawImageCover(context, video, width, height);
    context.globalCompositeOperation = "source-over";
}


function drawImageCover(context, image, width, height, padding = 0) {
    const sourceWidth = image.videoWidth || image.width;
    const sourceHeight = image.videoHeight || image.height;
    if (!sourceWidth || !sourceHeight) {
        return;
    }

    const sourceRatio = sourceWidth / sourceHeight;
    const targetRatio = width / height;
    let sx = 0;
    let sy = 0;
    let sw = sourceWidth;
    let sh = sourceHeight;

    if (sourceRatio > targetRatio) {
        sw = sourceHeight * targetRatio;
        sx = (sourceWidth - sw) / 2;
    } else {
        sh = sourceWidth / targetRatio;
        sy = (sourceHeight - sh) / 2;
    }

    context.drawImage(
        image,
        sx,
        sy,
        sw,
        sh,
        -padding,
        -padding,
        width + padding * 2,
        height + padding * 2
    );
}
