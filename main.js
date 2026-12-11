import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-backend-webgl';
import '@tensorflow/tfjs-backend-cpu';
import * as cocoSsd from '@tensorflow-models/coco-ssd';
import './style.css';
import { handleDetections, stopSpeaking, unlockSpeech } from './speech.js';

const modelStatus = document.getElementById('model-status');
const cameraStatus = document.getElementById('camera-status');
const detectionStatus = document.getElementById('detection-status');
const detectionCount = document.getElementById('detection-count');
const objectsList = document.getElementById('objects-list');
const startButton = document.getElementById('start-btn');
const stopButton = document.getElementById('stop-btn');
const video = document.getElementById('webcam');
const canvas = document.getElementById('overlay');
const videoFrame = document.getElementById('video-frame');
const cameraPlaceholder = document.getElementById('camera-placeholder');
const context = canvas.getContext('2d');

let detectionModel = null;
let cameraStream = null;
let detectionIsRunning = false;
let animationFrameId = null;
let lastDetectionTime = 0;
const detectionInterval = 160; // Aim for about 6 detection passes per second.
const minimumConfidence = 0.55; // Ignore predictions below 55% confidence.

// Load the TensorFlow.js backend and the pretrained COCO-SSD model.
 async function loadDetectionModel() {
  try {
    modelStatus.textContent = 'Loading AI model…';
    detectionStatus.textContent = 'Loading the pretrained object-detection model. This may take a little while the first time.';

    // Prefer WebGL for browser acceleration. Use CPU if WebGL cannot be selected.
    let webglSelected = false;
    try {
      webglSelected = await tf.setBackend('webgl');
    } catch (backendError) {
      console.warn('WebGL backend unavailable; using CPU instead:', backendError);
    }
    if (!webglSelected) {
      await tf.setBackend('cpu');
    }
    await tf.ready();

    detectionModel = await cocoSsd.load({ base: 'lite_mobilenet_v2' });

    modelStatus.textContent = 'Model ready';
    detectionStatus.textContent = 'Model loaded. Select “Start camera” to begin detecting objects.';
    startButton.disabled = false;
  } catch (error) {
    console.error('Model loading error:', error);
    modelStatus.textContent = 'Model failed to load';
    detectionStatus.textContent = `Could not load the model: ${error.message}`;
  }
  
}

// Ask the browser for camera permission and show the video stream.
async function startCamera() {
  if (!detectionModel) return;

  // Unlock speech inside the click handler (needed by Chrome/Safari/iOS).
  unlockSpeech();

  startButton.disabled = true;
  detectionStatus.textContent = 'Requesting camera permission…';

  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Camera access is unavailable. Open this app on localhost or through HTTPS in a supported browser.');
    }

    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: 640 },
        height: { ideal: 480 }
      },
      audio: false
    });

    video.srcObject = cameraStream;
    await new Promise((resolve) => {
      if (video.readyState >= 1) {
        resolve();
      } else {
        video.addEventListener('loadedmetadata', resolve, { once: true });
      }
    });
    await video.play();

    // Match the drawing canvas to the real video dimensions.
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    videoFrame.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;

    cameraPlaceholder.classList.add('hidden');
    cameraStatus.textContent = 'On';
    detectionStatus.textContent = 'Camera running. Looking for objects…';
    startButton.disabled = true;
    stopButton.disabled = false;

    detectionIsRunning = true;
    lastDetectionTime = 0;
    runDetectionFrame();
  } catch (error) {
    console.error('Camera error:', error);
    stopCamera();
    detectionStatus.textContent = `Camera could not start: ${error.message}`;
    cameraStatus.textContent = 'Off';
    startButton.disabled = false;
  }
}

// Run the model on the current video frame, then draw its predictions.
async function runDetectionFrame() {
  if (!detectionIsRunning || !detectionModel) return;

  const now = performance.now();
  if (now - lastDetectionTime < detectionInterval) {
    animationFrameId = requestAnimationFrame(runDetectionFrame);
    return;
  }
  lastDetectionTime = now;

  try {
    // Each prediction contains a class name, confidence score and [x, y, width, height].
    const predictions = await detectionModel.detect(video, 20, minimumConfidence);
    drawPredictions(predictions);
    showPredictions(predictions);
    handleDetections(predictions, video.videoWidth, video.videoHeight);
  } catch (error) {
    console.error('Detection error:', error);
    detectionStatus.textContent = `Detection error: ${error.message}`;
    stopCamera();
    return;
  }

  if (detectionIsRunning) {
    animationFrameId = requestAnimationFrame(runDetectionFrame);
  }
}

// Draw a rectangle and label for every detected object.
function drawPredictions(predictions) {
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.lineWidth = Math.max(2, canvas.width / 320);
  context.font = `600 ${Math.max(14, canvas.width / 42)}px Inter, Arial, sans-serif`;
  context.textBaseline = 'top';

  for (const prediction of predictions) {
    const [x, y, width, height] = prediction.bbox;
    const label = `${prediction.class} ${(prediction.score * 100).toFixed(0)}%`;
    const labelWidth = context.measureText(label).width + 16;
    const labelHeight = Math.max(26, canvas.width / 22);
    const labelY = Math.max(0, y - labelHeight);

    context.strokeStyle = '#78f0ad';
    context.fillStyle = 'rgba(9, 26, 31, 0.88)';
    context.strokeRect(x, y, width, height);
    context.fillRect(x, labelY, labelWidth, labelHeight);
    context.fillStyle = '#ffffff';
    context.fillText(label, x + 8, labelY + 5);
  }
}

// Update the right-hand list with the latest predictions.
function showPredictions(predictions) {
  detectionCount.textContent = String(predictions.length);
  detectionStatus.textContent = predictions.length
    ? `Detected ${predictions.length} ${predictions.length === 1 ? 'object' : 'objects'} in the current frame.`
    : 'No objects above the confidence threshold in this frame.';

  objectsList.replaceChildren();

  if (predictions.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'empty-state compact';
    empty.innerHTML = '<span class="empty-icon" aria-hidden="true">⌕</span><strong>No objects detected</strong><span>Try moving an everyday object into view.</span>';
    objectsList.appendChild(empty);
    return;
  }

  predictions.forEach((prediction) => {
    const row = document.createElement('div');
    row.className = 'detection-row';

    const details = document.createElement('div');
    details.className = 'row-details';

    const name = document.createElement('strong');
    name.textContent = prediction.class;

    const bounds = document.createElement('span');
    const [x, y, width, height] = prediction.bbox.map((value) => Math.round(value));
    bounds.textContent = `Box: x ${x}, y ${y} · ${width} × ${height}px`;

    const confidence = document.createElement('span');
    confidence.className = 'confidence';
    confidence.textContent = `${(prediction.score * 100).toFixed(1)}%`;

    details.append(name, bounds);
    row.append(details, confidence);
    objectsList.appendChild(row);
  });
}

// Stop the camera and cancel the repeating detection loop.
function stopCamera() {
  detectionIsRunning = false;
  stopSpeaking();
  if (animationFrameId !== null) {
    cancelAnimationFrame(animationFrameId);
    animationFrameId = null;
  }

  if (cameraStream) {
    cameraStream.getTracks().forEach((track) => track.stop());
    cameraStream = null;
  }

  video.pause();
  video.srcObject = null;
  context.clearRect(0, 0, canvas.width, canvas.height);
  cameraStatus.textContent = 'Off';
  detectionCount.textContent = '0';
  stopButton.disabled = true;
  startButton.disabled = !detectionModel;
  cameraPlaceholder.classList.remove('hidden');

  objectsList.innerHTML = `
    <div class="empty-state">
      <span class="empty-icon" aria-hidden="true">⌕</span>
      <strong>No detections yet</strong>
      <span>Start the camera and point it at everyday objects.</span>
    </div>`;

  if (detectionModel) {
    detectionStatus.textContent = 'Camera stopped. The model is still loaded and ready.';
  }
}

startButton.addEventListener('click', startCamera);
stopButton.addEventListener('click', stopCamera);
window.addEventListener('beforeunload', stopCamera);

loadDetectionModel();
