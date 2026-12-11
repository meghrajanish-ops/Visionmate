// speech.js — VisionMate Role 2: speech + alert logic
// Expects COCO-SSD style predictions: { class, score, bbox: [x, y, width, height] }

// ---------- Priority levels ---------
const DANGER = 3;   // vehicles, sharp objects
const OBSTACLE = 2; // things you can bump into
const INFO = 1;     // everything else

const DANGER_LIST = ['car', 'truck', 'bus', 'motorcycle', 'bicycle', 'train', 'knife', 'scissors', 'fire hydrant'];
const OBSTACLE_LIST = ['person', 'chair', 'couch', 'bed', 'dining table', 'bench', 'potted plant', 'suitcase', 'backpack', 'dog', 'cat'];

// Cooldown (ms) so the same alert is not repeated constantly
const COOLDOWN = { [DANGER]: 2000, [OBSTACLE]: 4000, [INFO]: 8000 };
const SCENE_COOLDOWN = 10000;

const lastSpoken = new Map(); // key -> timestamp
let lastSceneTime = 0;
let currentPriority = 0;

// ---------- Helpers ----------
const NAMES = {
  'dining table': 'table',
  'cell phone': 'phone',
  'bottle': 'water bottle',
  'tv': 'television',
  'potted plant': 'plant'
};
const friendly = (label) => NAMES[label] || label;
const article = (word) => (/^[aeiou]/i.test(word) ? 'an ' : 'a ') + word;

function joinList(items) {
  if (items.length <= 1) return items.join('');
  return items.slice(0, -1).join(', ') + ' and ' + items[items.length - 1];
}

function getPriority(label) {
  if (DANGER_LIST.includes(label)) return DANGER;
  if (OBSTACLE_LIST.includes(label)) return OBSTACLE;
  return INFO;
}

// Feature 1: position phrase from the box centre (left / centre / right)
function getPosition(bbox, videoWidth) {
  const [x, , w] = bbox;
  const ratio = (x + w / 2) / videoWidth;
  if (ratio < 0.2) return 'on your left';
  if (ratio < 0.4) return 'slightly to your left';
  if (ratio <= 0.6) return 'directly ahead';
  if (ratio <= 0.8) return 'slightly to your right';
  return 'on your right';
}

// Rough closeness: how much of the frame the box fills
function isClose(bbox, videoWidth, videoHeight) {
  const [, , w, h] = bbox;
  return (w * h) / (videoWidth * videoHeight) > 0.3;
}

function describe(pred, videoWidth, videoHeight) {
  return {
    label: pred.class,
    name: friendly(pred.class),
    priority: getPriority(pred.class),
    position: getPosition(pred.bbox, videoWidth),
    close: isClose(pred.bbox, videoWidth, videoHeight),
    area: pred.bbox[2] * pred.bbox[3]
  };
}

// ---------- Speaking ----------
let activeUtterance = null;

export function speak(text, priority = INFO) {
  if (!('speechSynthesis' in window)) return;

  // Don't let low-priority speech interrupt something more important
  if (speechSynthesis.speaking || speechSynthesis.pending) {
    if (priority <= currentPriority) return;
    speechSynthesis.cancel();
  }

  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = 'en-US';
  utterance.rate = 1;

  // Only reset the priority if this utterance is still the current one,
  // so a cancelled older utterance can't wipe the priority of a newer one.
  const finish = () => {
    if (activeUtterance === utterance) {
      activeUtterance = null;
      currentPriority = 0;
    }
  };
  utterance.onend = finish;
  utterance.onerror = finish;

  activeUtterance = utterance;
  currentPriority = priority;
  speechSynthesis.speak(utterance);

  // Vibration backup for danger alerts
  if (priority === DANGER && navigator.vibrate) {
    navigator.vibrate([200, 100, 200]);
  }
}

// Call once from a click handler (e.g. "Start camera") so browsers allow speech later.
export function unlockSpeech() {
  if (!('speechSynthesis' in window)) return;
  const silent = new SpeechSynthesisUtterance(' ');
  silent.volume = 0;
  speechSynthesis.speak(silent);
}

// Call when the camera stops: silence everything and reset alert state.
export function stopSpeaking() {
  if ('speechSynthesis' in window) speechSynthesis.cancel();
  activeUtterance = null;
  currentPriority = 0;
  lastSpoken.clear();
  lastSceneTime = 0;
}

function cooledDown(key, priority) {
  const now = Date.now();
  if (now - (lastSpoken.get(key) || 0) < COOLDOWN[priority]) return false;
  lastSpoken.set(key, now);
  return true;
}

// Feature 3: natural description of the whole scene
function describeScene(labels) {
  const set = new Set(labels);
  let place = null;

  if (set.has('dining table') && (set.has('laptop') || set.has('book'))) place = 'study table';
  else if (set.has('dining table')) place = 'table';
  else if (set.has('bed')) place = 'bedroom';
  else if (set.has('couch') || set.has('tv')) place = 'living room';
  else if (set.has('refrigerator') || set.has('oven') || set.has('sink')) place = 'kitchen';

  const placeLabels = ['dining table', 'bed', 'couch', 'refrigerator', 'oven', 'sink'];
  const rest = [...set]
    .filter((l) => !placeLabels.includes(l))
    .slice(0, 4)
    .map(friendly)
    .map(article);

  if (place && rest.length) return `You are looking at ${article(place)} with ${joinList(rest)}.`;
  if (place) return `You are looking at ${article(place)}.`;
  if (rest.length) return `I can see ${joinList(rest)}.`;
  return null;
}

// ---------- Main entry point (call this from main.js) ----------
export function handleDetections(predictions, videoWidth, videoHeight) {
  const items = predictions
    .filter((p) => p.score >= 0.6)
    .map((p) => describe(p, videoWidth, videoHeight))
    .sort((a, b) => b.priority - a.priority || b.area - a.area);

  if (!items.length) return;
  const top = items[0];

  // Feature 2: important things first, one at a time
  if (top.priority === DANGER || (top.priority === OBSTACLE && top.close)) {
    const key = `${top.label}-${top.position}`;
    if (!cooledDown(key, top.priority)) return;

    const prefix = top.priority === DANGER ? 'Warning! ' : '';
    const near = top.close ? ', very close' : '';
    const sentence = `${article(top.name)} ${top.position}${near}.`;
    speak(prefix + sentence.charAt(0).toUpperCase() + sentence.slice(1), top.priority);
    return;
  }

  // Otherwise give a calm summary of the scene now and then
  const now = Date.now();
  if (now - lastSceneTime < SCENE_COOLDOWN) return;

  const scene = describeScene(items.map((i) => i.label));
  if (scene) {
    lastSceneTime = now;
    speak(scene, INFO);
  }
}