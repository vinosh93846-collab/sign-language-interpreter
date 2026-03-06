let model;
const labels = ["HELLO", "NO", "YES"];
const SEQ_LEN = 20;

let sequence = [];
let lastWord = "";
let stableCount = 0;

console.log("app.js loaded");

// -------------------- LOAD MODEL --------------------
async function loadModel() {
  model = await tf.loadGraphModel("tfjs_model/model.json");
  console.log("Model loaded");
}
loadModel();

// -------------------- MEDIAPIPE SETUP --------------------
const video = document.getElementById("video");

const hands = new Hands({
  locateFile: file =>
    `https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240/${file}`
});

hands.setOptions({
  maxNumHands: 1,
  minDetectionConfidence: 0.7,
  minTrackingConfidence: 0.7
});

hands.onResults(onResults);

// -------------------- NORMALIZATION --------------------
function normalizeLandmarks(landmarks) {
  const wrist = landmarks[0];

  let translated = landmarks.map(p => [
    p[0] - wrist[0],
    p[1] - wrist[1],
    p[2] - wrist[2]
  ]);

  let maxDist = 0;
  translated.forEach(p => {
    const d = Math.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2);
    if (d > maxDist) maxDist = d;
  });

  return translated.map(p => [
    p[0] / maxDist,
    p[1] / maxDist,
    p[2] / maxDist
  ]);
}

// -------------------- CAMERA START (IMPORTANT) --------------------
async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: 640, height: 480 }
  });

  video.srcObject = stream;
  await video.play();

  async function frameLoop() {
    await hands.send({ image: video });
    requestAnimationFrame(frameLoop);
  }

  frameLoop();
}

startCamera();


// -------------------- RESULTS HANDLER --------------------
function onResults(results) {
  console.log("onResults called");

  if (!results.multiHandLandmarks) {
    console.log("No hand detected");
    return;
  }

  console.log("Hand detected");

  const rawLandmarks = results.multiHandLandmarks[0].map(lm => [
    lm.x,
    lm.y,
    lm.z
  ]);

  const normalized = normalizeLandmarks(rawLandmarks);
  const landmarks = normalized.flat();

  sequence.push(landmarks);
  if (sequence.length > SEQ_LEN) sequence.shift();

  console.log("Frames in buffer:", sequence.length);

  if (sequence.length === SEQ_LEN && model) {
    predict();
  }
}

// -------------------- PREDICTION --------------------
function predict() {
  const input = tf.tensor(sequence).reshape([1, SEQ_LEN, 63]);
  const output = model.predict(input);
  const scores = output.dataSync();

  const maxIndex = scores.indexOf(Math.max(...scores));
  const confidence = scores[maxIndex];

  tf.dispose([input, output]);

  console.log("Pred:", labels[maxIndex], confidence.toFixed(2));

  if (confidence > 0.6) {
    const word = labels[maxIndex];

    if (word === lastWord) {
      stableCount++;
    } else {
      stableCount = 0;
      lastWord = word;
    }

    if (stableCount > 6) {
      showResult(word);
      stableCount = 0;
    }
  }
}

// -------------------- OUTPUT + AUDIO --------------------
function showResult(word) {
  document.getElementById("output").innerText = word;

  speechSynthesis.cancel();
  speechSynthesis.speak(new SpeechSynthesisUtterance(word));
}
