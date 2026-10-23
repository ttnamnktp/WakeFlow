/** Default model backend. Swap this provider for TF.js, ONNX Runtime, etc.
 * Contract: createDetector(kind) -> { detectForVideo(video,timestamp), close() }.
 * The camera UI and task plugins do not depend on MediaPipe imports.
 */
const CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304";
const MODEL = {
  pose: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
  hand: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
};
export async function createDetector(kind) {
  if (!(kind in MODEL)) throw new Error(`Unknown vision model kind: ${kind}`);
  const module = await import(`${CDN}/vision_bundle.mjs`);
  const vision = module.default ?? module;
  const fileset = await vision.FilesetResolver.forVisionTasks(`${CDN}/wasm`);
  const Detector = kind === 'pose' ? vision.PoseLandmarker : vision.HandLandmarker;
  return Detector.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL[kind], delegate: 'CPU' },
    runningMode: 'VIDEO',
    ...(kind === 'pose' ? { numPoses: 1 } : { numHands: 1 })
  });
}
