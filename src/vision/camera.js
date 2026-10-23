import { createDetector } from './providers/mediapipe.js';
/** A vision provider can be swapped without changing a challenge plugin. */
export async function createVisionCamera(host, type, onObservation) {
  const wrap = document.createElement('div'); wrap.className = 'camera-wrap';
  const video = document.createElement('video');
  video.autoplay = true; video.muted = true; video.playsInline = true;
  const canvas = document.createElement('canvas');
  wrap.append(video, canvas); host.append(wrap);
  let stream = null, detector = null, raf = 0, closed = false;
  const stop = () => {
    closed = true; cancelAnimationFrame(raf);
    stream?.getTracks().forEach(track => track.stop());
    detector?.close(); wrap.remove();
  };
  try {
    // Camera is opened only when this particular plugin is active.
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false, video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }
    });
    if (closed) { stream.getTracks().forEach(t=>t.stop()); return stop; }
    video.srcObject = stream;
    await video.play();
    detector = await createDetector(type);
    if (closed) return stop;
    const context = canvas.getContext('2d');
    let previousFrame = -1;
    const render = () => {
      if (closed) return;
      if (video.readyState >= 2 && video.currentTime !== previousFrame) {
        previousFrame = video.currentTime;
        try {
          const result = detector.detectForVideo(video, performance.now());
          const landmarks = result.landmarks?.[0] ?? null;
          canvas.width = video.videoWidth; canvas.height = video.videoHeight;
          context.clearRect(0,0,canvas.width,canvas.height);
          if (landmarks) {
            context.fillStyle = '#65e5c6';
            for (const point of landmarks) {
              context.beginPath(); context.arc(point.x*canvas.width,point.y*canvas.height,3,0,Math.PI*2); context.fill();
            }
          }
          onObservation({ landmarks, at: performance.now() });
        } catch (error) { console.error('Inference error:',error); }
      }
      raf = requestAnimationFrame(render);
    };
    raf = requestAnimationFrame(render);
    return stop;
  } catch (err) { stop(); throw err; }
}
