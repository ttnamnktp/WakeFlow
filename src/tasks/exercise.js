import { createVisionCamera } from '../vision/camera.js';
import { RepCounter, estimateExerciseAngle } from '../vision/geometry.js';
export function exercisePlugin(type,title,low,high) {
  return {
    type,title,group:'Exercise', description: 'Count repetitions using pose estimation (experimental)',
    defaultConfig: { repetitions: 3 },
    async mount({host,config,onComplete,onProgress}) {
      const target = Math.max(1,Math.min(100,Number(config.repetitions)||3));
      const counter = new RepCounter({low,high,minFrames:3});
      const info = document.createElement('p'); info.className='question';
      const hint=document.createElement('p'); hint.textContent='Position your camera for a clear side view of your full body. Reach both ends of each movement.';
      const status=document.createElement('p'); status.className='muted'; status.textContent='Opening camera...';
      host.append(info,hint,status);
      const render=angle=>{
        info.textContent=`${counter.count} / ${target} reps`;
        status.textContent=Number.isFinite(angle)?`Joint angle: ${Math.round(angle)}° · ${counter.phase}`:'Required joints are not visible';
        onProgress(`${counter.count}/${target} reps`);
      };
      render(NaN);
      let stopped=false, cleanup=null;
      try {
        cleanup = await createVisionCamera(host,'pose',({landmarks})=>{
          if (!landmarks || stopped) { if(!stopped) render(NaN); return; }
          const angle=estimateExerciseAngle(landmarks,type);
          if (Number.isFinite(angle)) counter.update(angle);
          render(angle);
          if (counter.count>=target) { stopped=true; onComplete(); }
        });
      } catch(error) { status.textContent=`Camera/model error: ${error.message}`; }
      return () => { stopped=true; cleanup?.(); };
    }
  };
}
export const squat = exercisePlugin('squat','Squat',105,155);
export const pushup = exercisePlugin('pushup','Push-ups',95,155);
