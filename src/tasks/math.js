import { createVisionCamera } from '../vision/camera.js';
import { estimateFingers } from '../vision/geometry.js';
function problem() {
  const answer = 1 + Math.floor(Math.random()*4); // keep range 1..4 for demo vision
  const a = Math.floor(Math.random()*(answer+1));
  return { label: `${a} + ${answer-a}`, answer };
}
function paragraph(parent, text, cls='') { const p=document.createElement('p'); p.className=cls; p.textContent=text; parent.append(p); return p; }
function mathPlugin(type, title, mode) {
  return {
    type, title, group: 'Math', defaultConfig: { questions: 2 },
    description: mode==='finger' ? 'Show 1–4 fingers to the camera (experimental)' : 'Answer arithmetic questions using on-screen buttons',
    async mount({host,config,onComplete,onProgress}) {
      const goal = Math.max(1, Math.min(20, Number(config.questions)||2));
      const questionEl=paragraph(host,'','question'); const status=paragraph(host,'');
      let done=0, current=problem(), locked=false, cameraStop=null, active=true;
      let observed=-1, stableAt=0, requireReset=false;
      const render=() => { questionEl.textContent=`${current.label} = ?`; status.textContent=`Correct: ${done}/${goal}`; onProgress(`${done}/${goal} answers`); };
      const submit=(value) => {
        if (locked || !active) return;
        if (value !== current.answer) { status.textContent=`Not quite — try again! (${done}/${goal})`; return; }
        done++;
        if (done >= goal) { locked=true; onComplete(); return; }
        current = problem(); render();
      };
      render();
      if (mode === 'keyboard') {
        const keys = document.createElement('div'); keys.className='answer-row';
        for (let n=1;n<=4;n++) {
          const b=document.createElement('button'); b.className='answer-btn'; b.textContent=String(n);
          b.addEventListener('click',()=>submit(n)); keys.append(b);
        }
        host.append(keys);
      } else {
        paragraph(host,'Hold up your answer (1–4 fingers) for about one second. Close your hand before the next question.');
        const visionStatus=paragraph(host,'Loading camera/model...','muted');
        try {
          cameraStop=await createVisionCamera(host,'hand',({landmarks,at})=>{
            const fingers=landmarks?estimateFingers(landmarks):null;
            if (requireReset) {
              if (fingers===0 || fingers===null) { requireReset=false; observed=-1; stableAt=at; }
              visionStatus.textContent='Close your hand before the next question'; return;
            }
            visionStatus.textContent=fingers===null?'No hand detected':`Detected: ${fingers} fingers`;
            if (fingers!==observed) { observed=fingers; stableAt=at; }
            if (fingers!==null && fingers>=1 && fingers<=4 && at-stableAt>900) {
              submit(fingers); requireReset=true;
            }
          });
        } catch(error) {
          visionStatus.textContent=`Could not load camera/model: ${error.message}. Try Keyboard Math instead.`;
        }
      }
      return () => { active=false; cameraStop?.(); };
    }
  };
}
export const keyboardMath = mathPlugin('math-keyboard','Keyboard Math','keyboard');
export const fingerMath = mathPlugin('finger-math','Finger Math','finger');
