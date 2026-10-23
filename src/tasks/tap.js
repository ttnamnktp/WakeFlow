/** Fake-free non-ML task, useful to test sequencing when camera is unavailable. */
export const tapChallenge = {
  type:'tap',title:'Tap Challenge',group:'Demo',description:'Test challenge sequences without using a camera',
  defaultConfig:{repetitions:3},
  mount({host,config,onComplete,onProgress}) {
    let count=0; const goal=Math.max(1,Number(config.repetitions)||3);
    const counter=document.createElement('p');counter.className='question';
    const button=document.createElement('button');button.textContent='Tap to complete';
    host.append(counter,button);
    const render=()=>{counter.textContent=`${count}/${goal} taps`;onProgress(`${count}/${goal} taps`);};render();
    button.addEventListener('click',()=>{count++;render();if(count>=goal)onComplete();});
    return ()=>{};
  }
};
