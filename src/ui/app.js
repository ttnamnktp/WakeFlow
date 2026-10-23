import { TaskRegistry } from '../core/task_registry.js';
import { MissionEngine } from '../core/mission_engine.js';
import { AlarmSound, DemoAlarmScheduler } from '../core/alarm_clock.js';
import { keyboardMath, fingerMath } from '../tasks/math.js';
import { squat, pushup } from '../tasks/exercise.js';
import { tapChallenge } from '../tasks/tap.js';

const $=id=>document.getElementById(id);
const registry=new TaskRegistry();
[keyboardMath,fingerMath,squat,pushup,tapChallenge].forEach(p=>registry.register(p));
const sound=new AlarmSound();
const scheduler=new DemoAlarmScheduler();
const STORE_KEY='wakeflow:v1:settings';
const defaultTasks=()=>[
  {type:'math-keyboard',config:{questions:2}},
  {type:'tap',config:{repetitions:3}}
];
function load() {
  try {
    const saved=JSON.parse(localStorage.getItem(STORE_KEY));
    if(!saved || !Array.isArray(saved.tasks)) return {time:'07:00',tasks:defaultTasks()};
    return {time:saved.time??'07:00',tasks:saved.tasks.filter(t=>registry.list().some(p=>p.type===t.type))};
  } catch {return {time:'07:00',tasks:defaultTasks()};}
}
let settings=load(), mission=null, cleanup=null, stageToken=0, scheduledTasks=null;
$('alarm-time').value=settings.time;
function persist(){settings.time=$('alarm-time').value; localStorage.setItem(STORE_KEY,JSON.stringify(settings));}
function createButton(text,onClick,css=''){
  const b=document.createElement('button');b.textContent=text;b.className=css;b.addEventListener('click',onClick);return b;
}
function renderTaskList() {
  const host=$('chosen-tasks');host.replaceChildren();
  $('task-total').textContent=`${settings.tasks.length} challenges`;
  settings.tasks.forEach((task,i)=>{
    const plug=registry.get(task.type);
    const line=document.createElement('div');line.className='chosen';
    const idx=document.createElement('span');idx.className='index';idx.textContent=`${String(i+1).padStart(2,'0')}`;
    const main=document.createElement('div');main.className='chosen-main';
    const label=document.createElement('div');label.className='chosen-name';label.textContent=plug.title;
    const detail=document.createElement('label');detail.className='chosen-detail';
    detail.textContent=(task.type==='math-keyboard'||task.type==='finger-math'?'Questions: ':'Repetitions: ');
    const input=document.createElement('input');input.type='number';input.min='1';input.max=task.type.includes('math')?'20':'100';
    const field=task.type.includes('math')?'questions':'repetitions';
    input.value=task.config[field]??2;
    input.addEventListener('change',()=>{task.config[field]=Math.max(1,Math.min(Number(input.max),Number(input.value)||1));input.value=task.config[field];persist();});
    detail.append(input);main.append(label,detail);
    const order=document.createElement('div');order.className='order-controls';
    const up=createButton('↑',()=>{[settings.tasks[i],settings.tasks[i-1]]=[settings.tasks[i-1],settings.tasks[i]];persist();renderTaskList();});
    const down=createButton('↓',()=>{[settings.tasks[i],settings.tasks[i+1]]=[settings.tasks[i+1],settings.tasks[i]];persist();renderTaskList();});
    up.disabled=i===0;down.disabled=i===settings.tasks.length-1;order.append(up,down);
    const remove=createButton('×',()=>{settings.tasks.splice(i,1);persist();renderTaskList();},'remove-task');
    line.append(idx,main,order,remove);host.append(line);
  });
}
function renderCatalog(){
  for(const plugin of registry.list()){
    const b=createButton(`+ ${plugin.title}`,()=>{
      settings.tasks.push({type:plugin.type,config:structuredClone(plugin.defaultConfig)});
      persist();renderTaskList();
    });
    const small=document.createElement('small');small.textContent=plugin.description;b.append(small);$('catalog').append(b);
  }
}
function notice(message){$('mission-message').hidden=false;$('mission-message').textContent=message;}
function hideNotice(){$('mission-message').hidden=true;}
function setDisplay(title,desc,state){$('mission-title').textContent=title;$('mission-desc').textContent=desc;$('mission-state').textContent=state;}
function stopCurrent(){stageToken++; const fn=cleanup;cleanup=null;fn?.();}
async function launchCurrentTask(){
  stopCurrent();
  const token=stageToken, snap=mission.snapshot();
  $('progress-fill').style.width=`${Math.round(snap.index/snap.total*100)}%`;
  $('step-line').textContent=`${snap.index+1} / ${snap.total} challenges`;
  const task=snap.current, plugin=registry.get(task.type);
  setDisplay(plugin.title,'Complete this challenge to move to the next one.','Alarm ringing');
  const host=$('challenge-host');host.replaceChildren();
  let reported=false;
  const context={
    host,config:structuredClone(task.config),
    onProgress:txt=>{if(token===stageToken)$('mission-desc').textContent=`Progress: ${txt}`;},
    onComplete:()=>{
      if(reported || token!==stageToken) return;
      reported=true;
      stopCurrent();
      mission.completeCurrent();
      if(mission.status==='completed')finishMission();
      else launchCurrentTask();
    }
  };
  try {
    const fn=await plugin.mount(context);
    if(token!==stageToken) fn?.(); else cleanup=fn;
  } catch(err) {
    if(token===stageToken)notice(`Challenge ${plugin.title} failed: ${err.message}. Use Emergency stop and try again.`);
  }
}
function finishMission(){
  stopCurrent();sound.stop();$('emergency').hidden=true;
  $('challenge-host').replaceChildren();$('progress-fill').style.width='100%';
  $('step-line').textContent=`${mission.tasks.length} / ${mission.tasks.length} challenges`;
  setDisplay('You’re awake! 🎉','You completed every challenge.','Alarm dismissed');
  notice('All challenges completed. Alarm dismissed.');
}
async function beginAlarm(tasks){
  scheduler.cancel();$('scheduled').textContent='Alarm is ringing.';
  if(mission?.status==='running'){notice('A challenge sequence is already running.');return;}
  if(!tasks.length){alert('Select at least one challenge.');return;}
  hideNotice();$('emergency').hidden=false;
  mission=new MissionEngine(tasks);mission.start();
  sound.start().catch(()=>notice('Your browser blocked audio. Interact with this page to enable sound.'));
  await launchCurrentTask();
}
$('save').addEventListener('click',()=>{persist();$('scheduled').textContent='Settings saved in this browser.';});
$('try-now').addEventListener('click',async()=>{
  if(mission?.status==='running')return;
  persist();
  // Unlock audio within a user gesture (browser autoplay requirement).
  try{await sound.unlock();}catch{}
  await beginAlarm(structuredClone(settings.tasks));
});
$('arm').addEventListener('click',async()=>{
  if(!settings.tasks.length){alert('Select at least one challenge.');return;}
  persist();
  try{await sound.unlock();}catch{}
  scheduledTasks=structuredClone(settings.tasks);
  try{
    const next=scheduler.arm(settings.time,()=>beginAlarm(scheduledTasks));
    $('scheduled').textContent=`Scheduled for ${next.toLocaleString('en-GB')} — keep this browser tab open and your device awake. Select Set alarm again to reschedule.`;
  }catch(err){$('scheduled').textContent=`Could not schedule alarm: ${err.message}`;}
});
$('emergency').addEventListener('click',()=>{
  if(!confirm('Stop the alarm without completing challenges? Use this when necessary.'))return;
  stopCurrent();mission?.abort();sound.stop();scheduler.cancel();
  $('emergency').hidden=true;$('challenge-host').replaceChildren();
  setDisplay('Emergency stop','You can try again whenever you are ready.','Canceled');
  notice('The challenge sequence was stopped manually.');
});
window.addEventListener('beforeunload',()=>{scheduler.cancel();sound.stop();stopCurrent();});
renderCatalog();renderTaskList();
