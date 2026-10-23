import test from 'node:test';
import assert from 'node:assert/strict';
import { TaskRegistry } from '../src/core/task_registry.js';
import { MissionEngine } from '../src/core/mission_engine.js';
import { nextAlarmTime } from '../src/core/alarm_clock.js';
import { RepCounter, jointAngle, estimateFingers } from '../src/vision/geometry.js';

test('registry accepts modules, rejects duplicates',()=>{
  const r=new TaskRegistry().register({type:'math',mount:()=>{}});
  assert.equal(r.get('math').type,'math');
  assert.throws(()=>r.register({type:'math',mount:()=>{}}));
  assert.throws(()=>r.get('ghost'));
});
test('mission advances in order and cannot skip finished or duplicate',()=>{
  const engine=new MissionEngine([{type:'math'},{type:'squat'}]);
  assert.equal(engine.completeCurrent(),false);
  engine.start();assert.equal(engine.snapshot().index,0);
  assert.equal(engine.completeCurrent(),true);assert.equal(engine.snapshot().index,1);
  assert.equal(engine.completeCurrent(),true);assert.equal(engine.status,'completed');
  assert.equal(engine.completeCurrent(),false);
});
test('abort terminates mission',()=>{
  const engine=new MissionEngine([{type:'math'}]);engine.start();engine.abort();
  assert.equal(engine.completeCurrent(),false);
});
test('alarm today vs next day',()=>{
  const morning=new Date(2026,9,22,6,0,0);
  const today=nextAlarmTime('07:00',morning);
  assert.equal(today.getDate(),22);assert.equal(today.getHours(),7);
  const tomorrow=nextAlarmTime('07:00',new Date(2026,9,22,8,0,0));
  assert.equal(tomorrow.getDate(),23);
});
test('angle around a straight and bent knee',()=>{
  assert.ok(Math.abs(jointAngle({x:0,y:0},{x:1,y:0},{x:2,y:0})-180)<0.1);
  assert.ok(Math.abs(jointAngle({x:0,y:0},{x:1,y:0},{x:1,y:1})-90)<0.1);
});
test('rep counter only counts complete down/up cycle',()=>{
  const counter=new RepCounter({low:105,high:155,minFrames:2});
  for (const x of [170,170,90,92,80,80,160,165,170]) counter.update(x);
  assert.equal(counter.count,1);
  for (const x of [170,175,165]) counter.update(x);
  assert.equal(counter.count,1);
  for (const x of [80,90,170,175]) counter.update(x);
  assert.equal(counter.count,2);
});
test('no landmarks, no fingers',()=>assert.equal(estimateFingers(null),null));
