// Cross-page lock, persisted pending markers, and guarded command dispatch.
const planLockKey='island-practice-plan-pending-v1', roomLockKey='island-practice-room-v1', trainLockKey='island-practice-train-pending-v1', skillLockKey='island-practice-skill-spend-pending-v1', singleSkillKey='island-practice-single-skill-pending-v1', legacySkillEpochKey='island-practice-legacy-skill-epoch-v1', manualResetNoticeKey='island-practice-reset-notice-v1', raceLockKey='island-practice-race-pending-v1';


// Authenticate the public room identity and require explicit API capability.
const operationKey='island-practice-operation-pending-v1';
const operationRoutes=new Set(['/api/action','/api/auto-step','/api/event','/api/resolve-event','/api/reset','/api/build','/api/friend-outing','/api/clinic','/api/finish-episode']);
// Helper support does not migrate scoped user entry points.
const operationSupportedRoutes=new Set([...operationRoutes,'/api/race-conflict','/api/buy-skill','/api/recommend','/api/finish-plan','/api/plan-submit','/api/plan-cancel','/api/race-accept','/api/race-cancel','/api/evolve']);
function pendingOperation(){try{return localStorage.getItem(operationKey)!==null}catch(_){return true}}
async function operationInfo(){const r=await timedFetch('/api/room-info',{cache:'no-store',headers:{'X-Room-Token':token}});if(!r.ok)throw Error('Room identity unavailable');return await timedJson(r)}
async function operationRoom(){const info=await operationInfo();if(!info||info.durable!==true||info.durable_operation_api!==true||typeof info.storage_id!=='string'||!/^[0-9a-f]{32}$/.test(info.storage_id))throw Error('Durable operation capability or room identity unavailable');return info.storage_id}
async function operationEnabled(){const info=await operationInfo();if(info.durable===false)return false;if(info.durable!==true||info.durable_operation_api!==true)throw Error('Durable operation capability unavailable');if(typeof info.storage_id!=='string'||!/^[0-9a-f]{32}$/.test(info.storage_id))throw Error('Room identity unavailable');return info.storage_id}
function operationRecord(){const raw=localStorage.getItem(operationKey);if(raw===null)return null;let p;try{p=JSON.parse(raw)}catch(_){throw Error('Invalid pending operation')}if(!p||typeof p.room!=='string'||!/^[0-9a-f]{32}$/.test(p.room)||typeof p.operation_id!=='string'||!p.operation_id||typeof p.expected_game_id!=='string'||!p.expected_game_id||!Number.isSafeInteger(p.expected_revision)||!operationSupportedRoutes.has(p.route)||!p.body||typeof p.body!=='object'||Array.isArray(p.body))throw Error('Invalid pending operation');return {raw,p}}
// Match durable.py _json: sorted keys, compact ASCII JSON, integral bodies.
function operationCanonical(v){if(v===null||typeof v==='boolean')return JSON.stringify(v);if(typeof v==='number'){if(!Number.isSafeInteger(v))throw Error('Unsupported operation number');return JSON.stringify(v)}if(typeof v==='string')return JSON.stringify(v).replace(/[\u007f-\uffff]/g,c=>'\\u'+c.charCodeAt(0).toString(16).padStart(4,'0'));if(Array.isArray(v))return '['+v.map(operationCanonical).join(',')+']';if(v&&Object.getPrototypeOf(v)===Object.prototype)return '{'+Object.keys(v).sort((a,b)=>{const x=Array.from(a,c=>c.codePointAt(0)),y=Array.from(b,c=>c.codePointAt(0));for(let i=0;i<Math.min(x.length,y.length);i++)if(x[i]!==y[i])return x[i]-y[i];return x.length-y.length}).map(k=>operationCanonical(k)+':'+operationCanonical(v[k])).join(',')+'}';throw Error('Unsupported operation body')}
async function operationDigest(value){if(!globalThis.crypto?.subtle)throw Error('Operation digest unavailable');const data=new TextEncoder().encode(operationCanonical(value));return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),x=>x.toString(16).padStart(2,'0')).join('')}
// Reject identity-only and malformed state before clearing a durable marker.
function operationStateShape(s){const g=s?.game;return !!s&&typeof s==='object'&&!Array.isArray(s)&&!!g&&typeof g==='object'&&!Array.isArray(g)&&Number.isSafeInteger(g.turn)&&['hp','max_hp','mood','score','skill_pt','passed'].every(k=>typeof g[k]==='number'&&Number.isFinite(g[k]))&&['stats','caps'].every(k=>Array.isArray(g[k])&&g[k].length===5&&g[k].every(Number.isFinite))&&['skills','legacies','inheritance','guests','conditions','log'].every(k=>Array.isArray(g[k]))&&['aptitudes','hints'].every(k=>g[k]&&typeof g[k]==='object'&&!Array.isArray(g[k]))&&typeof s.game_id==='string'&&!!s.game_id&&Number.isSafeInteger(s.state_revision)&&s.state_revision>=0}
// Ordinary routes require a complete state. Business routes must register their own
// read-only route validator before submission or recovery can clear a marker.
function requireFinishBody(route,body){
 if(route==='/api/finish-episode'&&(!body||Object.getPrototypeOf(body)!==Object.prototype||Object.keys(body).length!==0))throw Error('Finish episode body invalid');
}
function operationResponseState(p,response){
 if(!operationRoutes.has(p.route))throw Error('Business route validator not ready');
 if(!operationStateShape(response))throw Error('Operation state malformed');
 if(p.route==='/api/clinic'&&(!Number.isSafeInteger(p.expected_revision+1)||response.state_revision!==p.expected_revision+1||response.game_id!==p.expected_game_id))throw Error('Clinic result revision unknown');
 if(p.route==='/api/finish-episode'&&(!Number.isSafeInteger(p.expected_revision+1)||response.state_revision!==p.expected_revision+1||response.game_id!==p.expected_game_id||response.game.done!==true||response.game.final_shop!==false))throw Error('Finish episode result unknown');
 return response;
}
// The dedicated callers own these routes; the legacy post path remains closed.
const operationSpecialRoutes=new Set(['/api/buy-skill','/api/evolve','/api/plan-submit','/api/race-accept']);
function operationPlanValidatorRegistered(route,validator){return route==='/api/plan-submit'&&typeof validatePlanOperation==='function'&&validator===validatePlanOperation}
function operationRaceValidatorRegistered(route,validator){return route==='/api/race-accept'&&typeof validateRaceOperation==='function'&&validator===validateRaceOperation}
function operationSpecialBody(p){
 const b=p.body,id=x=>typeof x==='string'&&/^[A-Za-z0-9_-]{1,128}$/.test(x);
 if(!b||b.game_id!==p.expected_game_id||!id(b.game_id))throw Error('Business identity invalid');
 if(p.route==='/api/buy-skill'){
  if(Object.keys(b).sort().join(',')!=='game_id,name,purchase_id'||!id(b.purchase_id)||typeof b.name!=='string'||!b.name)throw Error('Purchase body invalid');
 }else if(p.route==='/api/evolve'){
  if(Object.keys(b).sort().join(',')!=='action_id,evolution_revision,game_id,state_revision,target_id'||!id(b.action_id)||b.state_revision!==p.expected_revision||typeof b.evolution_revision!=='string'||!/^[0-9a-f]{64}$/.test(b.evolution_revision)||typeof b.target_id!=='string'||!/^[0-9]{1,32}$/.test(b.target_id))throw Error('Evolution body invalid');
 }else if(p.route==='/api/plan-submit'){
  if(!operationPlanValidatorRegistered(p.route,validatePlanOperation)||Object.keys(b).sort().join(',')!=='choices,game_id,id'||!id(b.id)||!Array.isArray(b.choices)||b.choices.length>6||b.choices.some(c=>!c||Object.keys(c).sort().join(',')!=='branch,type'||!Number.isInteger(c.type)||c.type<0||c.type>5||typeof c.branch!=='boolean'))throw Error('Plan body invalid');
 }else if(p.route==='/api/race-accept'){
  if(!operationRaceValidatorRegistered(p.route,validateRaceOperation)||Object.keys(b).sort().join(',')!=='action_id,expected_attempt_version,game_id,race_id'||!id(b.action_id)||typeof b.race_id!=='string'||!/^turn:[0-9]+$/.test(b.race_id)||!Number.isInteger(b.expected_attempt_version)||b.expected_attempt_version<1||b.expected_attempt_version>6)throw Error('Race body invalid');
 }else throw Error('Business route validator not ready');
}
// Pure: consumes only already-read evidence and performs no side effects.
function validateSpecialOperation(p,response,business){
 operationSpecialBody(p);
 if(p.route==='/api/buy-skill'){
  const r=business?.skill_purchase;
  if(!Number.isSafeInteger(p.expected_revision+1)||!operationStateShape(response)||response.state_revision!==p.expected_revision+1||!r||r.purchase_id!==p.body.purchase_id||r.game_id!==p.body.game_id||r.name!==p.body.name||r.status!=='committed'||r.current_game!==true||!operationStateShape(r.result)||r.result.game_id!==response.game_id||r.result.state_revision!==response.state_revision||!operationGameEqual(r.result.game,response.game))throw Error('Purchase receipt unknown');
  return {status:'committed',state:response,business:r};
 }
 const r=response?.evolution_action;
 if(!r||r.action_id!==p.body.action_id||r.game_id!==p.body.game_id||!operationGameEqual(r.payload,p.body)||!['committed','rejected'].includes(r.status))throw Error('Evolution receipt unknown');
 if(r.status==='rejected')return {status:'rejected',state:null,business:r};
 if(!Number.isSafeInteger(p.expected_revision+1)||!operationStateShape(response.state)||response.state.state_revision!==p.expected_revision+1||r.state_revision!==response.state.state_revision||r.result?.status!=='evolved'||r.result.target_id!==p.body.target_id)throw Error('Evolution state unknown');
 return {status:'committed',state:response.state,business:r};
}
// Compare all game values; object key order and asynchronous top-level fields are immaterial.
function operationGameEqual(a,b){if(a===b)return true;if(!a||!b||typeof a!=='object'||typeof b!=='object'||Array.isArray(a)!==Array.isArray(b))return false;const ak=Object.keys(a).sort(),bk=Object.keys(b).sort();return ak.length===bk.length&&ak.every((k,i)=>k===bk[i]&&operationGameEqual(a[k],b[k]))}
// Only the root game display DTO is specific to a current /api/state read.
function sameEventOperationGame(left,right){
 if(!left||!right||typeof left!=='object'||typeof right!=='object'||Array.isArray(left)||Array.isArray(right))return false;
 const {event_display:_left,...leftBusiness}=left;
 const {event_display:_right,...rightBusiness}=right;
 return operationGameEqual(leftBusiness,rightBusiness);
}
function sameOperationSnapshot(left,right){
 return typeof left?.game_id==='string'&&!!left.game_id&&left.game_id===right?.game_id&&
  Number.isSafeInteger(left.state_revision)&&left.state_revision>=0&&left.state_revision===right.state_revision&&
  sameEventOperationGame(left.game,right.game);
}
// The typed result retains the original response and the independently read state.
async function queryOperationResultLocked(){
 const saved=operationRecord();if(!saved)return null;const {raw,p}=saved;
 requireFinishBody(p.route,p.body);
 if(await operationRoom()!==p.room)throw Error('Room identity changed');
 const bodyDigest=await operationDigest(p.body),digest=await operationDigest([p.route,bodyDigest]);
 const receipt=await rawRequest('/api/operation/status',{operation_id:p.operation_id}),req=receipt?.request;
 if(!receipt||receipt.operation_id!==p.operation_id||receipt.status!=='terminal'||!['success','error'].includes(receipt.outcome)||!req||req.game_id!==p.expected_game_id||req.revision!==p.expected_revision||req.route!==p.route||req.body_digest!==bodyDigest||req.digest!==digest)throw Error('Operation status or identity unknown');
 const special=operationSpecialRoutes.has(p.route);if(!special&&!operationRoutes.has(p.route))throw Error('Business route validator not ready');if(special)operationSpecialBody(p);
 let validated=null;
 if(receipt.outcome==='success'&&special&&p.route!=='/api/plan-submit'&&p.route!=='/api/race-accept'){
  const business=p.route==='/api/buy-skill'?await request('/api/skill-purchase-status',{purchase_id:p.body.purchase_id,game_id:p.body.game_id}):null;
  validated=validateSpecialOperation(p,receipt.response,business);
 }
 const fresh=await request('/api/state');if(!operationStateShape(fresh))throw Error('Current state unavailable');
 if(receipt.outcome==='success'&&p.route==='/api/plan-submit'){const business=await request('/api/plan-status',{id:p.body.id,game_id:p.body.game_id});validated=validatePlanOperation(p,receipt.response,business,fresh)}
 if(receipt.outcome==='success'&&p.route==='/api/race-accept'){const business=await request('/api/race-status',{action_id:p.body.action_id,game_id:p.body.game_id});validated=validateRaceOperation(p,receipt.response,business,fresh)}
 if(receipt.outcome==='error'){
  if(receipt.response!=='operation failed'||receipt.game_id!==p.expected_game_id||fresh.game_id!==p.expected_game_id||fresh.state_revision<p.expected_revision)throw Error('Error state could not be verified');
 }else{
  const responseState=special?validated.state:operationResponseState(p,receipt.response);
  if(p.route==='/api/finish-episode'&&fresh.state_revision!==responseState.state_revision)throw Error('Finish episode state could not be verified');
  if((responseState&&fresh.state_revision===responseState.state_revision&&!sameOperationSnapshot(fresh,responseState))||fresh.game_id!==receipt.game_id||(p.route==='/api/reset'?receipt.game_id===p.expected_game_id:receipt.game_id!==p.expected_game_id)||fresh.state_revision<(responseState?.state_revision??p.expected_revision)||(responseState&&(responseState.game_id!==receipt.game_id||(p.route!=='/api/reset'&&responseState.state_revision<p.expected_revision))))throw Error('Operation state could not be verified');
 }
 const result={type:'operation-result',route:p.route,status:receipt.outcome==='error'?'error':(validated?.status??'committed'),receipt,fresh,...(validated?{business:validated.business}:{})};
 if(localStorage.getItem(operationKey)!==raw)throw Error('Pending operation changed');localStorage.removeItem(operationKey);if(localStorage.getItem(operationKey)!==null)throw Error('Pending operation could not be cleared');
 if(receipt.outcome==='error'){const e=Error('Operation failed; terminal result verified.');e.operationState=fresh;e.operationResult=result;throw e}return result;
}
async function queryOperationLocked(){const result=await queryOperationResultLocked();return result?.fresh??null}
// Caller holds roomLock; the saved body carries any route-specific identifiers.
async function submitOperationResultLocked(route,body,before,expectedRoom){if(!operationRoutes.has(route)&&!operationSpecialRoutes.has(route))throw Error('Unsupported operation route');requireFinishBody(route,body);if(operationSpecialRoutes.has(route)){operationSpecialBody({route,body,expected_game_id:before?.game_id,expected_revision:before?.state_revision});assertActionClear(route)}const room=await operationRoom();if(room!==expectedRoom)throw Error('Room identity changed before submission');if(pendingOperation())throw Error('Operation pending');if(!globalThis.crypto?.randomUUID||!operationStateShape(before))throw Error('Operation identity or revision unknown');if(JSON.stringify(body).includes(token)||/(?:token|secret|password|api[_-]?key)/i.test(JSON.stringify(body)))throw Error('Sensitive operation body cannot be saved');const p={room,operation_id:crypto.randomUUID(),expected_game_id:before.game_id,expected_revision:before.state_revision,route,body};if(!p.operation_id)throw Error('Operation ID unavailable');await operationDigest(body);const raw=JSON.stringify(p);localStorage.setItem(operationKey,raw);if(localStorage.getItem(operationKey)!==raw)throw Error('Pending operation save failed; not sent');try{await rawRequest('/api/operation/execute',{operation_id:p.operation_id,expected_game_id:p.expected_game_id,revision:p.expected_revision,route:p.route,body:p.body})}catch(_){}return await queryOperationResultLocked()}
async function submitOperationLocked(route,body,before,expectedRoom){if(!operationRoutes.has(route))throw Error('Scoped operation requires typed result');return (await submitOperationResultLocked(route,body,before,expectedRoom)).fresh}
async function recoverOperation(){if(!pendingOperation()||busy||watching||planRecoveryBusy||pageClosed)return;const generation=pageGeneration;busy=true;lock();try{let fresh;await roomLock(async()=>{fresh=await queryOperationLocked()});if(!pageClosed&&generation===pageGeneration&&fresh){state=fresh;render(state);error('')}}catch(e){if(e.operationState&&!pageClosed&&generation===pageGeneration){state=e.operationState;render(state)}if(!pageClosed&&generation===pageGeneration)error((pendingOperation()?'\u666e\u901a\u64cd\u4f5c\u7ed3\u679c\u672a\u77e5\uff0c\u4fdd\u62a4\u4fdd\u7559\uff0c\u4e0d\u4f1a\u91cd\u53d1\uff1b\u5237\u65b0\u9875\u9762\u518d\u6b21\u67e5\u8be2\u3002':'')+e.message)}finally{if(!pageClosed&&generation===pageGeneration){busy=false;lock()}}}

function pendingPlan(){try{return localStorage.getItem(planLockKey)!==null}catch(_){return true}}
function syncPlanLock(){planUncertain=pendingPlan();return planUncertain}
function legacySkillUnresolved(){try{return localStorage.getItem(skillLockKey)!==null}catch(_){return true}}
function legacySkillBlocks(data=state){try{const raw=localStorage.getItem(skillLockKey);if(raw===null)return false;let old;try{old=JSON.parse(raw)}catch(_){}if(typeof old?.game_id==='string'&&data?.game_id&&old.game_id!==data.game_id)return false;const saved=localStorage.getItem(legacySkillEpochKey);let epoch;try{epoch=JSON.parse(saved)}catch(_){}if(!epoch||epoch.raw!==raw){const value=JSON.stringify({raw,room:token});localStorage.setItem(legacySkillEpochKey,value);if(localStorage.getItem(legacySkillEpochKey)!==value)return true;return true}return epoch.room===token}catch(_){return true}}
function singleSkillRecords(){const raw=localStorage.getItem(singleSkillKey);if(raw===null)return [];const records=JSON.parse(raw);if(!Array.isArray(records)||records.some(r=>!r||typeof r.room!=='string'||typeof r.game_id!=='string'||typeof r.name!=='string'))throw Error('技能保护记录不可读取');return records}
function pendingSingleSkill(){try{return singleSkillRecords().some(r=>r.room===token&&(!state?.game_id||r.game_id===state.game_id))}catch(_){return true}}
function saveSingleSkillRecords(records){const raw=JSON.stringify(records);localStorage.setItem(singleSkillKey,raw);if(localStorage.getItem(singleSkillKey)!==raw)throw Error('技能保护记录保存失败，操作已暂停。')}
function pendingRace(){try{return localStorage.getItem(raceLockKey)!==null}catch(_){return true}}

const evolutionKey='island-practice-evolution-pending-v1';
function pendingEvolution(){try{return localStorage.getItem(evolutionKey)!==null}catch(_){return true}}
function assertActionClear(route=''){if((typeof trainingRecoveryBlocked!=='undefined'&&trainingRecoveryBlocked)||pendingTraining()||pendingOperation()||pendingEvolution()||pendingSingleSkill()||(route==='/api/buy-skill'&&legacySkillBlocks())||pendingRace()||(route!=='/api/race-accept'&&raceIsActive())||(route==='/api/reset'?planRecoveryBusy:(syncPlanLock()||pendingTraining()||planRecoveryBusy)))throw Error('待核对请求尚未结束，操作已暂停。')}
async function roomLock(fn){if(!navigator.locks)throw Error('浏览器不支持页面间安全锁，操作已暂停。');return navigator.locks.request(roomLockKey,fn)}

function pendingTraining(){try{return localStorage.getItem(trainLockKey)}catch(_){return '!storage-unavailable'}}
function trainingMarker(raw){
 if(typeof raw!=='string'||!raw||raw==='!storage-unavailable')throw Error('训练保护记录不可读取');
 if(/^[A-Za-z0-9_-]{1,200}$/.test(raw))return {legacy:true,job_id:raw};
 let p;try{p=JSON.parse(raw)}catch(_){throw Error('训练保护记录损坏')}
 const id=x=>typeof x==='string'&&/^[A-Za-z0-9_-]{1,200}$/.test(x), publicId=x=>typeof x==='string'&&/^[0-9a-f]{32}$/.test(x);
 const durable=p?.schema==='practice-training-pending.v1'&&Object.keys(p).sort().join(',')==='game_id,job_id,schema,storage_id'&&publicId(p.storage_id);
 const memory=p?.schema==='practice-memory-training-pending.v1'&&Object.keys(p).sort().join(',')==='game_id,job_id,memory_instance_id,schema'&&publicId(p.memory_instance_id);
 if(!p||Array.isArray(p)||JSON.stringify(p)!==raw||(!durable&&!memory)||!id(p.game_id)||!id(p.job_id))throw Error('训练保护记录无效');return p;
}
function trainingCapability(info){if(info?.durable===false)return 'memory';const c=info?.storage_training;if(info?.durable!==true||typeof info.storage_id!=='string'||!/^[0-9a-f]{32}$/.test(info.storage_id)||!c||c.schema!=='practice-storage-training.v1'||![2,3].includes(c.version)||typeof c.persistent_training!=='boolean'||(c.version===2&&c.persistent_training))return 'unknown';return c.version===3&&c.persistent_training?'v3':'disabled'}
function trainingMarkerMatches(marker,info,data,progress){
 if(marker.legacy)return progress?.job_id===marker.job_id&&data?.training_job_id===marker.job_id;
 if(marker.game_id!==data?.game_id)return false;
 return marker.schema==='practice-memory-training-pending.v1'
  ? trainingCapability(info)==='memory'&&marker.memory_instance_id===info.memory_instance_id
  : trainingCapability(info)==='v3'&&marker.storage_id===info.storage_id;
}
function saveTrainingMarker(info,game,id){
 if(typeof token==='string'&&token&&[game,id,info?.storage_id,info?.memory_instance_id].some(v=>typeof v==='string'&&v.includes(token)))throw Error('训练标识包含敏感信息');
 const mode=trainingCapability(info);
 if(mode!=='v3'&&mode!=='memory')throw Error('持久训练不可用或能力未知');
 const marker=mode==='memory'?{schema:'practice-memory-training-pending.v1',memory_instance_id:info.memory_instance_id,game_id:game,job_id:id}:{schema:'practice-training-pending.v1',storage_id:info.storage_id,game_id:game,job_id:id};
 const raw=JSON.stringify(marker);trainingMarker(raw);localStorage.setItem(trainLockKey,raw);if(localStorage.getItem(trainLockKey)!==raw)throw Error('训练保护记录保存失败');
}


async function verifyPageState(expected){const fresh=await request('/api/state');if(!sameOperationSnapshot(fresh,expected))throw Error('页面状态已变化，请刷新后核对。');return fresh}

async function post(route,body={},message='',renderedExpected=null){if((typeof trainingRecoveryBlocked!=='undefined'&&trainingRecoveryBlocked)||pendingTraining()||busy||watching||planRecoveryBusy||pendingOperation()||pendingSingleSkill()||(route==='/api/buy-skill'&&legacySkillBlocks())||pendingRace()||raceIsActive()||(route!=='/api/reset'&&(syncPlanLock()||pendingTraining())))return;const expected=state,generation=pageGeneration,current=()=>!pageClosed&&generation===pageGeneration;busy=true;error('');el('status').textContent=message;lock();try{let result;await roomLock(async()=>{if(!current())return;assertActionClear(route);const before=await verifyPageState(expected);if(!current())return;assertActionClear(route);
 // Use the same lock-held snapshot as the operation's state checks.
 const pickedReset=route==='/api/reset'&&resetPreset(before)===userIslandPreset&&
  typeof validPickedReset==='function'&&validPickedReset(body,before);
 if(route==='/api/reset'&&(!body||(!pickedReset&&Object.keys(body).length!==1)||!resetPreset(expected)||body.preset_id!==resetPreset(expected)||body.preset_id!==resetPreset(before))){
  if(before.state_revision===expected.state_revision)state=before;
  throw Error('当前房间或请求不支持完整新局，本次未重新开始。');
 }
 if(route==='/api/train'){const blocked=networkTrainingBlock(before);if(blocked)throw Error(blocked)}if(route==='/api/clinic'&&(!clinicRequestBody(before,body.target)||JSON.stringify(clinicRequestBody(before,body.target))!==JSON.stringify(body)))throw Error('医疗预览或状态已变化，未发送。');const durable=operationSupportedRoutes.has(route)&&await operationEnabled();if(durable&&!operationRoutes.has(route)&&route!=='/api/buy-skill')throw Error('Durable business route is not ready');if(durable&&(!Number.isSafeInteger(expected?.state_revision)||before.state_revision!==expected.state_revision))throw Error('State revision changed');if(route==='/api/train'){if(!globalThis.crypto?.randomUUID)throw Error('无法生成训练请求ID');const info=await operationInfo(),mode=trainingCapability(info),progress=await readTrainingProgress();if(!validTrainingProgress(progress)||trainingNeedsRecovery(progress,mode))throw Error('训练任务状态不可用或待恢复');if(mode!=='v3'&&mode!=='memory')throw Error('持久训练不可用或能力未知');assertActionClear(route);body={...body,job_id:crypto.randomUUID()};if(mode==='v3')body.record_traces=false;saveTrainingMarker(info,before.game_id,body.job_id)}if(route==='/api/reset'){try{const notice=String(Date.now())+'-'+Math.random();localStorage.setItem(manualResetNoticeKey,notice);if(localStorage.getItem(manualResetNoticeKey)!==notice)throw Error('readback mismatch')}catch(_){throw Error('跨页面同步失败，未发送重置。')}}let pending;if(route==='/api/buy-skill'){if(typeof expected?.game_id!=='string'||typeof body.name!=='string'||!globalThis.crypto?.randomUUID)throw Error('购买信息或标识未知，未发送。');const purchase={room:token,game_id:expected.game_id,name:body.name,purchase_id:crypto.randomUUID(),before,retried:false};body={name:purchase.name,purchase_id:purchase.purchase_id,game_id:purchase.game_id};if(!durable){pending=purchase;saveSingleSkillRecords([...singleSkillRecords(),pending])}}if(route==='/api/event'||route==='/api/resolve-event')body={...body,expected_game_id:renderedExpected?.game_id,expected_state_revision:renderedExpected?.state_revision};try{result=durable?(route==='/api/buy-skill'?(await submitOperationResultLocked(route,body,before,durable)).fresh:await submitOperationLocked(route,body,before,durable)):await request(route,body);if(pending&&!confirmedSingleSkill(before,result,pending.name))throw Error('购买结果或练习局未知。')}catch(e){if(!pending)throw e;result=await recoverSingleSkillLocked(pending);if(!result)throw e}if(pending){const records=singleSkillRecords(),i=records.findIndex(r=>r.room===pending.room&&r.game_id===pending.game_id&&r.purchase_id===pending.purchase_id);if(i>=0){records.splice(i,1);saveSingleSkillRecords(records)}}});if(!current())return;if(route==='/api/train')return;state=result;render(state)}catch(e){if(!current())return;if(e.operationState){state=e.operationState;render(state)}if(route==='/api/train'){traceEpisode=null;traceData=null;traceStep=0;try{const fresh=await request('/api/state');if(!current())return;state=fresh;render(state)}catch(_){}}if(current()&&!pendingOperation()&&(route==='/api/event'||route==='/api/resolve-event')){await refreshEventConflict(e);return}if(current())error((pendingOperation()?'\u666e\u901a\u64cd\u4f5c\u7ed3\u679c\u672a\u77e5\uff1b\u4fdd\u62a4\u4fdd\u7559\uff0c\u5237\u65b0\u9875\u9762\u67e5\u8be2\u3002':pendingSingleSkill()?'技能购买结果未知，保护记录保留。':'')+e.message)}finally{if(current()){busy=false;el('status').textContent='';lock();if(pendingSingleSkill())scheduleSingleSkillRecovery()}}}
