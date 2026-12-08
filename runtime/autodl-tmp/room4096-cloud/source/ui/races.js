// Race panels and recovery for legacy race actions.
function raceIsActive(data=state){return data?.race_simulation?.session?.current_race!=null}

function submitOptionalRace(){if(el('optionalRace').disabled||el('optionalRaceGo').disabled)return;const id=el('optionalRace').value;if(!id){error('请明确选择已收录赛事或身份未知。');return}post('/api/action',{action:7,race_id:id==='__unknown__'?null:id})}

function roomOptionalRace(data,raceId){
 const g=data.game;
 if(!g.legal?.includes(7)||g.goal||g.ura_stage||g.done||g.event||g.planning||
    g.final_shop||g.turn_in_progress||g.race_results?.some(row=>row.turn===g.turn)||
    !Number.isInteger(g.turn)||g.turn<1||g.turn>72||
    !Array.isArray(g.optional_races)||g.optional_races.length>500)return null;
 if(raceId===null)return {race_id:null,name:'目标外赛事（身份未知）'};
 if(typeof raceId!=='string'||!raceId)return null;
 const found=g.optional_races.filter(row=>row?.race_id===raceId);
 if(found.length!==1)return null;
 const row=found[0];
 if(row.turn!==g.turn||typeof row.name!=='string'||!row.name||row.required_fans!==null&&(!Number.isSafeInteger(row.required_fans)||row.required_fans<0||
    (g.fans_complete===true&&(!Number.isSafeInteger(g.fans_estimate)||g.fans_estimate<row.required_fans))))return null;
 return row;
}

// A pending submission survives reload; only a matching terminal server receipt unlocks it.
// Offline race actions use a single persisted identity; ambiguous sends are queried or explicitly cancelled, never replayed.
const raceRoutes=['/api/race-start','/api/race-retry','/api/race-accept'];
const raceStatKeys=['speed','stamina','power','guts','wisdom'];
function raceData(data=state){
 const v=data?.race_simulation,r=v?.session?.current_race;
 if(!r||typeof r!=='object'||v.session.game_id!==data.game_id||r.game_id!==data.game_id||r.race_id!==v.race_id||r.race_id!==`turn:${data?.game?.turn}`||r.accepted!==false||!Array.isArray(r.attempts)||!r.attempts.length)return null;
 const last=r.attempts[r.attempts.length-1],result=last?.result;
 if(!Number.isInteger(last?.number)||last.number<1||last.number>6||![1,2].includes(result?.rank)||!Number.isInteger(v.clocks_remaining)||v.clocks_remaining<0||v.clocks_remaining>5)return null;
 return {v,r,last,result};
}
// The shared dispatcher must register this exact validator and independently read
// /api/race-status and /api/state. Until then durable race writes stay closed.
function validateRaceOperation(p,response,business,fresh){
 const id=x=>typeof x==='string'&&/^[A-Za-z0-9_-]{1,128}$/.test(x),b=p?.body;
 if(!p||p.route!=='/api/race-accept'||!id(p.expected_game_id)||!Number.isSafeInteger(p.expected_revision)||p.expected_revision<0||!b||Object.keys(b).sort().join(',')!=='action_id,expected_attempt_version,game_id,race_id'||!id(b.action_id)||b.game_id!==p.expected_game_id||typeof b.race_id!=='string'||!/^turn:[0-9]+$/.test(b.race_id)||!Number.isInteger(b.expected_attempt_version)||b.expected_attempt_version<1||b.expected_attempt_version>6)throw Error('比赛操作身份或请求无效');
 const r=response?.race_action,q=business?.race_action;
 const valid=x=>x&&x.action_id===b.action_id&&x.game_id===b.game_id&&x.current_game===true&&x.route===p.route&&['committed','rejected'].includes(x.status)&&(x.error===null||typeof x.error==='string');
 if(!valid(r)||!valid(q)||!operationGameEqual(r,q))throw Error('比赛回执未知或不一致');
 if(!operationStateShape(fresh)||fresh.game_id!==p.expected_game_id||fresh.state_revision<p.expected_revision)throw Error('比赛当前状态未知');
 let resultState=null;
 if(r.status==='committed'){
  const v=r.result;
  const view=response?.race_simulation,session=view?.session,accepted=session?.accepted_races?.at(-1);
  if(r.error!==null||!v||Object.keys(v).sort().join(',')!=='attempt_version,clocks_remaining,race_id,rank,rank_source'||v.race_id!==b.race_id||v.attempt_version!==b.expected_attempt_version||v.rank!==1||v.rank_source!=='user_first_assumption'||!Number.isInteger(v.clocks_remaining)||v.clocks_remaining<0||v.clocks_remaining>5||session?.game_id!==b.game_id||session.current_race!==null||accepted?.game_id!==b.game_id||accepted.race_id!==b.race_id||accepted.accepted!==true||accepted.attempts?.at(-1)?.number!==b.expected_attempt_version||view.clocks_remaining!==v.clocks_remaining||!Number.isSafeInteger(p.expected_revision+1)||!operationStateShape(response)||response.game_id!==p.expected_game_id||response.state_revision!==p.expected_revision+1||fresh.state_revision<response.state_revision||(fresh.state_revision===response.state_revision&&(!sameOperationSnapshot(fresh,response)||!operationGameEqual(fresh.race_simulation,view))))throw Error('比赛提交结果或版本未知');
  resultState=response;
 }else if(r.result!==null)throw Error('比赛拒绝结果无效');
 return {status:r.status,state:resultState,business:r};
}
function raceOperationReady(route){return typeof operationRaceValidatorRegistered==='function'&&operationRaceValidatorRegistered(route,validateRaceOperation)===true&&typeof submitOperationResultLocked==='function'}
let legacyRaceAttempted=null;
function scheduleLegacyRaceRecovery(){
 let marker;try{marker=localStorage.getItem(raceLockKey)}catch(_){return}
 if(marker===null){const r=raceData();if(!r)return;marker=JSON.stringify([state?.game_id,r.r.race_id,r.last.number])}
 if(marker===legacyRaceAttempted)return;legacyRaceAttempted=marker;
 setTimeout(async()=>{
  if(busy||watching||planRecoveryBusy||pendingTraining()||syncPlanLock()){legacyRaceAttempted=null;return}
  if(pendingOperation()){await recoverOperation();return}
  if(pendingRace()){
   const outcome=await resolveRacePending(false);
   if(outcome===false&&pendingRace())await resolveRacePending(true);
  }else if(raceData())await sendRace('/api/race-accept',{});
 },0);
}
function renderRace(data){
 const active=raceIsActive(data),pending=pendingRace(),detail=raceData(data);
 el('racePanel').classList.toggle('hidden',!active&&!pending);
 if(pending)el('raceInfo').textContent='旧比赛动作正在核对，未知时保留保护，不会重发。';
 else if(active)el('raceInfo').textContent=detail?'正在安全恢复旧比赛，按练习第1名结算并保留旧记录。':'旧比赛记录无法核验，保护保留；请检查练习房状态。';
 else el('raceInfo').textContent='';
}
function applyRaceControls(){
 if(!raceIsActive()&&!pendingRace())return;
 document.querySelectorAll('button').forEach(b=>{if(b.id!=='stopWatch')b.disabled=true});
}
function racePendingRecord(){const raw=localStorage.getItem(raceLockKey);if(raw===null)return null;let p;try{p=JSON.parse(raw)}catch(_){throw Error('比赛保护记录无效，请人工核对。')}if(!p||typeof p.action_id!=='string'||!/^[A-Za-z0-9_-]{1,128}$/.test(p.action_id)||typeof p.game_id!=='string'||!/^[A-Za-z0-9_-]{1,128}$/.test(p.game_id)||!raceRoutes.includes(p.route))throw Error('比赛保护记录缺少有效标识。');return {...p,raw}}
async function acceptRaceResult(pending,data,cancel=false,generation=pageGeneration){
 const r=data?.race_action;if(!r||r.action_id!==pending.action_id||r.game_id!==pending.game_id||typeof r.current_game!=='boolean'||!['unknown','committed','rejected'].includes(r.status)||(r.status==='committed'&&r.route!==pending.route)||(r.status==='rejected'&&r.route!==null&&r.route!==pending.route))throw Error('比赛动作身份或状态未知，请重新查询。');
 if(r.status==='unknown'){el('raceInfo').textContent='旧比赛动作结果未知；保护保留，不会重发。';return false}
 const fresh=await request('/api/state',{});if(pageClosed||generation!==pageGeneration)return false;if(!fresh?.game_id||!fresh.game||!fresh.race_simulation||!Number.isSafeInteger(fresh.state_revision))throw Error('比赛状态无法刷新，保护保留。');
 if(localStorage.getItem(raceLockKey)!==pending.raw)throw Error('比赛保护记录已变化，请重新查询。');
 localStorage.removeItem(raceLockKey);state=fresh;render(state);if(r.status==='rejected'&&typeof r.error==='string'&&r.error)error(r.error);else if(cancel&&r.status==='committed')el('raceInfo').textContent='该动作已经提交，无法取消；已刷新比赛状态。';else if(fresh.game_id!==pending.game_id)el('raceInfo').textContent='动作属于先前练习局；已刷新状态。';return true;
}
async function sendRace(route,body){
 if(busy||watching||planRecoveryBusy||pendingEvolution()||syncPlanLock()||pendingTraining()||pendingRace()||pendingOperation()||route!=='/api/race-accept'||!state?.game_id)return;
 const expected=state,generation=pageGeneration;let sent=false;busy=true;error('');lock();
 try{await roomLock(async()=>{
  if(pendingEvolution()||pendingRace()||pendingOperation()||pendingTraining()||syncPlanLock()||planRecoveryBusy)throw Error('其他待核对请求尚未结束。');
  const room=await operationEnabled();if(room&&!raceOperationReady(route))throw Error('比赛持久操作校验接口尚未注册，未发送。');
  const fresh=await request('/api/state',{});if(pageClosed||generation!==pageGeneration)return;
  if(fresh?.game_id!==expected.game_id||!Number.isSafeInteger(fresh.state_revision)||fresh.state_revision!==expected.state_revision){if(fresh?.game&&fresh?.game_id){state=fresh;render(state)}throw Error('练习局或状态版本已变化，请重新核对。')}
  const old=raceData(expected),now=raceData(fresh);if(!old||!now||!operationStateShape(expected)||!operationStateShape(fresh)||!operationGameEqual(expected.game,fresh.game)||!operationGameEqual(expected.race_simulation,fresh.race_simulation))throw Error('比赛状态已变化，请刷新。');body={race_id:now.r.race_id,expected_attempt_version:now.last.number};
  if(pendingEvolution()||pendingRace()||pendingOperation()||pendingTraining()||syncPlanLock()||planRecoveryBusy)throw Error('其他待核对请求尚未结束。');
  if(!globalThis.crypto?.randomUUID)throw Error('无法生成比赛动作标识，未发送。');const action_id=crypto.randomUUID(),game_id=fresh.game_id;
  if(typeof action_id!=='string'||!/^[A-Za-z0-9_-]{1,128}$/.test(action_id)||typeof game_id!=='string'||!/^[A-Za-z0-9_-]{1,128}$/.test(game_id))throw Error('比赛动作或局标识无效，未发送。');
  const payload={action_id,game_id,race_id:body.race_id,expected_attempt_version:body.expected_attempt_version};
  if(room){const result=await submitOperationResultLocked(route,payload,fresh,room);if(pageClosed||generation!==pageGeneration)return;if(result?.type!=='operation-result'||result.route!==route||!['committed','rejected'].includes(result.status)||!operationStateShape(result.fresh))throw Error('比赛操作结果未知。');state=result.fresh;render(state);if(result.status==='rejected')error(result.business?.error||'比赛未结算。');return}
  const marker=JSON.stringify({action_id,game_id,route});localStorage.setItem(raceLockKey,marker);if(localStorage.getItem(raceLockKey)!==marker)throw Error('无法保存比赛保护，未发送。');sent=true;
  const data=await request(route,payload);if(pageClosed||generation!==pageGeneration)return;await acceptRaceResult({action_id,game_id,route,raw:marker},data,false,generation);
 })}catch(e){if(!pageClosed&&generation===pageGeneration){if(sent){try{const fresh=await request('/api/state',{});if(fresh?.game_id&&fresh.game&&fresh.race_simulation){state=fresh;render(state)}}catch(_){}error('旧比赛动作未能核验，保护保留，不会重发。'+e.message)}else error(e.message)}}finally{if(!pageClosed&&generation===pageGeneration){busy=false;lock()}}
}
function legacyRaceStatusText(receipt){
 const entry=Object.getOwnPropertyDescriptor(receipt,'status');
 const status=entry&&Object.hasOwn(entry,'value')?entry.value:undefined;
 return status==='committed'?'已提交':status==='rejected'?'已拒绝':'未知';
}
async function resolveRacePending(cancel){
 if(!pendingRace()||pendingOperation()||busy||watching||planRecoveryBusy)return;const generation=pageGeneration;busy=true;error('');lock();
 try{return await roomLock(async()=>{const p=racePendingRecord();if(!p)throw Error('比赛保护记录已消失，请重新核对。');const durable=await operationEnabled();const data=await request(durable?'/api/race-status':cancel?'/api/race-cancel':'/api/race-status',{action_id:p.action_id,game_id:p.game_id});if(durable){const r=data?.race_action;if(!r||r.action_id!==p.action_id||r.game_id!==p.game_id)throw Error('旧比赛查询身份未知。');throw Error('旧比赛查询结果：'+legacyRaceStatusText(r)+'；记录保留，请人工核对。')}if(pageClosed||generation!==pageGeneration)return;return await acceptRaceResult(p,data,cancel,generation)})}catch(e){if(!pageClosed&&generation===pageGeneration){el('raceInfo').textContent='旧比赛动作未能核验，保护保留；刷新页面可再次核对。';error(e.message)}}finally{if(!pageClosed&&generation===pageGeneration){busy=false;lock()}}
}

function renderRaceOverview(data) {
 // Project untrusted display data into bounded JSON-like values before any renderer
 // or helper sees it. Ignore accessors, functions, cycles and prototype properties.
 const originalGame=data?.game;
 const arrayLength=key=>Array.isArray(originalGame?.[key])?originalGame[key].length:null;
 const raceTotal=arrayLength('race_results'),goalTotal=arrayLength('goal_results'),endingTotal=arrayLength('ending_records'),choiceTotal=arrayLength('optional_races');
 const seen=new WeakSet();
 const project=(v,depth=0,diagnostic=false)=>{
  if(typeof v==='string')return v.length>2048?v.slice(0,2048)+'…[字符串已截断]':v;
  if(typeof v==='boolean'||v===null)return v;
  if(typeof v==='number')return Number.isFinite(v)?v:'[非 JSON 数值]';
  if(typeof v!=='object')return '[非 JSON 值]';
  if(depth>=10||seen.has(v))return '[深度超限或循环，已省略]';
  seen.add(v);
  let out;
  if(Array.isArray(v)){
   out=[];const start=Math.max(0,v.length-500);
   if(diagnostic&&start)out.push(`[数组共 ${v.length} 项，仅显示最后 500 项]`);
   for(let i=start;i<v.length;i++){const d=Object.getOwnPropertyDescriptor(v,String(i));out.push(d&&'value' in d?project(d.value,depth+1,diagnostic):'[缺失或非数据属性]')}
  }else{
   out=Object.create(null);
   const keys=Object.keys(v);let omitted=Math.max(0,keys.length-200);
   for(const key of keys.slice(0,200)){if(key.length>256){omitted++;continue}const d=Object.getOwnPropertyDescriptor(v,key);if(d&&'value' in d)out[key]=project(d.value,depth+1,diagnostic);else omitted++}
   if(diagnostic&&omitted)out['[投影说明]']=`省略 ${omitted} 个属性`;
  }
  seen.delete(v);return out;
 };
 const diagnostic=project({说明:'仅为有界诊断投影；格式异常或超限不代表原始值已修复',race_results_格式:raceTotal===null?'非数组或缺失':'数组',race_results:originalGame?.race_results,ending_records_格式:endingTotal===null?'非数组或缺失':'数组',ending_records:originalGame?.ending_records},0,true);
 // Select only fields consumed here so unrelated game properties cannot hide records.
 const selectedGame=Object.create(null);
 for(const key of ['next_goal','done','final_shop','event','ura_stage','turn','camp_training','goal','goal_results','race_results','fans_complete','fans_estimate','fans_note','race_conflict_source','ending_rule','ending_records','legal','optional_races']){const d=originalGame&&typeof originalGame==='object'?Object.getOwnPropertyDescriptor(originalGame,key):null;if(d&&'value' in d)selectedGame[key]=d.value}
 data=project({game:selectedGame,race_simulation:data?.race_simulation})||{};
 const g=data.game&&typeof data.game==='object'&&!Array.isArray(data.game)?data.game:{};
 const goal=Array.isArray(g.next_goal)?g.next_goal:null,activeRace=raceIsActive(data);
 const obj=v=>v&&typeof v==='object'&&!Array.isArray(v)?v:{};
 const number=v=>Number.isSafeInteger(v)&&v>=0?String(v):'未知';
 const str=v=>typeof v==='string'&&v.trim()?v:'未知';
 const source=v=>['user_first_assumption','manual','caller_reported','two_runner_simulation'].includes(v)?rankSource(v):'未知';
 const raceGoalNote=activeRace?'旧比赛记录正在核对，无法核验时保留并暂停。':'当前缺少完整可靠对手数据，比赛按第1名计算（练习假设），无须设置。';
 el('goal').innerHTML=g.done?'<strong>练习已结束。</strong>比赛按练习规则计算，不代表真实育成通关。':g.final_shop?'<strong>比赛及待处理事件已处理，请完成终局技能购买；结局未知项保留。</strong>':g.event?'<strong>请先处理待处理事件。</strong>':g.ura_stage?`<strong>${esc(typeof g.ura_stage==='string'&&Object.hasOwn(uraLabels,g.ura_stage)?uraLabels[g.ura_stage]:'URA阶段未知')}</strong>${[74,76,78].includes(g.turn)?'本回合必须参加比赛；'+raceGoalNote:(g.camp_training===true?'当前采用合宿训练公式；岛屿训练不可用。':g.camp_training===false?'当前未采用合宿训练公式；岛屿训练不可用。':'训练公式未知；岛屿训练不可用。')}`:goal?`<strong>${g.goal?'本回合必须参加：':'下一项目标：'}${esc(str(goal[1]))}</strong>第${esc(number(goal[0]))}回合 · ${esc(number(goal[3]))}米 · ${esc(str(goal[4]))} · ${raceGoalNote}`:'';
 const goalLabels={pending:'未参加',unknown:'未知',passed:'达标',failed:'失败'};
 el('goals').innerHTML=(goalTotal>500?`目标记录共 ${goalTotal} 项，仅显示最后 500 项。`:'')+(Array.isArray(g.goal_results)?g.goal_results:[]).map(row=>{const r=obj(row);return `<span class="dot ${r.status==='passed'?'passed':Number.isSafeInteger(r.turn)&&r.turn>=0&&g.turn===r.turn?'current':''}" title="${esc(str(r.name))} · ${esc(typeof r.missing==='string'&&r.missing.trim()?r.missing:('名次来源：'+source(r.rank_source)))}">${esc(number(r.turn))}回合 ${esc(typeof r.status==='string'&&Object.hasOwn(goalLabels,r.status)?goalLabels[r.status]:'未知')}${r.rank_source==='user_first_assumption'?'（练习第1名）':''}</span>`}).join('');
 const races=Array.isArray(g.race_results)?g.race_results:[];
 const rank=v=>Number.isSafeInteger(v)&&v>0?String(v):'未知';
 // Match the exact CLI labels and the single note emitted by first_place_reward.
 const fanGapLabels={
  'TW scenario applicability':'台服剧本适用性',
  'complete bonus inputs':'完整加成输入',
  'random distribution and rounding':'随机分布与取整规则',
 };
 const automaticReferenceNote='GameWith is an automatic replaceable practice reference, not an adjudication; '
  +'the GameWith/Game8 conflict and Taiwan applicability remain unknown.';
 const last=obj(races[races.length-1]);
 el('raceSummary').textContent=raceTotal===null?'比赛记录未知或格式无效':raceTotal?'比赛 '+raceTotal+' 场'+(raceTotal>500?'（仅显示最后 500 场）':'')+' · 最近：'+str(last.name)+' · 第 '+rank(last.rank)+' 名':'暂无比赛记录';
 el('raceResults').innerHTML='<b>比赛记录（含URA）</b><br>'+(raceTotal===null?'比赛记录未知或格式无效':raceTotal>500?`共 ${raceTotal} 场，仅显示最后 500 场<br>`:'')+(races.length?races.map(row=>{
  const r=obj(row),f=obj(r.fans),w=obj(r.reward),inputs=obj(w.calculation_inputs),raw=obj(w.unresolved_sources),c=obj(w.source_candidates);
  const missing=Array.isArray(f.missing)&&f.missing.length
   ?f.missing.map(gap=>typeof gap==='string'&&Object.hasOwn(fanGapLabels,gap)?fanGapLabels[gap]:'未知').join('、'):'未知';
  const reference=w.reference_selection_note===automaticReferenceNote
   ?'自动选择时采用 GameWith 作为可替换的练习参考。GameWith 与 Game8 的来源争议尚未裁决，台服适用性未知。':'未知';
  const bonus=number(f.bonus_percent),after=number(r.fans_estimate_after);
  const bonusText=bonus==='未知'?bonus:bonus+'%';
  const afterCompleteness=r.fans_complete_after===true?'完整':r.fans_complete_after===false?'仅已知部分':'完整性未知';
  const afterText=after==='未知'?after:after+'（'+afterCompleteness+'）';
  const exact=f.exact_for_tw_evolution===false?'否，不能作为台服进化精确粉丝':f.exact_for_tw_evolution===true?'记录标记为是，台服适用性仍待核验':'未知';
  const rounding=inputs.rounding==='floor_each_stat_and_skill_points_practice_approximation'?'每项属性和技能点分别向下取整（练习近似）':'未知';
  const scope=inputs.scope==='original_settlement'?'原始结算':'未知';
  const hasConflict=r.reward_status==='conflict'||w.source_conflict_status==='unknown'||Object.keys(raw).length>0;
  const conflict=hasConflict?`；原始来源争议技能点：GameWith ${esc(number(raw.gamewith))} / Game8 ${esc(number(raw.game8))}，来源争议未裁决；加成后候选技能点：GameWith ${esc(number(obj(c.gamewith).skill_points))} / Game8 ${esc(number(obj(c.game8).skill_points))}`:'';
  const candidate=obj(r.unmodelled_rank_candidate),candidateRank=rank(candidate.rank);
  const candidateText=candidateRank!=='未知'&&['manual','caller_reported','two_runner_simulation'].includes(candidate.source)
   ?` · 候选名次 ${esc(candidateRank)}（${esc(source(candidate.source))}，仅供追溯，未用于结算）`:'';
  const settledSource=r.rank_source==='practice_rank_assumption'?'练习名次假设':source(r.rank_source);
  return `<div>第${esc(number(r.turn))}回合 · ${esc(str(r.name))} · 名次 ${esc(rank(r.rank))}（${esc(settledSource)}）〔练习记录〕${candidateText} · 粉丝样本估计 ${esc(number(f.sample_estimate))}（基础 ${esc(number(f.base))}，状态 ${esc(typeof f.status==='string'?statusText(f.status):'未知')}；台服进化精确标记：${esc(exact)}；缺口：${esc(missing)}；记录加成 ${esc(bonusText)}） · 赛后累计粉丝样本估计 ${esc(afterText)} · 奖励状态 ${esc(statusText(typeof (r.reward_status??w.status)==='string'?(r.reward_status??w.status):'unknown'))}${w.selected_by==='automatic_policy'?'（自动策略选择，非用户选择；来源争议未裁决）':w.selected_by==='manual'?'（手动补结算；来源争议未裁决）':''}，属性 ${esc(number(w.stat_each))} × ${esc(number(w.stat_count))}，技能点 ${esc(number(w.skill_points))}；${esc(qualificationText({...r,ura_prior_qualification:typeof r.ura_prior_qualification==='string'?r.ura_prior_qualification:r.ura_prior_qualification===undefined?undefined:'unknown',ura_qualification:typeof r.ura_qualification==='string'?r.ura_qualification:'unknown'}))}${conflict}<br>计算证据（${esc(scope)}）：原始属性每项 ${esc(number(inputs.base_stat_each))}，原始技能点 ${esc(number(inputs.base_skill_points))}，卡比赛加成 ${esc(number(inputs.card_race_bonus_percent))}% ，其他比赛加成假设 ${esc(number(inputs.other_race_bonus_percent))}% ，舍入 ${esc(rounding)}；参考选择说明：${esc(reference)}</div>`;
 }).join(''):raceTotal===0?'暂无比赛记录':'');
 el('fanEstimate').textContent='累计粉丝样本估计'+(g.fans_complete===true?'（当前已记录赛事完整）':'（不完整，仅已知部分）')+'：'+number(g.fans_estimate)+'；'+(typeof g.fans_note==='string'?g.fans_note:'估算说明未知')+' 不是真实粉丝或完整资格判定。';
 el('ruleStatus').textContent='本局赛后冲突来源：'+(g.race_conflict_source==='gamewith'?'GameWith':g.race_conflict_source==='game8'?'Game8':'未选择')+'；结局规则：'+(g.ending_rule==='final_evaluation'?'最终评价':g.ending_rule==='all_evaluations'?'全部评价':'未选择 / 规则未知')+'。仅供参考，重新开始时生效。';
 el('endingResults').innerHTML='<b>结局记录</b><br>'+(endingTotal>500?`共 ${endingTotal} 项，仅显示最后 500 项<br>`:'')+((Array.isArray(g.ending_records)&&g.ending_records.length)?g.ending_records.map(row=>{const r=obj(row);return endingLine({event:str(r.event),status:str(r.status),rule:str(r.rule),note:str(r.note),applied:r.applied,sources:Array.isArray(r.sources)?r.sources.map(str):[],boundary_40:str(r.boundary_40)})}).join(''):endingTotal===null?'结局记录未知或格式无效':'尚无结局记录（条件和奖励未确定）');
 el('raceEndingRaw').innerHTML=traceRaw('高级信息：比赛与结局数据（只读，受限投影；数组最多最后500项、对象最多200字段、字符串最多2048字符、深度最多10层）',diagnostic);
 const showOptional=Array.isArray(g.legal)&&g.legal.includes(7)&&!g.goal&&!g.ura_stage&&!g.done&&!g.final_shop;
 el('optionalRacePanel').classList.toggle('hidden',!showOptional);
 if(showOptional){const choices=Array.isArray(g.optional_races)?g.optional_races:[];if(choiceTotal===null||choiceTotal>500){el('optionalRace').innerHTML=`<option value="">${choiceTotal===null?'赛事候选格式无效':`赛事候选共 ${choiceTotal} 项，超过 500 项上限`}；已停止选择</option>`;el('optionalRace').disabled=true;el('optionalRaceGo').disabled=true;return}el('optionalRace').innerHTML='<option value="">请选择赛事</option>'+choices.map(row=>{
  const r=obj(row);
  const known=g.fans_complete===true&&Number.isSafeInteger(g.fans_estimate)&&g.fans_estimate>=0&&
   Number.isSafeInteger(g.turn)&&g.turn>=1&&g.turn<=72&&r.turn===g.turn&&
   typeof r.race_id==='string'&&r.race_id.length>0&&r.race_id===r.race_id.trim()&&
   Number.isSafeInteger(r.required_fans)&&r.required_fans>=0;
  const gate=known?(g.fans_estimate>=r.required_fans?'估计达标':'估计不足'):'未知';
  return `<option value="${escapeRaw(typeof r.race_id==='string'?r.race_id:'')}">${esc(str(r.name))} · ${esc(number(r.distance_m))}米 · 估计粉丝门槛 ${esc(number(r.required_fans))} · 仅粉丝一项（练习）：${gate}</option>`;
 }).join('')+'<option value="__unknown__">身份未知（粉丝和奖励可能未知）</option>';el('optionalRace').disabled=busy||watching;el('optionalRaceGo').disabled=busy||watching;}
}
