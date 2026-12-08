// Training traces and on-demand manual practice snapshots.
let traceEpisode=null,traceData=null,traceStep=0,traceReportJobId=null,traceEpoch=0,traceRequest=0;
function syncTraceReport(report,owner){
 const valid=typeof owner==='string'&&owner&&report&&typeof report==='object'&&report.trace_recording!=='not_recorded';
 const next=valid?owner:null;
 if(next!==traceReportJobId||!valid){traceEpoch++;traceEpisode=null;traceData=null;traceStep=0}
 traceReportJobId=next;
}

function traceLabel(v){return statusText(v)}

// Saved traces have no live room binding. Authored stories keep their original
// exact queue-head contract.
function traceStory(snapshot){
 const head=Array.isArray(snapshot?.pending_events)?snapshot.pending_events[0]:null;
 if(typeof snapshot?.pending_event!=='string'||head?.title!==snapshot.pending_event)return null;
 const projection=projectStoryEvent(head);
 return projection?{head,projection}:null;
}

function traceExtraTraining(snapshot){
 const head=Array.isArray(snapshot?.pending_events)?snapshot.pending_events[0]:null;
 if(!head||typeof head!=='object'||Array.isArray(head)||
    head.kind!=='chrono_training_practice'||head.random_event_id!=='chrono_training_practice_2'||
    typeof snapshot.pending_event!=='string'||snapshot.pending_event!==head.title||
    snapshot.ura_stage!==null||snapshot.planning!==false||snapshot.done!==false||snapshot.final_shop!==false||
    typeof projectPostActionPracticeEvent!=='function')return null;
 // A trace stores the raw queue head. Normalize only an unclassified copy or
 // a complete matching classification. The current preview owns the template.
 const classification={_classified:true,classification:'player_choice',automatic:false};
 const keys=Object.keys(classification),present=keys.filter(key=>Object.hasOwn(head,key));
 if(present.length&&(present.length!==keys.length||present.some(key=>head[key]!==classification[key])))return null;
 const projection=projectPostActionPracticeEvent({
  event:{...head,...classification},turn:snapshot.turn,
  turn_in_progress:snapshot.turn_in_progress,camp_training:snapshot.camp_training,
 });
 return projection?{head,projection}:null;
}

function traceUnboundSkillName(name){
 // A saved name alone does not bind a learned or unique skill's namespace.
 return typeof name==='string'&&name.trim()?'名称未收录':'未知';
}

function traceDecision(v,kind,story){
 const text=value=>displayText(traceText(value));
 if(v===null||v===undefined)return '未知';
 if(typeof v!=='object'||Array.isArray(v)){
  const untypedName=typeof v==='string'&&(typeof kind!=='string'||!kind.trim());
  return kind==='event'||kind==='skill'||untypedName?'未知':text(v);
 }
 const parts=[];
 if(v.action!==undefined){
  const a=typeof v.action==='number'?(actions[v.action]??(v.action===9?'塔可外出':v.action)):v.action;
  parts.push('行动 '+text(a));
 }
 if(v.index!==undefined)parts.push('选项序号 '+text(v.index));
 if(v.label!==undefined){
  const index=v.index;
  const match=kind==='event'&&story&&Object.keys(v).length===2&&Number.isSafeInteger(index)&&index>=0&&
   typeof v.label==='string'&&story.head.choices?.[index]?.label===v.label;
  parts.push('选项 '+(match?(story.projection.choices[index]??'选项名称未收录'):'选项名称未收录'));
 }
 if(v.race_id!==undefined&&v.race_id!==null)parts.push('赛事 '+text(v.race_id));
 if(v.skill!==undefined){
  // The skill step saves exactly the shop's name key and a boolean decision.
  const name=kind==='skill'&&Object.keys(v).length===2&&typeof v.buy==='boolean'?
   skillSourceProjection(v.skill).display:'名称未收录';
  parts.push('技能 '+name);
 }
 if(v.buy!==undefined)parts.push('购买 '+traceBool(v.buy));
 if(v.turn!==undefined)parts.push('回合 '+text(v.turn));
 if(v.source!==undefined)parts.push('来源 '+text(v.source));
 return parts.join(' · ')||'详见本步原始数据';
}
function traceChange(value,other){if(value===undefined||value===null||other===undefined||other===null)return '（变化未知）';return JSON.stringify(value)===JSON.stringify(other)?'（未变化）':'（有变化）'}
function traceRows(value,labels,other){if(!Array.isArray(value))return '未知';return Array.from({length:Math.max(value.length,labels.length)},(_,i)=>esc(labels[i]??('第'+(i+1)+'项'))+' '+esc(traceText(value[i]))+esc(traceChange(value[i],Array.isArray(other)?other[i]:undefined))).join(' · ')||'无'}
function traceRaceLines(value){if(!Array.isArray(value))return '<span>未知</span>';if(!value.length)return '<span>暂无记录</span>';return value.map(r=>{r=traceObj(r);return `<div>${esc(traceText(r.name))} · 回合 ${esc(traceText(r.turn))} · 名次 ${esc(traceText(r.rank))} · 奖励 ${esc(traceLabel(r.reward_status))} · ${esc(qualificationText(r))}</div>`}).join('')}
function traceSnapshot(input,other){const s=traceObj(input),o=traceObj(other);const event=Object.prototype.hasOwnProperty.call(s,'pending_event')?(s.pending_event===null?'无待处理事件':s.pending_event):s.event;const otherEvent=Object.prototype.hasOwnProperty.call(o,'pending_event')?(o.pending_event===null?'无待处理事件':o.pending_event):o.event;
 const pending=traceStory(s)||traceExtraTraining(s);
 const emptyQueue=!Object.hasOwn(s,'pending_events')||(Array.isArray(s.pending_events)&&s.pending_events.length===0);
 let pendingTitle=pending?.projection.title??'事件名称未收录';
 if(s.pending_event===null&&emptyQueue)pendingTitle='无待处理事件';
 else if(event===undefined||event===null)pendingTitle='未知';
 const unique=traceObj(s.unique);
 const row=(label,value,previous,display)=>`<div><b>${esc(label)}：</b>${display===undefined?esc(traceText(value)):display} <span class="sub">${esc(traceChange(value,previous))}</span></div>`;
 const mood=v=>Number.isInteger(v)&&v>=1&&v<=5?['','很差','较差','普通','不错','很好'][v]:traceText(v);
 const namedObject=v=>v&&typeof v==='object'&&!Array.isArray(v)?(Object.entries(v).map(([k,x])=>esc(k)+' '+esc(traceText(x))).join(' · ')||'无'):'未知';
 const status=Array.isArray(s.conditions)?(s.conditions.length?s.conditions.map(x=>esc(traceText(x))).join('、'):'无'):'未知';
 const html=row('五维属性',s.stats,o.stats,traceRows(s.stats,names,o.stats))+row('体力',s.hp,o.hp,esc(traceText(s.hp))+' / '+esc(traceText(s.max_hp)))+row('心情',s.mood,o.mood,esc(mood(s.mood)))+row('技能点',s.skill_pt,o.skill_pt)+row('粉丝估计',s.fans_estimate,o.fans_estimate,esc(traceText(s.fans_estimate))+'（'+esc(s.fans_complete===true?'已记录赛事完整':s.fans_complete===false?'不完整，仅已知部分':'完整性未知')+'）')+row('设施',s.facilities,o.facilities,traceRows(s.facilities,facilityNames,o.facilities))+row('支援卡羁绊',s.bonds,o.bonds,traceRows(s.bonds,Array.from({length:6},(_,i)=>'第'+(i+1)+'槽（历史名称未核实）'),o.bonds))+row('理事长等羁绊',s.npc_bond,o.npc_bond,namedObject(s.npc_bond))+row('状态',s.conditions,o.conditions,status)+row('待处理事件',event,otherEvent,escapeRaw(pendingTitle))+row('赛事记录',s.race_results,o.race_results,traceRaceLines(s.race_results))+row('目标记录',s.goal_results,o.goal_results,Array.isArray(s.goal_results)?s.goal_results.map(g=>{g=traceObj(g);return esc(traceText(g.name))+'：'+esc(traceLabel(g.status))}).join(' · ')||'无':'未知')+row('结局记录',s.ending_records,o.ending_records,Array.isArray(s.ending_records)?s.ending_records.map(e=>{e=traceObj(e);return esc(endingName(e.event))+'：'+esc(traceLabel(e.status))}).join(' · ')||'无':'未知')+row('适性',s.aptitudes,o.aptitudes,namedObject(s.aptitudes))+row('固有技能',s.unique,o.unique,escapeRaw(traceUnboundSkillName(unique.name))+' · 等级 '+esc(traceText(unique.level))+' · 分数 '+esc(traceText(unique.value)))+row('已学技能',s.skills,o.skills,Array.isArray(s.skills)?s.skills.map(x=>escapeRaw(traceUnboundSkillName(x))).join('、')||'无':'未知');
 return html+traceRaw('展开此快照完整原始数据（含来源和未知项）',input)}
function traceResultSummary(trace){const r=traceObj(trace.result),b=traceObj(r.score_breakdown),final=traceObj(r.final_state),goals=Array.isArray(r.goal_results)?r.goal_results:null,races=Array.isArray(r.race_results)?r.race_results:null;
 const goalText=goals?'已达标 '+goals.filter(g=>traceObj(g).status==='passed').length+' / '+goals.length+'（其余状态见详情）':'未知';
 const ura=races?races.filter(x=>{x=traceObj(x);return (typeof x.key==='string'&&x.key.startsWith('ura_'))||(typeof x.stage==='string'&&x.stage.includes('ura'))||([74,76,78].includes(x.turn))}):null;
 const uraText=ura?(ura.length?ura.map(x=>traceText(traceObj(x).name)+' 名次 '+traceText(traceObj(x).rank)).join('；'):'暂无已记录 URA 赛事'):'未知';
 const reason=trace.failure_reason===null?'无（记录如此）':trace.failure_reason===undefined?'未知':typeof trace.failure_reason==='object'?[trace.failure_reason.type,trace.failure_reason.message,trace.failure_reason.phase].filter(x=>x!==undefined&&x!==null).join(' / ')||'未知':trace.failure_reason;
 return `<div class="goal"><b>第 ${esc(traceText(trace.episode))} 局 · ${esc(traceStatus(trace.status))}</b><div>练习分 ${esc(traceText(r.score))}（属性分 ${esc(traceText(b.attribute))} · 已识别技能分 ${esc(traceText(b.known_skill))} · 已知合计 ${esc(traceText(b.known_total))}；部分估计）</div><div>粉丝估计 ${esc(traceText(r.fans_estimate))} · ${esc(r.fans_complete===true?'已记录赛事完整':r.fans_complete===false?'不完整，仅已知部分':'完整性未知')}</div><div>目标：${esc(goalText)} · URA：${esc(uraText)}</div><div>种子 ${esc(traceText(trace.seed))} · 策略种子 ${esc(traceText(trace.policy_seed))} · 练习失败：${esc(traceBool(final.failed))} · 失败原因：${esc(traceText(reason))}</div><div>本局开始前候选模型已更新 ${esc(traceText(trace.model_updates_before))} 次（仅本次训练调用内；失败后旧模型保留）</div></div><details><summary>展开完整比赛与终局记录</summary><h3>比赛记录</h3>${traceRaceLines(r.race_results)}<h3>结局记录</h3>${Array.isArray(r.ending_records)?r.ending_records.map(x=>{x=traceObj(x);return `<div>${esc(endingName(x.event))} · ${esc(traceLabel(x.status))} · 规则 ${esc(endingRuleText(x.rule))} · ${esc(endingNote(x.note))}</div>`}).join('')||'暂无记录':'未知'}${traceRaw('展开比赛与结局原始详情', {race_results:r.race_results,ending_records:r.ending_records})}</details>${traceRaw('展开本局完整结果原始数据（含来源和未知项）',trace.result)}` }
function traceStatus(status){return ({complete:'记录完整',failed:'失败／未完成',in_progress:'进行中／未完成'})[status]||'完成状态未知'}
function traceSource(source){return ({model_action:'网络行动',model_event:'网络事件选择',model_skill:'网络技能决策',first:'事件总选第一项',uniform:'均匀抽样',facility_recommend:'设施推荐',source_policy:'自动来源选择',fallback:'回退',deterministic:'确定性规则'})[source]||traceValue(source)}
function traceBool(v){return v===true?'是':v===false?'否':'未知'}
function traceLogs(logs){return Array.isArray(logs)?(logs.length?logs.map(x=>`<div>${esc(traceValue(x))}</div>`).join(''):'<p class="muted">记录为空。</p>'):'<p class="muted">未知。</p>'}
function traceDiagnostic(value){
 if(typeof value!=='string')return null;
 // Whole producer literals only. Free-form text may contain unbound names.
 const prefix=value.startsWith('执行失败：')?'执行失败：':'';
 const message=value.slice(prefix.length);
 const choice=/^自动事件决策：(first|uniform|network) · 选项[1-9][0-9]*$/u.exec(message);
 if(choice?.[0]===message)return prefix+message;
 switch(message){
  case '事件选项在策略选择后发生变化，保持待处理。':
  case '事件选择未指定，不能自动跳过。':
  case '事件状态或日期未知，保持待处理，禁止补发。':
  case '此事件需要玩家选择。':
  case '此事件没有玩家选项，不能指定结果。':
  case '资料事件历史未知或队列不一致，保持待处理。':
  case '支援卡事件无法复核，保持待处理。':
  case '技能不可购买、已学会、点数不足或本局已结束。':
  case '技能不可购买、已学会、点数不足或本局已结束。请先处理待处理事件。':
   return prefix+message;
 }
 return Object.hasOwn(errorDisplayLexicon.knownEnglish,message)?prefix+projectErrorDisplay(message).display:null;
}

function traceStepLogs(logs,namedStep){
 const heading='<p><b>本步日志</b></p>';
 if(!Array.isArray(logs))return heading+'<p class="muted">本步日志未知。</p>';
 if(!logs.length)return heading+'<p class="muted">本步日志为空。</p>';
 if(!namedStep)return heading+traceLogs(logs);
 const visible=logs.map(traceDiagnostic).filter(line=>line!==null);
 return heading+visible.map(line=>'<div>'+escapeRaw(line)+'</div>').join('')+
  traceRaw('展开本步日志原文',logs);
}
function renderTraceList(report,owner=state?.report_job_id){
 syncTraceReport(report,owner);
 const summaries=Array.isArray(report?.episode_summaries)?report.episode_summaries:[];
 const unavailable=report?.trace_recording==='not_recorded'?'紧凑报告未记录逐局轨迹。':
  summaries.length?'逐局记录归属未知，无法查看。':'无可查看的逐局记录（可能未记录，或旧报告的记录状态未知）。';
 el('traceList').innerHTML='<h3>训练逐局记录</h3><p class="sub">以下是训练时记录的练习过程，不会重跑；保存状态请以房间状态为准。比赛按第1名计算。</p>'+
  (traceReportJobId&&summaries.length?`<label>选择一局 <select id="traceSelect" onchange="loadTrace(this.value)"><option value="">请选择</option>${summaries.map(x=>{x=x&&typeof x==='object'?x:{};const result=x.result&&typeof x.result==='object'?x.result:{};return `<option value="${escapeRaw(x.episode)}" ${x.episode===traceEpisode?'selected':''}>第${esc(x.episode??'未知')}局 · ${esc(traceStatus(x.status))} · 练习分 ${esc(result.score??result.practice_score??result.known_total??'未知')} · 种子 ${esc(x.seed??'未知')} · 策略种子 ${esc(x.policy_seed??'未知')}</option>`}).join('')}</select></label>`:
  '<p class="muted">'+unavailable+'</p>');
 renderTraceDetail();
}
function renderTraceDetail(){if(!traceData){el('traceDetail').innerHTML='';return}const steps=Array.isArray(traceData.steps)?traceData.steps:[];const heading=traceResultSummary(traceData)+`<details><summary>开局日志</summary>${traceLogs(traceData.initial_logs)}</details>`;if(!steps.length){el('traceDetail').innerHTML=heading+'<p>本局没有可查看的步骤记录，缺失内容为未知。</p>'+traceRaw('展开本局记录原始数据',traceData);return}traceStep=Math.max(0,Math.min(traceStep,steps.length-1));const s=traceObj(steps[traceStep]);
 const story=traceStory(s.before)||(s.kind==='event'&&s.stage==='regular'&&s.turn===s.before?.turn?
  traceExtraTraining(s.before):null);
 const namedStep=s.kind==='event'||s.kind==='skill';
 const diagnostic=namedStep?traceDiagnostic(s.description):null;
 const stepTitle=namedStep?(s.kind==='event'?'事件':'技能')+(diagnostic===null?'':'：'+escapeRaw(diagnostic)):
  esc(traceText(s.kind))+'：'+esc(traceText(s.description));
 const stepError=namedStep&&s.error!=null?
  escapeRaw(traceDiagnostic(typeof s.error==='string'?s.error:traceObj(s.error).message)??'详见本步原始数据'):
  esc(traceValue(s.error));
 const stepLogs=traceStepLogs(s.logs,namedStep);
 el('traceDetail').innerHTML=heading+`<div class="toolbar"><button onclick="moveTrace(-1)" ${traceStep===0?'disabled':''}>上一步</button><button onclick="moveTrace(1)" ${traceStep===steps.length-1?'disabled':''}>下一步</button><label>跳转步骤 <select id="traceJump">${steps.map((_,i)=>`<option value="${i+1}" ${i===traceStep?'selected':''}>${i+1}</option>`).join('')}</select></label><button onclick="jumpTrace()">跳转</button></div><p><b>第 ${traceStep+1} / ${steps.length} 步</b> · 记录序号 ${esc(traceText(s.index))} · 回合 ${esc(traceText(s.turn))} · ${stepTitle}</p><p>决策来源：${esc(traceSource(s.decision_source))}${s.proposal_source?'（提议来源：'+esc(traceSource(s.proposal_source))+'）':''} · 提议：${escapeRaw(traceDecision(s.proposal??s.proposed_action,s.kind,story))} · 实际执行：${escapeRaw(traceDecision(s.executed??s.executed_action,s.kind,story))} · 执行成功：${esc(traceBool(s.execution_succeeded))} · 纳入轨迹：${esc(traceBool(s.included_in_trajectory))} · 用于训练：${esc(traceBool(s.used_for_training))} · 错误：${stepError}</p><div class="layout"><div><b>操作前</b>${traceSnapshot(s.before,s.after)}</div><div><b>操作后</b>${traceSnapshot(s.after,s.before)}</div></div><p class="sub">逐步赛果：快照未提供时为未知，可查看本步日志；整局赛果见上方结果。</p>${stepLogs}${traceRaw('展开本步完整原始数据（含决策及来源）',s)}`}
function moveTrace(delta){traceStep+=delta;renderTraceDetail()}
function jumpTrace(){const n=Number(el('traceJump').value),steps=traceData&&Array.isArray(traceData.steps)?traceData.steps:[];if(!Number.isInteger(n)||n<1||n>steps.length){error('步骤编号无效。');return}error('');traceStep=n-1;renderTraceDetail()}
async function loadTrace(value){
 if(busy||watching)return;
 const episode=Number(value),owner=state?.report_job_id;
 syncTraceReport(state?.report,owner);
 if(!Number.isSafeInteger(episode)||episode<1){traceEpisode=null;traceData=null;renderTraceList(state?.report,owner);return}
 if(!traceReportJobId||owner!==traceReportJobId){error('逐局记录归属未知或未记录。');return}
 const epoch=traceEpoch,generation=pageGeneration,serial=++traceRequest,game=state.game_id;
 const current=()=>!pageClosed&&generation===pageGeneration&&serial===traceRequest&&epoch===traceEpoch&&owner===traceReportJobId&&owner===state?.report_job_id&&state?.report?.trace_recording!=='not_recorded';
 busy=true;error('');lock();
 try{
  const data=await request('/api/training-episode',{episode});if(!current())return;
  const fresh=await request('/api/state');if(!current())return;
  if(fresh?.report_job_id!==owner||fresh.game_id!==game||!fresh.report||fresh.report.trace_recording==='not_recorded'||!data?.episode_trace||data.episode_trace.episode!==episode)throw Error('报告归属已变化，记录未加载。');
  traceEpisode=episode;traceData=data.episode_trace;traceStep=0;
 }catch(e){if(current()){traceEpisode=null;traceData=null;error(e.message)}}
 finally{if(!pageClosed&&generation===pageGeneration&&serial===traceRequest){busy=false;lock()}}
}
// Manual practice journal is distinct from report.episode_traces and is fetched only on demand.
let manualJournal=null,manualGameId=null,manualStep=0,manualBusy=false,manualLoadedAt=null,manualFocusReady=true,manualFocusEpoch=0;
// A detached display cache only. No projection is installed into the journal.
let manualZhObserved=null,manualZhCache=null,manualZhFlight=null,manualZhEpoch=0,manualZhControls=null;
function manualHistoryWire(value){
 const seen=new Set();
 const encode=x=>{
  if(x===null)return 'null';
  if(typeof x==='string'||typeof x==='boolean')return JSON.stringify(x);
  if(typeof x==='number'){if(!Number.isFinite(x))throw Error('历史记录含非有限数值');return Object.is(x,-0)?'-0':JSON.stringify(x)}
  if(!x||typeof x!=='object'||seen.has(x))throw Error('历史记录不是完整数据');
  seen.add(x);let result;
  if(Array.isArray(x)){
   if(Object.keys(x).length!==x.length||Reflect.ownKeys(x).length!==x.length+1)throw Error('历史记录数组不完整');
   const parts=[];for(let i=0;i<x.length;i++){if(!Object.hasOwn(x,i))throw Error('历史记录数组缺项');parts.push(encode(x[i]))}result='['+parts.join(',')+']';
  }else{
   if(Object.prototype.toString.call(x)!=='[object Object]'||Reflect.ownKeys(x).length!==Object.keys(x).length)throw Error('历史记录对象格式未知');
   result='{'+Object.keys(x).sort().map(key=>JSON.stringify(key)+':'+encode(x[key])).join(',')+'}';
  }
  seen.delete(x);return result;
 };return encode(value);
}
function manualHistoryBinding(){
 if(pageClosed||!manualFocusReady||!Number.isSafeInteger(pageGeneration)||!Number.isSafeInteger(manualFocusEpoch)||!manualJournal||manualJournal.schema!=='practice-journal/v2'||typeof manualGameId!=='string'||!manualGameId||manualJournal.game_id!==manualGameId||state?.game_id!==manualGameId||!Array.isArray(manualJournal.records)||!Number.isSafeInteger(manualStep)||manualStep<0||manualStep>=manualJournal.records.length)return null;
 try{return {generation:pageGeneration,focusEpoch:manualFocusEpoch,journal:manualJournal,game_id:manualGameId,index:manualStep,count:manualJournal.records.length,wire:manualHistoryWire(manualJournal.records[manualStep])}}catch(_){return null}
}
function sameManualHistory(a,b){return !!a&&!!b&&a.generation===b.generation&&a.focusEpoch===b.focusEpoch&&a.journal===b.journal&&a.game_id===b.game_id&&a.index===b.index&&a.count===b.count&&a.wire===b.wire}
function clearManualHistoryZh(){manualZhEpoch++;manualZhObserved=null;manualZhCache=null;manualZhControls=null}
function syncManualHistoryZh(){const binding=manualHistoryBinding();if(!sameManualHistory(binding,manualZhObserved)){manualZhEpoch++;manualZhObserved=binding;manualZhCache=null}return binding}
function currentManualHistoryZh(){return manualZhCache&&manualZhCache.epoch===manualZhEpoch&&sameManualHistory(manualZhCache.binding,manualHistoryBinding())?manualZhCache:null}
function manualLogTail(before,after){const a=before?.fields?.log,b=after?.fields?.log;return Array.isArray(a)&&Array.isArray(b)&&b.length>=a.length&&a.every((x,i)=>typeof x==='string'&&x===b[i])&&b.every(x=>typeof x==='string')?b.slice(a.length):null}
function validateManualHistoryZh(dto,binding){
 const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x),text=x=>typeof x==='string'&&x.trim().length>0;
 const provenance=p=>object(p)&&p.scope==='historical_read_only_display'&&p.authentication==='not_checked'&&p.business_verified===false&&p.current_executability==='not_claimed';
 if(!object(dto)||Object.keys(dto).sort().join(',')!=='game_id,projection,raw_record,record_count,record_index,schema'||dto.schema!=='practice-history-zh/v1'||dto.game_id!==binding.game_id||dto.record_index!==binding.index||!Number.isSafeInteger(dto.record_index)||dto.record_count!==binding.count||!Number.isSafeInteger(dto.record_count)||manualHistoryWire(dto.raw_record)!==binding.wire)return null;
 manualHistoryWire(dto);
 const p=dto.projection;
 if(!object(p)||!['known','partial','unknown'].includes(p.status)||!text(p.display)||!object(p.details)||manualHistoryWire(p.details.original)!==binding.wire||!provenance(p.provenance))return null;
 if(Object.hasOwn(p.provenance,'game_id')&&p.provenance.game_id!==binding.game_id)return null;
 if(p.status==='known'&&dto.raw_record?.status!=='succeeded')return null;
 if(Object.hasOwn(p.details,'logs')){
  const logs=manualLogTail(dto.raw_record.before,dto.raw_record.after);
  if(!logs||!Array.isArray(p.details.logs)||p.details.logs.length!==logs.length)return null;
  for(let i=0;i<logs.length;i++){const row=p.details.logs[i];if(!object(row)||!['known','partial','unknown'].includes(row.status)||!text(row.display)||!object(row.details)||row.details.original!==logs[i]||!provenance(row.provenance)||dto.raw_record.status==='failed'&&row.status==='known')return null}
 }
 return JSON.parse(manualHistoryWire(p));
}
async function queryManualHistoryZh(){
 const binding=syncManualHistoryZh();
 if(!binding||manualZhFlight||currentManualHistoryZh()||busy||watching||manualBusy||planRecoveryBusy)return;
 const epoch=manualZhEpoch,flight={binding,epoch};manualZhFlight=flight;manualRender();
 const current=()=>!pageClosed&&epoch===manualZhEpoch&&sameManualHistory(binding,manualZhObserved)&&sameManualHistory(binding,manualHistoryBinding());
 try{
  const dto=await request('/api/history-zh',{record_index:binding.index});if(!current())return;
  let projection=null;try{projection=validateManualHistoryZh(dto,binding)}catch(_){}
  manualZhCache={binding,epoch,projection,message:projection?'':'中文历史说明未能匹配当前快照；原始记录保留。'};
 }catch(_){if(current())manualZhCache={binding,epoch,projection:null,message:'本步中文说明查询失败；原始记录保留，未执行业务操作。'}}
 finally{if(manualZhFlight===flight)manualZhFlight=null;if(!pageClosed&&manualFocusReady&&manualJournal)manualRender()}
}
function renderManualHistoryZh(){
 const parent=el('manualTraceDetail'),binding=manualHistoryBinding(),cache=currentManualHistoryZh(),p=cache?.projection;
 const section=document.createElement('section'),controls=document.createElement('div'),query=document.createElement('button'),download=document.createElement('button');
 section.setAttribute('data-history-display','');
 query.textContent='查看中文历史说明';query.disabled=!binding||!!manualZhFlight||!!cache||busy||watching||manualBusy||planRecoveryBusy;query.onclick=queryManualHistoryZh;
 download.textContent='下载本步中文说明';download.disabled=!p;download.onclick=downloadManualHistoryZh;controls.appendChild(query);controls.appendChild(download);section.appendChild(controls);
 manualZhControls={query,download};refreshManualHistoryControls();
 const display=document.createElement('p');display.textContent=p?p.display:cache?cache.message:manualZhFlight?'正在查询本步中文历史说明。':'尚未查询本步中文历史说明。';section.appendChild(display);
 const notice=document.createElement('p');notice.textContent='仅供历史只读显示；身份认证未核验，业务结果未核验，不声明当前可执行。仍有78处日志追加点未覆盖，缺少保存上下文的记录保持未知。';section.appendChild(notice);
 if(p){const provenance=document.createElement('p');provenance.textContent='来源用途：历史只读显示；身份认证：未核验；业务验证：否；当前可执行性：不作声明。';section.appendChild(provenance)}
 const details=document.createElement('details'),summary=document.createElement('summary'),raw=document.createElement('pre');summary.textContent='本步原始记录与来源详情';raw.setAttribute('data-exact-raw','');raw.textContent=binding?binding.wire:'原始记录不可核对';if(p)raw.textContent+='\n\n来源原文：\n'+manualHistoryWire(p.provenance);details.appendChild(summary);details.appendChild(raw);section.appendChild(details);parent.appendChild(section);
}
function refreshManualHistoryControls(){
 if(!manualZhControls)return;
 const binding=manualHistoryBinding(),cache=currentManualHistoryZh(),blocked=busy||watching||manualBusy||planRecoveryBusy;
 manualZhControls.query.disabled=blocked||!binding||!!manualZhFlight||!!cache;
 manualZhControls.download.disabled=blocked||!cache?.projection;
}
function downloadManualHistoryZh(){
 const cache=currentManualHistoryZh();if(!cache?.projection)return;
 const p=cache.projection,binding=cache.binding;
 const requestLabel=manualAction(binding.journal.records[binding.index],false);
 const text=['本步中文历史说明','步骤：'+(binding.index+1)+' / '+binding.count,'记录中的请求：'+requestLabel,p.display,'身份认证未核验；业务结果未核验；不声明当前可执行。',...(p.details.logs||[]).map(row=>row.display),'来源原文：'+manualHistoryWire(p.provenance)].join('\n');
 const filename='practice-history-zh-'+binding.game_id.replace(/[^A-Za-z0-9_-]/g,'_')+'-'+binding.index+'.txt';
 if(token&&(text.includes(token)||filename.includes(token))){error('说明包含访问令牌，已阻止下载，请联系维护者。');return}
 if(!sameManualHistory(binding,manualHistoryBinding())||cache!==currentManualHistoryZh())return;
 const blob=new Blob([text],{type:'text/plain;charset=utf-8'}),url=URL.createObjectURL(blob);
 try{const a=document.createElement('a');a.href=url;a.download=filename;a.click()}finally{setTimeout(()=>URL.revokeObjectURL(url),1000)}
}
function clearManualSnapshot(message){clearManualHistoryZh();manualFocusEpoch++;manualJournal=null;manualGameId=null;manualLoadedAt=null;manualStep=0;el('manualTraceDetail').innerHTML='';el('manualTraceInfo').textContent=message;el('manualExportInfo').textContent=''}
function manualFocusLost(){manualFocusReady=false;clearManualSnapshot('焦点已离开，快照已过期；返回后需重新核对。');el('manualLoad').disabled=true;el('manualExport').disabled=true;el('manualRecheck').classList.remove('hidden')}
async function recheckManualFocus(){
 manualFocusReady=false;clearManualSnapshot('焦点已恢复，正在核对；旧快照已过期。');const epoch=manualFocusEpoch,generation=pageGeneration;el('manualLoad').disabled=true;el('manualExport').disabled=true;el('manualRecheck').classList.remove('hidden');
 try{await roomLock(async()=>{if(pageClosed||generation!==pageGeneration||epoch!==manualFocusEpoch)return;const fresh=await request('/api/state',{});if(pageClosed||generation!==pageGeneration||epoch!==manualFocusEpoch)return;if(!fresh||typeof fresh.game_id!=='string'||!fresh.game)throw Error('状态或局标识未知');manualFocusReady=true;el('manualTraceInfo').textContent='已核对服务状态；可重新加载快照，结果只代表加载时。';el('manualRecheck').classList.add('hidden')})}catch(e){if(!pageClosed&&generation===pageGeneration&&epoch===manualFocusEpoch){el('manualTraceInfo').textContent='焦点恢复后核对失败；旧快照已过期，请重新核对。';error(e.message)}}finally{if(!pageClosed&&generation===pageGeneration&&epoch===manualFocusEpoch)lock()}
}
function manualSnapshotStamp(gameId,loadedAt){return '加载时的局快照 · 局ID '+gameId+' · 加载完成时间 '+loadedAt+'（UTC）；不保证此后仍是当前局。'}
function manualBrief(value,limit=3000){if(value===undefined||value===null)return '未知';let v=typeof value==='object'?JSON.stringify(value):String(value);return v.length>limit?v.slice(0,limit)+'…（已截断，完整内容见导出）':v}
function manualSnapshotDiagnostic(snapshot){
 const object=snapshot&&typeof snapshot==='object'&&!Array.isArray(snapshot);
 const schema=object&&Object.hasOwn(snapshot,'schema')?snapshot.schema:undefined;
 const c=object&&Object.hasOwn(snapshot,'completeness')?snapshot.completeness:undefined;
 let format='未知',message='';
 if(schema==='practice-snapshot/v3'){
  format='练习快照第 3 版';
  if(c&&typeof c==='object'&&!Array.isArray(c)){
   // Only combinations emitted by practice_journal.py carry a specific meaning.
   const labels={
    reporter_ending_once:{unknown_missing:'记者一次性标志缺失，不能证明结算历史。'},
    evolution_history:{
     unknown_missing:'进化历史缺失，不能证明完整进化记录。',
     unknown_invalid:'进化历史的格式或内容一致性未通过核对，不能证明完整进化记录。',
     unknown_legacy:'进化历史使用旧版格式，不能证明完整进化记录。',
    },
    practice_character_identity:{
     unknown_missing:'练习角色身份标志缺失，不能证明完整进化记录。',
     unknown_invalid:'练习角色身份标志格式异常或无法识别，不能证明完整进化记录。',
    },
   };
   const entries=Object.entries(c);
   message=entries.map(([key,value])=>Object.hasOwn(labels,key)&&typeof value==='string'&&Object.hasOwn(labels[key],value)
    ?labels[key][value]:'未识别的完整性诊断，含义未知。').join('');
   if(!entries.some(([key])=>Object.hasOwn(labels,key)))message+='未识别：缺少记者一次性标志诊断';
  }else message=c===undefined?'第 3 版快照缺少完整性诊断，完整性未知。':'未识别的完整性诊断，格式异常。';
 }else if(schema==='practice-snapshot/v2'){
  format='练习快照第 2 版';
  if(c!==undefined)message='未识别的第 2 版快照完整性诊断，完整性未知。';
 }else message='未识别的快照格式，不能判断完整性。';
 const raw={...(schema===undefined?{}:{schema}),...(c===undefined?{}:{completeness:c})};
 return `<p><b>快照格式：</b>${esc(format)}${message?'；<b>诊断：</b>'+esc(message):''}</p>`
  +manualOriginalHTML('快照格式与完整性诊断原文',raw);
}
function manualSnapshot(snapshot){
 const diagnostic=manualSnapshotDiagnostic(snapshot),f=snapshot?.fields;if(!f||typeof f!=='object'||Array.isArray(f))return diagnostic+'<p>快照未知。</p>';
 const row=(label,value)=>`<div><b>${esc(label)}：</b>${esc(manualBrief(value))}</div>`;
 return diagnostic+row('回合',f.turn)+row('体力 / 上限',(f.hp??'未知')+' / '+(f.max_hp??'未知'))+row('心情',f.mood)+row('五维（内部值，非游戏显示值）',f.stats)+row('技能点',f.skill_pt)+row('设施等级',f.facilities)+row('设施分支（熟练标记）',f.branches)+row('开拓点',f.pioneer)+row('岛训券',f.ticket)+row('待处理事件队列',Array.isArray(f.pending_events)?'共 '+f.pending_events.length+' 项；名称与上下文见原文详情。':'队列格式未知。')+manualOriginalHTML('待处理事件原文',f.pending_events)+row('完成 / 失败',(f.done===true?'是':f.done===false?'否':'未知')+' / '+(f.failed===true?'是':f.failed===false?'否':'未知'));
}
function manualOriginalHTML(label,value){let raw;try{raw=manualHistoryWire(value)}catch(_){raw='未提供完整原始数据'}return '<details><summary>'+escapeRaw(label)+'</summary><pre data-exact-raw>'+escapeRaw(raw)+'</pre></details>'}
function manualLogs(before,after,projection){
 const node=document.createElement('div'),logs=manualLogTail(before,after);
 node.setAttribute('data-history-display','');
 if(!logs){node.textContent='本步日志未知（缺少连续的前后日志快照）；完整内容见原文详情。';return node}
 if(!logs.length){node.textContent='本步没有新增日志。';return node}
 const projected=projection?.details?.logs;
 for(let i=0;i<Math.min(logs.length,100);i++){
  const row=document.createElement('div');row.textContent=Array.isArray(projected)&&projected.length===logs.length&&projected[i]?.details?.original===logs[i]?projected[i].display:'本步日志名称或历史上下文未核实';
  const details=document.createElement('details'),summary=document.createElement('summary'),raw=document.createElement('span');summary.textContent='日志原文';raw.setAttribute('data-exact-raw','');raw.textContent=logs[i];details.appendChild(summary);details.appendChild(raw);row.appendChild(details);node.appendChild(row);
 }
 if(logs.length>100){const count=document.createElement('p');count.textContent='本步共 '+logs.length+' 条，仅显示前100条；完整内容见导出。';node.appendChild(count)}return node;
}
function manualAction(record,includeOriginalHint=true){
 const action=record?.action;
 if(!action||typeof action!=='object'||Array.isArray(action))return '行动类型未核实';
 const routes={'/api/action':'行动','/api/event':'事件选项','/api/resolve-event':'结算事件','/api/friend-outing':'友人外出','/api/auto-step':'自动游玩','/api/plan-submit':'提交设施计划','/api/buy-skill':'购买技能','/api/race-conflict':'选择赛事来源','/api/finish-episode':'完成终局','/api/clinic':'医疗','/api/evolve':'进化'};
 const route=Object.hasOwn(action,'route')?action.route:null;
 const label=typeof route==='string'&&Object.hasOwn(routes,route)?routes[route]:'行动类型未核实';
 const selection=Object.hasOwn(action,'selection')?action.selection:null;
 if(selection&&typeof selection==='object'&&!Array.isArray(selection)){
  const keys=Object.keys(selection);
  if(route==='/api/action'&&Object.hasOwn(selection,'action')){
   const n=selection.action;
   if(Number.isInteger(n)&&n>=0&&n<=8&&
      (keys.length===1||(n===7&&keys.every(key=>['action','race_id','race_rank','rank_source'].includes(key))))){
    return n<names.length?actions[n]+'训练':actions[n];
   }
  }else if(route==='/api/event'&&keys.length===1&&Object.hasOwn(selection,'choice')){
   const choice=selection.choice;
   if(Number.isInteger(choice)&&choice>=0&&choice<=1023)return '事件选项（第 '+(choice+1)+' 项）';
  }else if(route==='/api/clinic'&&keys.length===1&&Object.hasOwn(selection,'target')&&lazinessKeys.includes(selection.target)){
   return '医疗（目标：'+conditionName(selection.target)+'）';
  }else if(route==='/api/buy-skill'&&record.status==='succeeded'&&keys.length===1&&Object.hasOwn(selection,'name')){
   const name=selection.name,before=record.before,after=record.after;
   const previous=before?.fields?.skills,next=after?.fields?.skills;
   if(typeof name==='string'&&typeof action.game_id==='string'&&action.game_id&&
      (before?.schema==='practice-snapshot/v2'||before?.schema==='practice-snapshot/v3')&&after?.schema===before.schema&&
      before.game_id===action.game_id&&after.game_id===action.game_id&&
      Array.isArray(previous)&&Array.isArray(next)&&!previous.includes(name)&&next.length===previous.length+1&&next[previous.length]===name&&
      Array.from(previous).every((key,index)=>typeof key==='string'&&next[index]===key)){
    const skill=skillSourceProjection(name);
    if(skill.status==='known')return '购买技能（'+skill.display+'）';
   }
  }
 }
 return label+(includeOriginalHint?'；选择内容见原文详情':'');
}
function manualRender(){
 syncManualHistoryZh();
 if(!manualJournal){el('manualTraceDetail').innerHTML='';return}
 const records=manualJournal.records;
 const initial=`<h3>起始快照</h3>${manualSnapshotDiagnostic(manualJournal.initial_state)}`;
 if(!records.length){el('manualTraceDetail').innerHTML=initial+'<p>此快照没有步骤记录。</p>';return}
 manualStep=Math.max(0,Math.min(manualStep,records.length-1));const r=records[manualStep]||{};syncManualHistoryZh();
 const status=r.status==='succeeded'?'操作成功':r.status==='failed'?'操作失败':r.status==='unknown'?'结果未知':'状态未知';
 el('manualTraceDetail').innerHTML=initial+`<div class="toolbar"><button onclick="moveManualTrace(-1)" ${manualStep===0?'disabled':''}>上一步</button><button onclick="moveManualTrace(1)" ${manualStep===records.length-1?'disabled':''}>下一步</button><label>跳转步骤 <select id="manualTraceJump">${records.map((_,i)=>`<option value="${i+1}" ${i===manualStep?'selected':''}>${i+1}</option>`).join('')}</select></label><button onclick="jumpManualTrace()">跳转</button></div><p><b>第 ${manualStep+1} / ${records.length} 步</b> · ${esc(status)}</p><p><b>行动：</b>${escapeRaw(manualAction(r))}</p>${manualOriginalHTML('本步行动原文',r.action)}<div class="layout"><div><h3>行动前状态</h3>${manualSnapshot(r.before)}</div><div><h3>行动后状态</h3>${manualSnapshot(r.after)}</div></div><p><b>结果与错误：</b>${r.error===null?'未记录错误；结果见原文详情。':'有失败或未知诊断；见原文详情。'}</p>${manualOriginalHTML('本步结果与错误原文',{result:r.result,error:r.error})}<p class="sub">原始快照、完整日志与随机状态保存在导出中；不能据此保证重现。</p>`;
 const heading=document.createElement('h3');heading.textContent='本步新增日志';el('manualTraceDetail').appendChild(heading);el('manualTraceDetail').appendChild(manualLogs(r.before,r.after,currentManualHistoryZh()?.projection));renderManualHistoryZh();
}
function moveManualTrace(delta){if(!manualJournal)return;manualStep+=delta;manualRender()}
function jumpManualTrace(){if(!manualJournal)return;const n=Number(el('manualTraceJump').value);if(!Number.isInteger(n)||n<1||n>manualJournal.records.length){error('步骤编号无效。');return}error('');manualStep=n-1;manualRender()}
function validateManualTrace(data,expected){if(!data||typeof data.game_id!=='string'||data.game_id!==expected||data.journal?.game_id!==expected||data.journal?.schema!=='practice-journal/v2'||!Array.isArray(data.journal.records))throw Error('记录格式或练习局身份不匹配，请刷新页面后核对。');return data.journal}
async function readManualTrace(exporting){
 if(manualBusy||busy||watching||planRecoveryBusy||!manualFocusReady||!state?.game_id)return;
 const expected=state.game_id,generation=pageGeneration,focusEpoch=manualFocusEpoch;manualBusy=true;busy=true;error('');lock();
 try{await roomLock(async()=>{
  if(pageClosed||generation!==pageGeneration||!manualFocusReady||focusEpoch!==manualFocusEpoch)return;
  const data=await request(exporting?'/api/trace-export':'/api/trace',{});
  const fresh=await request('/api/state',{});
  if(pageClosed||generation!==pageGeneration||!manualFocusReady||focusEpoch!==manualFocusEpoch)return;
  if(!fresh||typeof fresh.game_id!=='string'||!fresh.game)throw Error('当前练习局身份未知，请重新加载。');
  const journal=validateManualTrace(data,fresh.game_id);
  if(state?.game_id!==expected)throw Error('页面练习局已变化，请重新查看。');
  state=fresh;render(state);const loadedAt=new Date().toISOString();
  if(exporting){
   const json=JSON.stringify(journal,null,2);if(token&&json.includes(token))throw Error('记录包含访问令牌，已阻止下载，请联系维护者。');
   const blob=new Blob([json],{type:'application/json;charset=utf-8'}),url=URL.createObjectURL(blob);
   try{const a=document.createElement('a');a.href=url;a.download='practice-snapshot-'+fresh.game_id.replace(/[^A-Za-z0-9_-]/g,'_')+'-'+loadedAt.replace(/[:.]/g,'-')+'.json';a.click()}finally{setTimeout(()=>URL.revokeObjectURL(url),1000)}
   el('manualExportInfo').textContent='已请求下载：'+manualSnapshotStamp(fresh.game_id,loadedAt);
  }else{manualJournal=journal;manualGameId=fresh.game_id;manualLoadedAt=loadedAt;manualStep=0;el('manualTraceInfo').textContent=manualSnapshotStamp(manualGameId,manualLoadedAt)+' 已加载 '+journal.records.length+' 步。';manualRender()}
 })}catch(e){if(!pageClosed&&generation===pageGeneration&&focusEpoch===manualFocusEpoch){clearManualSnapshot('读取失败，记录已清除；请重新加载快照。');error(e.message)}}finally{manualBusy=false;if(!pageClosed&&generation===pageGeneration){busy=false;lock()}}
}
function loadManualTrace(){return readManualTrace(false)}
function exportManualTrace(){return readManualTrace(true)}

// Read the room's committed journal for the newest event receipt. This view
// neither submits an action nor changes the on-demand history selection.
function eventReceiptTitle(value) {
 const titles={'七つの塚を経て、繋がる':'走过七座古冢，连起往昔','逃せない歴史のひと欠片':'不容错过的历史片段','歴史を輝かせるために':'为了让历史闪耀'};
 return isEventSourceText(value)?(Object.hasOwn(titles,value)?titles[value]:eventReceiptChinese(displayText(value))||'事件名称未收录'):'事件名称未知';
}
function eventReceiptChinese(value){
 return isEventSourceText(value)&&/\p{Script=Han}/u.test(value)&&!/[\p{Script=Hiragana}\p{Script=Katakana}]/u.test(value)?value:null;
}
function eventReceiptNames(head,before,view,previous){
 const game=previous?.game,live=game?.event;
 const sameHead=live&&['title','source','kind','event_id','random_event_id','event_instance_id','occurrence_turn',
  'event_content_version','event_owner_id','event_owner_kind','training_action','repeatable_instance_version']
  .every(key=>live[key]===head[key])&&
  (live.automatic===true?head.automatic!==false&&live.choices?.length===0&&head.choices?.length===1:
   live.automatic===false&&head.automatic!==true&&operationGameEqual(live.choices,head.choices));
 const bound=previous?.game_id===view.game_id&&previous.state_revision===view.state_revision-1&&
  sameHead&&eventReceiptMatches(before,game);
 const display=bound&&typeof queuedEventDisplay==='function'?queuedEventDisplay(game):null;
 let local=typeof projectStoryEvent==='function'?projectStoryEvent(head):null;
 if(!local&&head.kind==='chrono_training_practice'&&head.random_event_id==='chrono_training_practice_2'&&
    typeof projectPostActionPracticeEvent==='function'){
  // Match the saved queue against the same native preview, even after reload.
  const turn=before.turn;
  const event={...head,_classified:head._classified??true,automatic:head.automatic??false,
   classification:head.classification??'player_choice'};
  local=projectPostActionPracticeEvent({event,turn,turn_in_progress:before.turn_in_progress,
   camp_training:(turn>=37&&turn<=40)||(turn>=61&&turn<=64)});
 }
 return {
  title:eventReceiptChinese(display?.title)||eventReceiptChinese(local?.title)||eventReceiptTitle(head.title),
  choice(index){
   const row=display?.choices?.[index];
   const label=(bound?live:head).choices?.[index]?.label;
   return (row?.index===index?eventReceiptChinese(row.label):null)||eventReceiptChinese(local?.choices?.[index])||
    (isEventSourceText(label)?eventReceiptChinese(displayText(label)):null);
  },
 };
}
function eventReceiptCondition(row){
 if(row?.kind!=='condition_resolution'||row.condition_drawn!==true||!isEventSourceText(row.condition_candidate))return null;
 const {condition_blocked:blocked,condition_already_present:held,condition_granted:granted}=row;
 if([blocked,held,granted].some(flag=>typeof flag!=='boolean')||[blocked,held,granted].filter(Boolean).length!==1)return null;
 const name=eventReceiptChinese(eventReceiptStatusName(row.condition_candidate))||'候选状态';
 return name+'：'+(blocked?'被幸运体质抵消':held?'原已持有，本次未新增':'实际赋予');
}
function eventReceiptStat(value){return value<=1200?value:1200+Math.floor((value-1200)/2)}
function eventReceiptFrame(snapshot,gid){
 return snapshot?.game_id===gid&&['practice-snapshot/v2','practice-snapshot/v3'].includes(snapshot.schema)&&
  snapshot.fields&&typeof snapshot.fields==='object'&&!Array.isArray(snapshot.fields)?snapshot.fields:null;
}
function eventReceiptList(value,set=false){
 if(set&&value&&['set','frozenset'].includes(value.$type)&&Object.keys(value).length===2)value=value.items;
 return Array.isArray(value)&&Array.from(value).every(x=>typeof x==='string')?value:null;
}
function eventReceiptMatches(fields,game){
 // The trace endpoint has no revision. Confirm the read against the fresh
 // room revision and these native values, including the visible log tail.
 return !!fields&&!!game&&['turn','turn_in_progress','hp','max_hp','mood','skill_pt','pioneer','fans_estimate','fans_complete']
  .every(key=>Object.hasOwn(fields,key)&&fields[key]===game[key])&&
  Array.isArray(fields.stats)&&fields.stats.length===5&&Array.from(fields.stats).every(Number.isSafeInteger)&&
  operationGameEqual(fields.stats.map(eventReceiptStat),game.stats)&&
  Array.isArray(fields.log)&&Array.isArray(game.log)&&operationGameEqual(fields.log.slice(-80),game.log)&&
  Array.isArray(fields.event_outcomes)&&Array.isArray(game.event_outcomes)&&fields.event_outcomes.length===game.event_outcomes.length;
}
function eventReceiptSkill(name){
 const choice=skillSourceProjection(name);
 return choice.status==='known'?choice.display:isEventSourceText(name)?name:'技能名称未知';
}
function eventReceiptStatusName(name){
 const label=conditionName(name);
 return label==='状态未知'&&isEventSourceText(name)?name:label;
}
function eventReceiptChanges(before,after){
 const lines=[],unknown=[];
 const signed=n=>n>0?'+'+n:String(n);
 const change=(label,oldValue,value,shown=x=>String(x))=>{
  if (![oldValue,value,value-oldValue].every(Number.isSafeInteger)){unknown.push(label);return}
  if(oldValue!==value)lines.push(label+' '+shown(oldValue)+' → '+shown(value)+'（'+signed(value-oldValue)+'）');
 };
 if([before.stats,after.stats].every(values=>Array.isArray(values)&&values.length===5&&Array.from(values).every(Number.isSafeInteger))){
  names.forEach((name,i)=>change(name,eventReceiptStat(before.stats[i]),eventReceiptStat(after.stats[i])));
 }else unknown.push('五维');
 const moods=['','很差','较差','普通','不错','很好'];
 change('心情',before.mood,after.mood,n=>moods[n]||String(n));
 for(const [label,key] of [['技能点','skill_pt'],['体力','hp'],['体力上限','max_hp'],['粉丝估计','fans_estimate'],
  ['开拓点','pioneer'],['岛训券','ticket'],['固有等级变化','unique_level_delta']])change(label,before[key],after[key]);
 if(typeof before.fans_complete==='boolean'&&typeof after.fans_complete==='boolean'&&before.fans_complete!==after.fans_complete)
  lines.push('粉丝记录：'+(after.fans_complete?'完整':'仅已知部分'));

 for(const [field,label,name,set] of [['conditions','状态',eventReceiptStatusName,true],['skills','已学技能',eventReceiptSkill,false]]){
  const oldList=eventReceiptList(before[field],set),newList=eventReceiptList(after[field],set);
  if(!oldList||!newList){unknown.push(label);continue}
  const gone=[...new Set(oldList)].filter(value=>!newList.includes(value)).map(name);
  const added=[...new Set(newList)].filter(value=>!oldList.includes(value)).map(name);
  if(added.length)lines.push('新增'+label+'：'+added.join('、'));
  if(gone.length)lines.push('移除'+label+'：'+gone.join('、'));
 }
 for(const [field,label] of [['hints','技能提示'],['npc_bond','人员羁绊']]){
  const a=before[field],b=after[field];
  const levels=value=>value&&typeof value==='object'&&!Array.isArray(value)&&!Object.hasOwn(value,'$type')&&Object.values(value).every(Number.isSafeInteger);
  if(!levels(a)||!levels(b)){unknown.push(label);continue}
  for(const key of new Set([...Object.keys(a),...Object.keys(b)])){
   const hasA=Object.hasOwn(a,key),hasB=Object.hasOwn(b,key);
   const identity=field==='hints'?eventReceiptSkill(key):({yayoi:'理事长',reporter:'记者'}[key]||key);
   const name=label+' '+identity;
   if(hasA&&hasB)change(name,a[key],b[key],n=>field==='hints'?'Lv'+n:String(n));
   else if(field==='hints')lines.push(name+' '+(hasA?'Lv'+a[key]:'无')+' → '+(hasB?'Lv'+b[key]:'无'));
   else unknown.push(name);
  }
 }
 if(Array.isArray(before.bonds)&&Array.isArray(after.bonds)&&before.bonds.length===after.bonds.length&&
    Array.isArray(before.cards)&&operationGameEqual(before.cards,after.cards)&&before.cards.length===before.bonds.length){
  before.bonds.forEach((bond,i)=>change('支援卡羁绊（第 '+(i+1)+' 槽'+
   (isEventSourceText(before.cards[i]?.name)?' '+displayText(before.cards[i].name):'')+'）',bond,after.bonds[i]));
 }else unknown.push('支援卡羁绊');
 return {lines,unknown};
}

function projectCommittedEventReceipt(trace,view,previous){
 const journal=validateManualTrace(trace,view.game_id);
 const record=journal.records.at(-1);
 if(!record||record.status!=='succeeded'||record.error!==null||record.action?.game_id!==view.game_id)return '';
 const before=eventReceiptFrame(record.before,view.game_id),after=eventReceiptFrame(record.after,view.game_id);
 if(!before||!eventReceiptMatches(after,view.game))throw Error('Trace and current state do not match');
 const oldOutcomes=before.event_outcomes,newOutcomes=after.event_outcomes;
 if(!Array.isArray(oldOutcomes)||!operationGameEqual(oldOutcomes,newOutcomes.slice(0,oldOutcomes.length)))
  throw Error('Event records do not form a committed append');
 const added=newOutcomes.slice(oldOutcomes.length);
 const {route,selection}=record.action;
 const direct=route==='/api/event'||route==='/api/resolve-event';
 if(!direct&&!added.length)return '';
 if(!Array.isArray(before.pending_events)||!Array.isArray(after.pending_events))throw Error('Pending queue unavailable');

 const head=before.pending_events[0];
 let action='行动中的事件结算',settledNames=null;
 if(direct){
  if(!head||!selection||typeof selection!=='object'||Array.isArray(selection))throw Error('Event identity unavailable');
  settledNames=eventReceiptNames(head,before,view,previous);
  const keys=Object.keys(selection);
  if(route==='/api/event'){
   const index=selection.choice;
   if(keys.length!==1||!Object.hasOwn(selection,'choice')||!Number.isSafeInteger(index)||index<0||index>1023)
    throw Error('Committed choice unavailable');
   const label=settledNames.choice(index);
   action='选择第 '+(index+1)+' 项'+(label?'（'+label+'）':'');
  }else{
   if(keys.length)throw Error('Invalid continue selection');
   action='继续';
  }
 }
 const lines=[(direct?'最近事件回执 · '+settledNames.title:'最近事件回执')+' · '+action];
 if(added.length){
  const titleFor=row=>{
   const raw=row?.event??row?.title;
   return settledNames&&raw===head.title?settledNames.title:eventReceiptTitle(raw);
  };
  lines.push('新增事件记录 '+added.length+' 条：'+added.map(row=>{
   const title=titleFor(row);
   return row?.kind==='duplicate_random_event'?title+'（重复，本次未发放）':title;
  }).join('、'));
  for(const row of added){
   const reason=eventReceiptCondition(row);
   if(reason)lines.push('状态结算 · '+titleFor(row)+' · '+reason);
  }
 }
 if(!operationGameEqual(before.pending_events,after.pending_events)){
  const remaining=before.pending_events.slice(direct?1:0);
  const queued=[];
  for(const item of after.pending_events){
   const old=remaining.findIndex(value=>operationGameEqual(value,item));
   if(old>=0)remaining.splice(old,1);
   else queued.push(eventReceiptTitle(item?.title));
  }
  lines.push('待办队列 '+before.pending_events.length+' → '+after.pending_events.length+
    (queued.length?'，新增：'+queued.join('、'):''));
 }
 const changes=eventReceiptChanges(before,after);
 lines.push('本次操作净变动：'+(changes.lines.length?changes.lines.join(' · '):
  changes.unknown.length?'已核对的数值和状态未变化。':'记录中的数值及状态未变化。'));
 if(changes.unknown.length)lines.push('暂无法核对：'+changes.unknown.join('、'));
 if(added.length>1||before.turn!==after.turn)lines.push('净变动包含同一步的结算或回合推进。');
 return lines.join('\n');
}

function withCurrentEventDisplay(view,fresh){
 if(Object.hasOwn(view.game,'event_display')||!Object.hasOwn(fresh.game,'event_display'))return view;
 return {...view,game:{...view.game,event_display:fresh.game.event_display}};
}

let eventReceiptObserved=null,eventReceiptQueued=null,eventReceiptLoading=false;
async function loadCommittedEventReceipt(){
 if(eventReceiptLoading||!eventReceiptQueued)return;
 const job=eventReceiptQueued;
 eventReceiptQueued=null;
 eventReceiptLoading=true;
 const current=()=>eventReceiptObserved===job.binding&&pageGeneration===job.generation&&!pageClosed&&!pendingOperation()&&
   state?.game_id===job.game_id&&state?.state_revision===job.revision;
 let text='';
 try{
  if(!current())return;
  const trace=job.readTrace?await request('/api/trace',{}):null;
  if(!current())return;
  // The transaction response may omit the current event's view-only DTO.
  const fresh=await request('/api/state',{});
  if(!current())return;
  if(fresh?.game_id!==job.game_id||fresh.state_revision!==job.revision||!sameEventOperationGame(fresh.game,state.game))
   throw Error('Room revision changed during receipt read');
  const displayed=withCurrentEventDisplay(state,fresh);
  if(displayed!==state){
   state=displayed;
   job.binding.view=displayed;
   renderEventPanel(displayed);
  }
  if(job.readTrace)text=projectCommittedEventReceipt(trace,fresh,job.previous);
  if(!text&&job.expected)text='本次事件的实际变动暂无法核对。';
 }catch(_){
  if(job.expected)text='本次事件的实际变动暂无法核对。';
 }finally{
  if(current())showCommittedEventReceipt(text);
  eventReceiptLoading=false;
  if(eventReceiptQueued)void loadCommittedEventReceipt();
 }
}
function showCommittedEventReceipt(text){
 const panel=el('eventOperationReceipt');
 if(!panel)return;
 if(panel.textContent!==text)panel.textContent=text;
 panel.classList.toggle('hidden',!text);
}
function renderCommittedEventReceipt(data){
 if(!el('eventOperationReceipt'))return data;
 const previous=eventReceiptObserved;
 const blocked=pendingOperation();
 if(previous&&previous.game_id===data.game_id&&previous.revision===data.state_revision&&
    previous.generation===pageGeneration&&previous.blocked===blocked&&sameEventOperationGame(previous.view.game,data.game))
  return withCurrentEventDisplay(data,previous.view);
 const sameGame=previous?.game_id===data.game_id&&previous.generation===pageGeneration;
 const outcomeCount=Array.isArray(data.game.event_outcomes)?data.game.event_outcomes.length:null;
 const expected=!!(sameGame&&data.state_revision>previous.revision&&
   (previous.hadEvent||(outcomeCount!==null&&previous.outcomeCount!==null&&outcomeCount>previous.outcomeCount)));
 const skipped=!!(sameGame&&data.state_revision>previous.revision+1);
 const job={game_id:data.game_id,revision:data.state_revision,generation:pageGeneration,blocked,expected,
   hadEvent:!!data.game.event,outcomeCount,view:data};
 eventReceiptObserved=job;
 eventReceiptQueued=null;
 showCommittedEventReceipt('');
 if(pageClosed||blocked||typeof job.game_id!=='string'||!job.game_id||
    !Number.isSafeInteger(job.revision)||job.revision<=0)return data;
 const readTrace=expected||skipped||!sameGame||previous.blocked;
 const readNextEvent=!!data.game.event&&!Object.hasOwn(data.game,'event_display');
 if(!readTrace&&!readNextEvent)return data;
 if(expected)showCommittedEventReceipt('正在核对本次事件的实际变动…');
 eventReceiptQueued={...job,readTrace,binding:job,previous:previous?.view};
 void loadCommittedEventReceipt();
 return data;
}

function renderManualPanel(data) {
 if(manualJournal&&manualGameId!==data.game_id)clearManualSnapshot('练习局已变化，旧记录已清除；可重新加载快照。');
 el('manualLoad').disabled=el('manualExport').disabled=busy||watching||planRecoveryBusy||planUncertain||!!pendingTraining()||!manualFocusReady;el('manualRecheck').classList.toggle('hidden',manualFocusReady);el('manualRecheck').disabled=busy||watching||planRecoveryBusy;if(manualJournal)manualRender();
}
