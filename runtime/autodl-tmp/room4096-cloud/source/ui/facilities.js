// Construction draft, submission and recovery, and facility panels.
let draft=[],draftKey=null,planUncertain=true,planRecoveryBusy=false;
try{planUncertain=localStorage.getItem(planLockKey)!==null}catch(_){}

function planKey(g){return JSON.stringify([g.turn,g.plan_space,g.plan_used,g.plan,g.facilities,g.branches])}
function canRecommendDraft(g){
 return g?.planning===true&&!g.event&&!g.done&&Array.isArray(g.choices)
  &&!pageClosed&&!reconnectActive&&trainingMode!=='unknown'&&!busy&&!watching&&!trainingRecoveryBlocked
  &&!planUncertain&&!planRecoveryBusy&&!pendingPlan()&&!pendingOperation()&&!pendingTraining()
  &&!pendingEvolution()&&!pendingSingleSkill()&&!pendingRace()&&!raceIsActive()
  &&typeof globalThis.navigator?.locks?.request==='function';
}
async function recommendDraft(){
 const expected=state,g=expected?.game;
 if(!canRecommendDraft(g))return;
 // Drafts stay local; skip rather than queue behind another tab's operation.
 try{
  await navigator.locks.request(roomLockKey,{ifAvailable:true},lock=>{
   if(!lock||state!==expected||!canRecommendDraft(g))return;
   let remaining=g.plan_space-g.plan_used;
   const order=g.turn===13?[5,0,1,4,2,3]:[0,1,2,3,4,5];
   draft=[];for(const type of order){const c=g.choices.find(x=>x.type===type&&x.branch===false&&x.cost<=remaining);if(c){draft.push({...c});remaining-=c.cost}}
   draftKey=planKey(g);renderDraft(g);
  });
 }catch(_){if(state===expected&&!pageClosed)error('无法使用房间操作锁，请稍后再试。')}
}
function renderDraft(g){el('draftList').innerHTML=draft.length?'<b>建设草稿（尚未提交）</b>'+draft.map((c,i)=>`<div>${esc(c.label)} <button onclick="moveDraft(${i},-1)" ${i===0||busy?'disabled':''}>上移</button> <button onclick="moveDraft(${i},1)" ${i===draft.length-1||busy?'disabled':''}>下移</button> <button onclick="removeDraft(${i})" ${busy?'disabled':''}>移除</button></div>`).join(''):'<span class="sub">尚无推荐草稿。</span>';el('finishPlan').disabled=planUncertain||busy||watching||(!g.plan.length&&!draft.length);if(typeof renderFacilityAdvisor==='function'&&typeof state!=='undefined'&&state?.game===g)renderFacilityAdvisor(state)}
function moveDraft(i,delta){if(busy||watching||planUncertain)return;const j=i+delta;if(i<0||i>=draft.length||j<0||j>=draft.length)return;const next=draft.slice();[next[i],next[j]]=[next[j],next[i]];draft=next;renderDraft(state.game)}
function removeDraft(i){if(busy||watching||planUncertain||i<0||i>=draft.length)return;draft=draft.filter((_,index)=>index!==i);renderDraft(state.game)}
function chooseBuild(type,branch){if(busy||watching||planUncertain||!state?.game?.planning)return;const g=state.game;if(draft.length&&draftKey!==planKey(g)){error('建设状态已变化，请重新生成草稿。');return}const c=g.choices.find(x=>x.type===type&&x.branch===branch);if(!c){error('该设施当前不可选。');return}const i=draft.findIndex(x=>x.type===type);const used=draft.reduce((n,x)=>n+x.cost,0)-(i<0?0:draft[i].cost)+c.cost;if(used>g.plan_space-g.plan_used){error('草稿超过可用格数，请先移除其他设施。');return}draft=i<0?[...draft,{...c}]:draft.map((row,index)=>index===i?{...c}:row);draftKey=planKey(g);error('');renderDraft(g)}

function roomPlanChoices(g,choices){
 if(!g.planning||g.event||g.done||!Array.isArray(g.choices)||!Array.isArray(choices)||
    choices.length>6||!Number.isSafeInteger(g.plan_space)||!Number.isSafeInteger(g.plan_used))return null;
 const seen=new Set(),rows=[];
 let used=g.plan_used;
 for(const item of choices){
  const {type,branch}=item||{};
  if(!Number.isInteger(type)||type<0||type>5||typeof branch!=='boolean'||seen.has(type))return null;
  const row=g.choices.find(c=>c.type===type&&c.branch===branch);
  if(!row||!Number.isSafeInteger(row.cost)||row.cost<0)return null;
  seen.add(type);rows.push(row);used+=row.cost;
 }
 return used<=g.plan_space?rows:null;
}
function setRoomDraft(expected,original,rows){
 const g=expected.game;
 if(state!==expected||planningBlocked(expected)||planUncertain||
    draft!==original||draft.length&&draftKey!==planKey(g))return;
 const choices=roomPlanChoices(g,rows);
 if(!choices)return;
 draft=choices.map(row=>({...row}));draftKey=planKey(g);error('');renderDraft(g);
}
function roomFacilityAction(data,choice,original){
 const g=data.game;
 const rows=roomPlanChoices(g,original);
 if(!rows)return null;
 const {room_action:tag,index,type,branch,delta,ticket}=choice||{};
 if(tag==='plan_select'){
  const selected=roomPlanChoices(g,[{type,branch}]);
  if(rows.length||!selected||typeof ticket!=='string'||!ticket||
     Object.keys(choice).sort().join(',')!=='branch,room_action,ticket,type')return null;
  const key=planKey(g);
  return {label:'选择 '+selected[0].label,confirm:'确认此设施并继续',
   next:{route:'/api/plan-submit',body:{choices:[{type,branch}]}},
   apply:()=>{
    if(state!==data||draft!==original||draft.length||planUncertain||planningBlocked(data)||planKey(g)!==key)return;
    const originalKey=draftKey;
    // confirmPlan captures the choices before its first await. Keep the selection
    // out of the editable draft during preflight and any recovery.
    draft=selected;draftKey=key;
    try{return confirmPlan(data)}finally{draft=original;draftKey=originalKey}
   }};
 }
 if(tag==='plan_finish'){
  if(!rows.length&&!g.plan.length)return null;
  return {label:'提交建设计划',confirm:'确认计划并继续',
   next:{route:'/api/plan-submit',body:{choices:original.map(({type,branch})=>({type,branch}))}},
   apply:()=>{if(draft===original)return confirmPlan(data)}};
 }
 if(!Number.isInteger(index))return null;
 const current=rows[index];
 const edit={room_action:tag,index};
 let label;
 if(tag==='plan_add'||tag==='plan_replace'){
  const adding=tag==='plan_add';
  if(adding?(index!==rows.length||rows.some(row=>row.type===type)):
     (!current||current.type!==type||current.branch===branch))return null;
  const option=g.choices.find(row=>row.type===type&&row.branch===branch);
  if(!option)return null;
  rows[index]=option;
  Object.assign(edit,{type,branch});
  label=adding?'加入草稿 '+option.label:'替换 '+current.label+' → '+option.label;
 }else if(tag==='plan_move'){
  if(!current||![-1,1].includes(delta)||!rows[index+delta])return null;
  [rows[index],rows[index+delta]]=[rows[index+delta],current];
  edit.delta=delta;
  label=(delta<0?'上移 ':'下移 ')+current.label;
 }else if(tag==='plan_remove'){
  if(!current)return null;
  rows.splice(index,1);
  label='移除 '+current.label;
 }else return null;
 if(!roomPlanChoices(g,rows))return null;
 return {label,next:{draft_edit:edit},apply:()=>setRoomDraft(data,original,rows)};
}
// Facility business validator. The shared operation layer must explicitly register this
// exact function and provide both the original response and a separate status read.
function validatePlanOperation(p,response,business,fresh){
 const id=x=>typeof x==='string'&&/^[A-Za-z0-9_-]{1,128}$/.test(x), b=p?.body;
 if(!p||!['/api/plan-submit','/api/plan-cancel'].includes(p.route)||!id(p.expected_game_id)||!Number.isSafeInteger(p.expected_revision)||p.expected_revision<0||!b||!id(b.id)||b.game_id!==p.expected_game_id)throw Error('设施操作身份未知');
 const keys=Object.keys(b).sort().join(',');
 if(p.route==='/api/plan-submit'){
  if(keys!=='choices,game_id,id'||!Array.isArray(b.choices)||b.choices.length>6||b.choices.some(c=>!c||Object.keys(c).sort().join(',')!=='branch,type'||!Number.isInteger(c.type)||c.type<0||c.type>5||typeof c.branch!=='boolean'))throw Error('设施提交内容无效');
 }else if(keys!=='game_id,id')throw Error('设施取消内容无效');
 const r=response?.plan_submission, q=business?.plan_submission;
 const valid=x=>x&&x.id===b.id&&x.game_id===b.game_id&&x.current_game===true&&['committed','rejected'].includes(x.status)&&(x.error===null||typeof x.error==='string');
 if(!valid(r)||!valid(q)||!operationGameEqual(r,q))throw Error('设施回执未知或不一致');
 if(!operationStateShape(fresh)||fresh.game_id!==p.expected_game_id||fresh.state_revision<p.expected_revision)throw Error('设施当前状态未知');
 let resultState=null;
 if(p.route==='/api/plan-submit'&&r.status==='committed'){
  if(!Number.isSafeInteger(p.expected_revision+1)||!operationStateShape(response)||response.game_id!==p.expected_game_id||response.state_revision!==p.expected_revision+1||fresh.state_revision<response.state_revision||(fresh.state_revision===response.state_revision&&!operationGameEqual(fresh.game,response.game)))throw Error('设施提交版本或状态未知');
  resultState=response;
 }
 return {status:r.status,state:resultState,business:r};
}
function planOperationReady(route){return typeof operationPlanValidatorRegistered==='function'&&operationPlanValidatorRegistered(route,validatePlanOperation)===true&&typeof submitOperationResultLocked==='function'}
async function confirmPlan(roomExpected=null){
 if(busy||watching||planRecoveryBusy||syncPlanLock()||pendingTraining()||pendingRace()||raceIsActive()||pendingOperation())return;
 const g=state?.game, expected=state;if(!g||draft.length&&draftKey!==planKey(g)){error('建设状态已变化，请核对后重新生成草稿。');return}if(!g.plan.length&&!draft.length)return;
 if(roomExpected&&(expected!==roomExpected||!roomPlanChoices(g,draft)))return;
 const choices=draft.map(c=>({type:c.type,branch:c.branch})), expectedPlan=planKey(g);busy=true;error('');lock();
 try{await roomLock(async()=>{
  assertActionClear();const room=await operationEnabled();if(room&&!planOperationReady('/api/plan-submit'))throw Error('设施持久操作校验接口尚未注册，未发送。');
  const fresh=await request('/api/state');if(fresh.game_id!==expected.game_id||((room||roomExpected)&&fresh.state_revision!==expected.state_revision)||planKey(fresh.game)!==expectedPlan)throw Error('练习局或建设状态已变化，请刷新后核对。');
  assertActionClear();if(!globalThis.crypto?.randomUUID)throw Error('无法生成提交标识，操作已暂停。');
  const body={id:crypto.randomUUID(),game_id:expected.game_id,choices};
  if(!room){const pending={id:body.id,game_id:body.game_id};const raw=JSON.stringify(pending);localStorage.setItem(planLockKey,raw);if(localStorage.getItem(planLockKey)!==raw)throw Error('设施保护记录保存失败，未发送。');planUncertain=true;const data=await request('/api/plan-submit',body);await acceptLegacyPlanResult(pending,raw,data);return}
  const result=await submitOperationResultLocked('/api/plan-submit',body,fresh,room);
  if(result?.type!=='operation-result'||result.route!=='/api/plan-submit'||!['committed','rejected'].includes(result.status)||!operationStateShape(result.fresh))throw Error('设施操作结果未知。');
  draft=[];draftKey=null;state=result.fresh;render(state);if(result.status==='rejected')error('设施计划未提交：'+displayText(result.business?.error||'请核对计划。'));
 });}catch(e){if(e.operationState){state=e.operationState;render(state)}error((pendingOperation()?'设施提交结果待核对，不会重发。':'')+e.message)}finally{busy=false;lock()}
}
async function acceptLegacyPlanResult(pending,raw,data,cancel=false){
 const r=data?.plan_submission;if(!r||r.id!==pending.id||r.game_id!==pending.game_id||r.current_game!==true||!['committed','rejected'].includes(r.status))throw Error('提交状态未知，请稍后查询。');
 const fresh=await request('/api/state');if(fresh.game_id!==pending.game_id||localStorage.getItem(planLockKey)!==raw)throw Error('练习局或提交保护记录已变化。');
 localStorage.removeItem(planLockKey);if(localStorage.getItem(planLockKey)!==null)throw Error('提交保护记录无法清除。');planUncertain=false;draft=[];draftKey=null;state=fresh;render(state);if(cancel)el('status').textContent=r.status==='committed'?'计划已经提交，无法取消；已显示当前状态。':'待核对提交已取消；请核对当前计划。';else if(r.status==='rejected')error('设施计划未提交：'+displayText(r.error||'请核对计划。'));
}
async function recoverPlan(){return resolvePendingPlan(false)}
async function cancelPlan(){return resolvePendingPlan(true)}
async function resolvePendingPlan(cancel){
 if(pendingRace()||raceIsActive()||planRecoveryBusy||watching||(busy&&!reconnectActive))return;
 planRecoveryBusy=true;if(!reconnectActive)busy=true;lock();try{await roomLock(async()=>{
  const raw=localStorage.getItem(planLockKey);if(raw===null){planUncertain=false;state=await request('/api/state');render(state);return}
  let pending;try{pending=JSON.parse(raw)}catch(_){throw Error('旧版提交记录缺少标识，请保留记录并人工检查。')}
  if(!pending||typeof pending.id!=='string'||typeof pending.game_id!=='string')throw Error('提交记录缺少标识，请人工检查。');
  const durable=await operationEnabled();const fresh=await request('/api/state');if(fresh.game_id!==pending.game_id)throw Error('旧版提交属于其他练习局，保护保留。');
  if(durable){const data=await request('/api/plan-status',{id:pending.id,game_id:pending.game_id});const r=data?.plan_submission;if(!r||r.id!==pending.id||r.game_id!==pending.game_id)throw Error('旧版提交状态未知。');throw Error('旧版提交查询结果：'+r.status+'；记录保留，请人工核对。')}
  const data=await request(cancel?'/api/plan-cancel':'/api/plan-status',{id:pending.id,game_id:pending.game_id});await acceptLegacyPlanResult(pending,raw,data,cancel);
 });}catch(e){planUncertain=true;error('设施提交结果待核对，不会重发。'+e.message)}finally{planRecoveryBusy=false;if(!reconnectActive)busy=false;lock()}
}

// 说明依据本地 engine.py facility_choices/specialty_up 与 preview.py、island_preview.py；不是台服实测。
function facilityEffect(c){
 if(!Number.isInteger(c?.type)||c.type<0||c.type>5||!Number.isInteger(c.level)||c.level<1||c.level>(c.type===5?3:5)||typeof c.branch!=='boolean'||(c.type===5&&c.branch)||(c.level<3&&c.branch))return '效果资料未知。';
 if(c.type===5)return '模型中影响岛训效果及人员分布；具体结果依赖当前状态。';
 if(c.level<3)return '模型中影响合宿和岛训预览；具体结果依赖当前状态。';
 return c.branch?'模型中影响合宿与岛训预览；同等级对应基础与岛训效果低于本能，费用依当前候选。':'模型中影响合宿与岛训预览；同等级对应基础与岛训效果高于熟练，并影响擅长率。';
}
function facilityChoiceGroups(g){
 if(!Array.isArray(g.choices))return '<span class="sub">候选设施未知。</span>';
 if(!g.choices.length)return '<span class="sub">当前没有可选设施。</span>';
 const groups=new Map();
 for(const c of g.choices){if(!c||!Number.isInteger(c.type)||c.type<0||c.type>5||typeof c.branch!=='boolean')continue;const key=c.type;if(!groups.has(key))groups.set(key,[]);groups.get(key).push(c)}
 if(!groups.size)return '<span class="sub">候选设施数据不可识别。</span>';
 return [...groups.entries()].map(([type,items])=>`<div class="choice-group"><b>${esc(facilityNames[type])}</b><div class="choice-options">${items.map(c=>`<div class="choice-option"><button onclick="chooseBuild(${c.type},${c.branch})" ${busy||watching||planUncertain?'disabled':''}>${esc(c.label??'候选设施')}</button><p class="sub">费用：${Number.isFinite(c.cost)&&c.cost>=0?esc(c.cost)+'格':'未知'} · 目标等级：${Number.isInteger(c.level)?'Lv'+esc(c.level):'未知'}<br>${esc(facilityEffect(c))}</p></div>`).join('')}</div></div>`).join('');
}
function facilityOverview(g){
 const levels=Array.isArray(g?.facilities)?g.facilities:[],branches=Array.isArray(g?.branches)?g.branches:[];
 return '<b>已建成设施（当前等级）</b>'+facilityNames.map((name,i)=>{const lv=levels[i];let label='未知';if(Number.isInteger(lv)&&lv>=0&&lv<=(i===5?3:5)){label=lv===0?'未建':'Lv'+lv;if(i<5&&lv>=3)label+=branches[i]===true?' · 熟练':branches[i]===false?' · 本能':' · 分支未知'}return `<div class="facility"><span>${esc(name)}</span><strong>${esc(label)}</strong></div>`}).join('');
}
function facilityQueueText(g){
 if(planUncertain)return '设施提交结果待核对；计划状态未知，不能当作已建成。';
 if(!Array.isArray(g.plan))return '计划状态未知。';
 const labels=g.plan.map(c=>typeof c?.label==='string'?c.label:'设施信息未知').join(' → ');
 if(g.planning===true)return '服务端规划中（尚未确认）：'+(labels||'暂无项目')+'；页面草稿另列于建设区。';
 if(g.planning===false)return '已确认但尚未建成的计划：'+(labels||'当前无待建项目')+'。';
 return '计划是否已确认未知：'+(labels||'暂无可显示项目')+'。';
}
function facilityProgress(g){
 const ticket=Number.isFinite(g.ticket)&&g.ticket>=0?g.ticket+'张':'未知';
 if(!Number.isInteger(g.plan_space)||g.plan_space<=0||!Number.isFinite(g.pioneer)||g.pioneer<0)return '岛训券 '+ticket+' · 本期前后半门槛未知。';
 const half=Math.floor(g.plan_space/2)*100,full=g.plan_space*100;
 const mark=n=>g.pioneer>=n?'已达到门槛':'未达到门槛';
 return `开拓点 ${g.pioneer} · 前半 ${g.pioneer} / ${half}（${mark(half)}） · 后半 ${g.pioneer} / ${full}（${mark(full)}） · 岛训券 ${ticket}。门槛不代表已结算；合宿期间可能延后，实际建成和待建以列表为准。`;
}
function decisionReminder(g){
 const t=Number.isInteger(g.turn)?g.turn:null;
 const next=t===null?null:[12,24,36,48,60].find(x=>x>=t);
 const ev=t===null?'下一评价会回合未知':next===undefined?'本局评价会已结束':`第${next}回合行动后评价 · ${next===t?'本回合':`距该回合${next-t}回合`}`;
 const pointsKnown=Number.isFinite(g.pioneer)&&g.pioneer>=0;
 const firstPlanPending=(t===1||t===2)&&g.planning===false&&g.plan_space===0;
 const threshold=Number.isInteger(g.plan_space)&&g.plan_space>0?g.plan_space*100:null;
 let progress='开拓进度未知';
 if(firstPlanPending)progress=(pointsKnown?`开拓点 ${g.pioneer}`:'开拓点未知')+'（首期建设尚未开始）';
 else if(pointsKnown&&Number.isSafeInteger(threshold))progress=`开拓点 ${g.pioneer} / ${threshold}`;
 const ticket=Number.isFinite(g.ticket)?`${g.ticket}张`:'数量未知';
 return `${ev} · ${progress} · 岛训券 ${ticket}；第72回合结束进入URA时剩余券失效。`;
}

function renderConstruction(g) {
 const construction=el('construction');
 const recommend=el('recommendPlan');
 if(recommend)recommend.disabled=!canRecommendDraft(g);
 construction.classList.toggle('hidden',!g.planning||!!g.event);el('buildInfo').textContent=`本期可用${g.plan_space}格。已选${g.plan_used}格。`;
 el('buildChoices').innerHTML=facilityChoiceGroups(g);
 el('planList').textContent=facilityQueueText(g);if(!planUncertain&&draft.length&&draftKey!==planKey(g)){draft=[];draftKey=null}renderDraft(g);el('decisionReminder').textContent=decisionReminder(g);
}

function renderFacilities(g) {
 el('facilities').innerHTML=facilityOverview(g);
 el('facilityQueue').textContent=facilityQueueText(g);el('pioneer').textContent=facilityProgress(g);el('evaluations').innerHTML=g.evaluations.map(esc).join('<br>');
}
