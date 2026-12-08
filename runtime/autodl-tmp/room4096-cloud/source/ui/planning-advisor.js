// Keep read results bound to the room revision and the exact local construction draft.
const planningReads=new Map();
let budgetView=null;
// An explicit, cancellable PPO run owns one facility phase and the exact next draft.
let ppoFacilityRun=null;

function planningScope(data){
 return advisorScope(data);
}
function planningBlocked(data){
 return advisorBlocked||data.state_revision<advisorSeenRevision||busy||watching||planRecoveryBusy||
  trainingRecoveryBlocked||pendingTraining()||pendingOperation()||pendingPlan()||pendingSingleSkill()||
  pendingEvolution()||pendingRace()||raceIsActive(data);
}
function planningRead(kind,body,redraw,roomDraft=null){
 const identity=JSON.stringify(body),key=advisorGoal+'/'+identity,cached=planningReads.get(kind);
 if(cached?.key===key&&cached.roomDraft===roomDraft)return cached;
 const record={key,roomDraft};
 const room=roomPolicy(state);
 planningReads.set(kind,record);
 const pending=timeCoach()?jcRead(kind,body):fetch('/api/advisor-'+kind,{cache:'no-store',signal:AbortSignal.timeout(kind==='skills'?120000:30000),
  headers:{'X-Room-Token':token,'X-Advisor-Snapshot':identity}}).then(async response=>{
  const result=await response.json();
  if(!response.ok)throw Error(result.error||'无法读取当前建议。');
  return result;
 });
 pending.then(result=>{
  if(result.game_id!==body.game_id||result.state_revision!==body.state_revision||
     (kind==='facility'&&!operationGameEqual(result.draft,body.draft))||(!room&&!result.advice))
   throw Error('建议与当前局面不一致。');
  record.data=room?result:result.advice;
 }).catch(e=>{record.error=e.name==='TimeoutError'?'计算超时，请重新查看。':e.message}).finally(()=>{
  if(planningReads.get(kind)===record&&state?.game_id===body.game_id&&state.state_revision===body.state_revision)redraw(state);
 });
 return record;
}
function adviceLine(parent,text,tag='p'){
 const node=document.createElement(tag);node.textContent=text;parent.append(node);return node;
}
function retryPlanning(status,kind,redraw){
 const button=document.createElement('button');button.type='button';button.textContent='重新查看';
 button.onclick=()=>{planningReads.delete(kind);redraw(state)};status.append(' ',button);
}

function renderFacilityAdvisor(data){
 if(typeof renderPoolAdvice==='function')renderPoolAdvice(data);
 const panel=el('facilityAdvisor');if(!panel)return;
 const scope=planningScope(data),g=data.game;
 el('recommendPlan').textContent=scope?'生成固定规则草稿':'生成推荐草稿';
 el('fixedPlanNote').classList.toggle('hidden',scope);
 const active=scope&&g.planning&&!g.done&&!g.event;
 panel.classList.toggle('hidden',!active);
 if(!active){ppoFacilityRun=null;planningReads.delete('facility');return}
 el('facilityAdvisorTitle').textContent=timeCoach()?'日本杯用时策略 · 本期建设':'实验建设模型';
 el('facilityTrialResult').hidden=timeCoach();
 el('facilityLoad').textContent=timeCoach()?'加载日本杯用时策略':'加载并查看实验建设建议';
 const status=el('facilityAdviceStatus'),body=el('facilityAdviceBody'),load=el('facilityLoad'),next=el('facilityNext');
 body.replaceChildren();next.hidden=true;next.onclick=null;load.hidden=facilityModelLoaded;
 const blocked=planningBlocked(data)||planUncertain;
 load.disabled=blocked||!!advisorRequest;
 if(blocked){ppoFacilityRun=null;status.textContent=data.state_revision<advisorSeenRevision?'局面已更新，请刷新后查看建设建议。':'当前操作确认后可查看建设建议。';return}
 if(!facilityModelLoaded){planningReads.delete('facility');status.textContent=facilityLoadNote||(timeCoach()?'日本杯用时策略尚未加载。':'加载本地建设模型可比较本期可行计划。');return}
 const snapshot={game_id:data.game_id,state_revision:data.state_revision,draft:draft.map(c=>({type:c.type,branch:c.branch}))};
 if(roomPolicy(data)){
  ppoFacilityRun=null;
  const original=draft;
  if(original.length){
   planningReads.delete('facility');
   status.textContent='请清空页面建设草稿，再查看当前单次设施候选。';
   return;
  }
  const record=planningRead('facility',snapshot,renderFacilityAdvisor,original);
  if(record.error){status.textContent=record.error;retryPlanning(status,'facility',renderFacilityAdvisor);return}
  if(!record.data){status.textContent='正在采样当前单次设施候选…';return}
  try{
   status.textContent='当前单次设施候选';
   renderRoomChoices(body,data,'facility',record.data,
    ()=>planningReads.get('facility')===record&&draft===original&&!planUncertain,original);
  }catch(e){status.textContent=e.message}
  return;
 }
 const ppo=data.jc_policy==='ppo256';
 const runKey=choices=>JSON.stringify([snapshot.game_id,snapshot.state_revision,data.jc_model_sha256,choices]);
 const key=runKey(snapshot.draft);
 if(ppoFacilityRun&&(!ppo||ppoFacilityRun.key!==key))ppoFacilityRun=null;
 if(ppoFacilityRun){
  const run=ppoFacilityRun, stop=adviceLine(body,'停止自动建设','button');
  stop.type='button';stop.onclick=()=>{
   if(ppoFacilityRun===run){ppoFacilityRun=null;renderFacilityAdvisor(state)}
  };
 }
 const record=planningRead('facility',snapshot,renderFacilityAdvisor);
 if(record.error){ppoFacilityRun=null;status.textContent=record.error;retryPlanning(status,'facility',renderFacilityAdvisor);return}
 const a=record.data;
 if(!a){status.textContent='正在比较当前前缀后的建设计划…';return}
 const labels=steps=>steps.map(c=>c.label).join(' → ')||'无';
 const step=a.steps[0];
 if(ppo){
  const build=a.finish===false&&a.steps.length===1&&a.selected==='build:'+step.type+':'+Number(step.branch);
  const finish=a.finish===true&&!a.steps.length&&a.prefix.length>0&&a.selected==='finish';
  if(!build&&!finish){ppoFacilityRun=null;status.textContent='PPO 建设回执与草稿不一致。';return}
 }
 status.textContent=step?'下一步建议加入 '+step.label:'当前前缀已构成建议计划，可以确认。';
 adviceLine(body,'已选前缀（含页面草稿） '+labels(a.prefix)+'。已用 '+a.used+' / '+a.capacity+' 格，剩余 '+a.remaining+' 格。');
 if(a.steps.length){
  const list=document.createElement('ol');
  for(const c of a.steps)adviceLine(list,c.label,'li');
  body.append(list);
 }
 adviceLine(body,'追加共 '+a.cost+' 格，确认后余 '+a.remaining_after+' 格。'
  +(a.finish?'按以上顺序选完，再点「确认计划并继续」。':''));
 const details=document.createElement('details');adviceLine(details,'预计建成顺序与建议依据','summary');
 adviceLine(details,'本地模型比较 '+a.records_considered+' 个候选。'+a.reason);body.append(details);
 next.textContent=ppo&&a.finish?'按采样结果确认计划':'将下一项加入草稿';
 if(step||ppo&&a.finish){
  next.hidden=false;next.disabled=!!record.submitted;
  next.onclick=()=>{
   if(planningReads.get('facility')!==record||state.game_id!==snapshot.game_id||
      state.state_revision!==snapshot.state_revision||planningBlocked(state)||planUncertain||
      JSON.stringify(draft.map(c=>({type:c.type,branch:c.branch})))!==JSON.stringify(snapshot.draft))return;
   if(ppo){
    if(record.submitted||state.jc_policy!=='ppo256'||state.jc_model_sha256!==data.jc_model_sha256)return;
    record.submitted=true;
    if(a.finish){ppoFacilityRun=null;return confirmPlan()}
    if(ppoFacilityRun)ppoFacilityRun.key=runKey([...snapshot.draft,{type:step.type,branch:step.branch}]);
   }
   chooseBuild(step.type,step.branch);
  };
  if(ppo){
   const apply=next.onclick, run=ppoFacilityRun;
   if(run){
    queueMicrotask(()=>{if(ppoFacilityRun===run&&run.key===key)apply()});
   }else if(!record.submitted){
    const start=adviceLine(body,'自动执行本期 PPO 建设','button');
    start.type='button';start.onclick=()=>{
     if(ppoFacilityRun||record.submitted||planningReads.get('facility')!==record||
        state!==data||planningBlocked(state)||planUncertain)return;
     ppoFacilityRun={key};
     apply();
    };
   }
  }
 }
}

function openSkillBudget(){
 if(!planningScope(state)||planningBlocked(state))return;
 budgetView={game:state.game_id,turn:state.game.turn};planningReads.delete('skills');renderSkillBudget(state);
}
function renderSkillBudget(data){
 const panel=el('budgetAdvisor');if(!panel)return;
 const scope=planningScope(data),g=data.game;
 panel.classList.toggle('hidden',!scope);
 if(!scope){budgetView=null;planningReads.delete('skills');return}
 const status=el('budgetStatus'),body=el('budgetBody'),button=el('budgetOpen');
 el('budgetAdvisorTitle').textContent=timeCoach()?'日本杯用时策略 · 购物决策':'技能点方案';
 button.textContent=timeCoach()?'查看日本杯买／等建议':'查看技能点方案';
 button.onclick=timeCoach()&&!advisorLoaded?()=>askAdvisor(true):openSkillBudget;
 body.replaceChildren();
 const blocked=planningBlocked(data)||legacySkillBlocks(data)||!!g.event||g.turn_in_progress||g.done;
 button.hidden=false;button.disabled=blocked;
 if(blocked){
  status.textContent=g.done?'本局技能购买已结束。':g.event||g.turn_in_progress?'当前事件或回合结算完成后可查看预算。':
   data.state_revision<advisorSeenRevision?'局面已更新，请刷新后查看预算。':'当前操作确认后可查看预算。';
  return;
 }
 if(timeCoach()&&!advisorLoaded){
  button.disabled=blocked||!!advisorRequest;button.textContent='加载日本杯用时策略';status.textContent=eventLoadNote||'需要配套教练及购物权重。';return;
 }
 if(roomPolicy(data)&&!g.final_shop){
  button.hidden=true;
  status.textContent=g.planning?'确认设施后，请在普通回合的行动建议中查看购技候选。':'购技候选见本回合行动建议。';
  return;
 }
 if(timeCoach()&&g.planning){button.hidden=true;status.textContent='先手动完成建设，再查看本回合购物建议。';return}
 if(timeCoach()&&g.race_results?.some(r=>r.reward_status==='conflict')){
  button.hidden=true;status.textContent='请先核对赛后奖励来源。';return;
 }
 const windowOpen=timeCoach()&&[48,60].includes(g.turn);
 if(!g.final_shop&&!windowOpen&&(budgetView?.game!==data.game_id||budgetView.turn!==g.turn)){
  planningReads.delete('skills');
  status.textContent=timeCoach()?'目前保留技能点，中期购买窗口为第 48、60 回合。':
   budgetView?.game===data.game_id?'回合已更新，可按当前报价重新查看。':'按本局商店价格比较当前可买组合。';
  return;
 }
 button.hidden=true;
 const record=planningRead('skills',{game_id:data.game_id,state_revision:data.state_revision},renderSkillBudget);
 if(record.error){status.textContent=record.error;retryPlanning(status,'skills',renderSkillBudget);return}
 const a=record.data;
 if(!a){status.textContent=jointCoach(data)?'正在按本局报价计算联合模型建议，可继续手动操作。':
  timeCoach()&&g.final_shop?'正在副本上按 36 场平均原始过线秒比较终局购物方案，可继续手动操作。':'正在按本局报价计算技能点方案，可继续手动操作。';return}
 if(timeCoach()){renderCoachShopping(data,a,status,body,record);return}
 if(a.status!=='ready'){status.textContent=(a.limits||[]).join(' ')||'当前商店暂不能规划。';return}
 status.textContent=(a.phase==='final_shop'?'终局方案':'当前预算方案')+' · '+a.points_before+' 点可用，计划用 '+(a.points_before-a.points_after)+' 点，余 '+a.points_after+' 点；已知练习评价增量 '+a.known_gain+' 分。';
 if(a.steps.length){
  const list=document.createElement('ol');list.id='budgetSteps';
  const earlier=new Set();
  for(const s of a.steps){
   const label=s.display_name||s.name;
   let prerequisite='';
   if(s.prerequisite){
    const shown=shopSkillName(s.prerequisite),quote=g.shop.find(row=>row.name===s.name);
    const status=quote?.prerequisite_met?'（已满足）':earlier.has(s.prerequisite)?'（按前序购买）':'';
    prerequisite=' · 前置 '+(shown==='名称未收录'?s.prerequisite:shown)+status;
   }
   adviceLine(list,label+' · 提示 Lv'+s.hint+' · '+s.cost+' 点 · '+s.points_before+' → '+s.points_after+' 点 · 已知增量 '+s.known_gain+' 分'+prerequisite,'li');
   earlier.add(s.name);
  }
  const index=g.shop.findIndex(s=>s.name===a.steps[0].name&&!s.learned);
  const target=el('shop').querySelectorAll(':scope > button')[index];
  if(target&&!target.disabled){
   const locate=adviceLine(body,'定位第一项购买按钮 · '+(a.steps[0].display_name||a.steps[0].name),'button');locate.type='button';
   locate.onclick=()=>{if(planningReads.get('skills')===record&&!planningBlocked(state)){target.scrollIntoView({block:'center'});target.focus({preventScroll:true})}};
  }
  body.append(list);
 }else adviceLine(body,'本次方案没有需要购买的技能。');
 adviceLine(body,a.phase==='final_shop'?'按顺序在下方商店逐项购买，购买成功后更新方案。':
  '若等到终局，可先保留全部 '+a.reserve_if_wait+' 点，等待新技能或提示折扣。');
 if(a.phase==='final_shop'&&a.points_after>0)adviceLine(body,'可留余下的 '+a.points_after+' 点。方案按可核定的评价增量取舍，单纯花光余额没有额外评价。');
 const details=document.createElement('details');adviceLine(details,'评分来源、未计入项目与限制','summary');
 adviceLine(details,'费用取自本局商店，增量取自练习房已知技能评分。技能点余额本身不计分。');
 if(a.optimality)adviceLine(details,a.optimality+'。');
 for(const note of a.limits||[])adviceLine(details,note);
 for(const row of a.unknown||[])adviceLine(details,[row.name,row.reason].filter(Boolean).join(' · '));
 const sources=new Map();
 for(const step of a.steps){
  const row=g.shop.find(s=>s.name===step.name);
  for(const url of row?.sources||[]){
   if(typeof url!=='string'||!url.startsWith('https://'))continue;
   if(!sources.has(url))sources.set(url,[]);
   sources.get(url).push(step.display_name||step.name);
  }
 }
 for(const [url,skills] of sources){
  const line=document.createElement('p'),link=document.createElement('a');
  link.href=url;link.target='_blank';link.rel='noopener noreferrer';
  link.textContent=skills.join('、')+' · 商店资料';
  line.append(link);details.append(line);
 }
 body.append(details);
}

function renderCoachShopping(data,a,status,body,record){
 const steps=a.steps||[];
 if(roomPolicy(data)){
  if(a.status==='blocked'){status.textContent=a.reason||'当前阶段无法购物。';return}
  try{
   status.textContent='终局商店 · PPO 采样动作及其他候选。';
   renderRoomChoices(body,data,'skills',a,()=>planningReads.get('skills')===record);
  }catch(e){status.textContent=e.message}
  return;
 }
 if(data.jc_policy==='ppo256'){
  if(a.status==='blocked'){status.textContent=a.reason||'当前阶段无法购物。';return}
  if(a.action!==undefined&&!['buy','wait','finish'].includes(a.action)){status.textContent='购物建议无法核对，请重新查看。';return}
  const step=a.action==='buy'?a:steps[0];
  if(a.action==='buy'&&(!step.name||!Number.isFinite(step.cost))){status.textContent='购买建议缺少技能或价格，请重新查看。';return}
  status.textContent=step?'PPO256 建议购买下一项。':'PPO256 建议停止购买。';
  if(step){
   adviceLine(body,(step.display_name||step.name)+' · '+step.cost+' 点');
   const i=data.game.shop.findIndex(s=>s.name===step.name&&!s.learned);
   const target=el('shop').querySelectorAll(':scope > button')[i];
   if(target&&!target.disabled){const locate=adviceLine(body,'定位购买按钮 · '+(step.display_name||step.name),'button');locate.type='button';
    locate.onclick=()=>{if(planningReads.get('skills')===record&&!planningBlocked(state)){target.scrollIntoView({block:'center'});target.focus({preventScroll:true})}}}
   adviceLine(body,'请在原商店手动购买；状态更新后会读取下一项建议。');
  }
  return;
 }
 const label=k=>({wait:'保留技能点',rating_budget:'原技能预算',learned:'学习购物组合',senko_middle:'先行中距离组合',
  alternative:'备选组合',draw_condition_trial:'闸位条件组合'}[k]||k);
 if(a.status==='blocked'){status.textContent=a.reason||'当前阶段无法购物。';return}
 const terminal=data.game.final_shop;
 if(!terminal){
  status.textContent=steps.length?'本回合购买窗口 · 建议购入下列技能。':'本回合建议等待，保留 '+a.points_before+' 点，直接选择回合行动即可。';
  if(a.reason)adviceLine(body,a.reason);
 }else if(a.mode==='joint'){
  status.textContent='联合模型终局方案 · '+(steps.length?'建议按下列顺序购买。':'建议保留余额。');
  adviceLine(body,'完成购买并结束练习后，可查看实际成品的 36 场个人平均原始过线用时。');
 }else{
  status.textContent=Number.isFinite(a.mean_raw_seconds)?'终局候选实测 · '+label(a.selected)+'。'+(steps.length?'建议按下列顺序购买。':'建议保留余额。')+'选中方案的 36 场个人平均原始过线用时 '+a.mean_raw_seconds.toFixed(3)+' 秒。':'未得到可核验的终局计时。';
 }
 if(steps.length){
  const list=document.createElement('ol');list.id='coachShopSteps';
  for(const s of steps)adviceLine(list,(s.display_name||s.name)+' · '+s.cost+' 点 · '+s.points_before+' → '+s.points_after+' 点','li');
  const i=data.game.shop.findIndex(s=>s.name===steps[0].name&&!s.learned);
  const target=el('shop').querySelectorAll(':scope > button')[i];
  if(target&&!target.disabled){
   const locate=adviceLine(body,'定位第一项购买按钮 · '+(steps[0].display_name||steps[0].name),'button');
   locate.onclick=()=>{if(planningReads.get('skills')===record&&!planningBlocked(state)){target.scrollIntoView({block:'center'});target.focus({preventScroll:true})}};
  }
  body.append(list);
 }
 adviceLine(body,'当前 '+a.points_before+' 点，按此方案后余 '+a.points_after+' 点。购买需在原商店手动确认。');
 if(terminal&&a.candidates?.length){
  const details=document.createElement('details');adviceLine(details,'比较终局候选的实测用时','summary');
  for(const c of a.candidates){
   if(Number.isFinite(c.mean_raw_seconds))adviceLine(details,label(c.label)+' · '+c.mean_raw_seconds.toFixed(3)+' 秒 · '+c.sample_count+' 场 · 余 '+c.points_after+' 点');
  }
  body.append(details);
 }
 for(const note of a.limits||[])adviceLine(body,note);
 if(a.unknown?.length){
  const details=document.createElement('details');adviceLine(details,'未核定的技能项目','summary');
  for(const note of a.unknown)adviceLine(details,typeof note==='string'?note:
   [note.display_name||note.name,note.reason||note.status].filter(Boolean).join(' · '));
  body.append(details);
 }
}
