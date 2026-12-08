// Advice reads are bound to the displayed game, revision and selected target.
let advisorKey='', advisorLoaded=false, advisorRequest=null;
let advisorChannel=null, advisorSeenRevision=-1;
let eventModelLoaded=false, eventLoadNote='', modelStatusRead=false, advisorBlocked=true;
let facilityModelLoaded=false, facilityLoadNote='';
let eventAdvice=null;
let advisorGoal='practice',goalGame='',coachProfile=null,coachDigests=[],autoRankKey='';
const jointCoach=data=>data?.jc_coach_mode==='joint';
const coachAutomatic=data=>jointCoach(data)||data?.jc_coach_mode==='auto';
const roomArchitecture='deep4096_room256', roomActionSchema='jc-room-action/v1';
const roomPolicy=data=>data?.jc_policy==='ppo256'&&data.jc_architecture===roomArchitecture;
function timeCoach(){return advisorGoal==='japan-cup-time'}
function advisorScope(data){
 return data?.configuration?.schema==='practice-config.user-island.v1'&&
  (timeCoach()?(data.jc_coach_eligible===true||coachAutomatic(data)):advisorGoal==='practice'&&data.six_card_advisor===true);
}
function selectAdvisorGoal(value){
 if(!state?.jc_coach_eligible||coachAutomatic(state)||
    ![state.six_card_advisor?'practice':'none','japan-cup-time'].includes(value))return;
 advisorGoal=value;goalGame=state.game_id;
 try{sessionStorage.setItem('six-card-advice-goal',JSON.stringify([goalGame,value]))}catch(_){}
 advisorKey='';advisorRequest=eventAdvice=coachProfile=null;
 advisorLoaded=eventModelLoaded=facilityModelLoaded=modelStatusRead=false;
 eventLoadNote=facilityLoadNote='';
 planningReads.clear();budgetView=null;
 lock();
}
async function jcRead(kind,body){
 if(ppoLoadPending||ppoNeedsRefresh)throw Error('PPO 权重状态待核对，请重新加载。');
 const pool=coachAutomatic(state)||!state.six_card_advisor, digests=coachDigests;
 const joint=jointCoach(state), jointSha=state.jc_model_sha256, ppo=state.jc_policy==='ppo256';
 const room=roomPolicy(state), schema=state.jc_room_action_schema;
 const options={cache:'no-store',signal:AbortSignal.timeout(kind==='skills'?300000:60000),headers:{'X-Room-Token':token}};
 if(kind==='status'||kind==='load'){
  options.method='POST';options.headers['Content-Type']='application/json';options.body=JSON.stringify(body);
 }else options.headers['X-Advisor-Snapshot']=JSON.stringify(body);
 const response=await fetch('/api/jc-coach-'+kind,options);
 const result=await response.json();
 if(!response.ok)throw Error(result.error||'日本杯建议读取失败。');
 if(result.goal!=='japan-cup-time'||result.pool!==pool||result.game_id!==body.game_id||
    result.state_revision!==body.state_revision)throw Error('用时策略回执与局面不一致。');
 if(joint){
  if(!result.loaded||result.mode!=='joint'||!/^[a-f0-9]{64}$/.test(jointSha)||result.model_sha256!==jointSha)
   throw Error('联合权重回执与本局开局权重不一致。');
  if(ppo){
   if(result.policy!=='ppo256')throw Error('PPO 回执策略与当前局不一致。');
   if(room&&(schema!==roomActionSchema||result.architecture!==roomArchitecture||
      result.room_action_schema!==schema))throw Error('练习房动作契约与当前局不一致。');
   if(!room&&result.architecture===roomArchitecture)throw Error('PPO 回执架构与当前局不一致。');
   if(!room&&(kind==='turn'||kind==='event')&&!result.required_action){
    if(!Array.isArray(result.ranking)||!Number.isSafeInteger(result.selected)||
       result.ranking.filter(row=>row.id===result.selected).length!==1)throw Error('PPO 采样动作与合法候选不一致。');
   }
  }
 }else if(result.mode==='joint'||kind!=='status'&&kind!=='load'&&
    (!result.loaded||digests[0]!==result.coach_sha256||digests[1]!==result.shop_sha256))
  throw Error('日本杯配套权重身份已变化，请重新加载策略。');
 return result;
}

function advisorStage(g){
 if(g.done)return '练习已结束。';
 if(g.event){
  if(g.event.automatic)return '当前为自动结算事件。';
  if(!g.event.choices?.length)return '当前事件没有可排序的选项。';
  if(g.event.choices?.length===1)return '当前事件只有一个选项。';
  return eventModelLoaded?'多选事件建议见下方原选项。':'可在当前多选事件内加载模型并查看建议。';
 }
 if(g.planning)return '当前为设施规划阶段，可在建设区查看建议。';
 if(g.final_shop)return '当前为终局购买阶段，可在技能商店查看购技建议。';
 if(g.race_results?.some(r=>r.reward_status==='conflict'))return '请先手动核对赛后奖励来源。';
 if(g.turn_in_progress||!g.legal?.length)return '当前阶段没有可供模型排序的回合行动。';
 return '';
}

function renderSixCardAdvisor(data,blocked){
 const panel=el('sixCardAdvisor');
 if(!panel)return;
 const manual=data.configuration?.schema==='practice-config.user-island.v1';
 if(manual&&typeof BroadcastChannel==='function'){
  if(!advisorChannel){
   advisorChannel=new BroadcastChannel('six-card-advisor-revision');
   advisorChannel.onmessage=({data:revision})=>{
    if(revision?.type==='models'&&revision.game===state?.game_id&&(revision.goal??'practice')===advisorGoal){
     if(advisorRequest?.loading)return;
     modelStatusRead=false;advisorLoaded=eventModelLoaded=false;eventAdvice=advisorRequest=null;
     facilityModelLoaded=false;
     if(timeCoach()){planningReads.clear();autoRankKey=''}
     if(!busy&&!watching)lock();
     return;
    }
    if(!Number.isSafeInteger(revision)||revision<=advisorSeenRevision)return;
    advisorSeenRevision=revision;
    if(!state||state.state_revision>=revision)return;
    advisorRequest=null;el('advisorList').replaceChildren();
    el('advisorRank').disabled=el('advisorLoad').disabled=true;
    el('advisorStatus').textContent='其他页面已更新练习局，请刷新后重新查看。';
    eventAdvice=null;
    if(state.game.event)renderEventPanel(state);
    if(typeof renderFacilityAdvisor==='function'){renderFacilityAdvisor(state);renderSkillBudget(state)}
    if(typeof renderJapanCup==='function')renderJapanCup(state);
    if(typeof renderPoolAdvice==='function')renderPoolAdvice(state);
   };
  }
  if(data.state_revision>advisorSeenRevision){
   advisorSeenRevision=data.state_revision;
   advisorChannel.postMessage(data.state_revision);
  }
 }
 const auto=coachAutomatic(data);
 const eligible=manual&&(data.jc_coach_eligible===true||auto);
 panel.classList.toggle('hidden',!eligible);
 if(!eligible){advisorKey='';advisorLoaded=eventModelLoaded=facilityModelLoaded=false;advisorRequest=eventAdvice=null;modelStatusRead=false;return}
 if(goalGame!==data.game_id){
  goalGame=data.game_id;advisorGoal=auto?'japan-cup-time':data.six_card_advisor?'practice':'none';
  if(!auto)try{const saved=JSON.parse(sessionStorage.getItem('six-card-advice-goal'));if(saved?.[0]===goalGame&&saved[1]==='japan-cup-time')advisorGoal=saved[1]}catch(_){}
 }
 const joint=jointCoach(data);
 el('advisorHeading').textContent=joint?'日本杯联合模型':timeCoach()?'日本杯教练':data.six_card_advisor?'六卡行动建议':'行动建议';
 el('advisorGoalLabel').hidden=auto;
 el('advisorGoalNone').hidden=data.six_card_advisor;
 el('advisorGoalPractice').hidden=!data.six_card_advisor;
 el('advisorGoal').value=advisorGoal;
 el('advisorGoal').disabled=auto||blocked||data.state_revision<advisorSeenRevision;
 el('advisorGoalNote').textContent=advisorGoal==='none'?'可选择日本杯用时策略查看本局建议。':timeCoach()?'目标：缩短固定日本杯 36 场个人原始过线时间。'+
  (advisorLoaded&&coachProfile?(coachProfile.residual_strength===0?'冻结配置采用基线排序。':'回合与事件使用基线偏好和用时训练得到的修正。')+
   (coachProfile.midshop_mode==='early_candidate'?'中期窗口可提前买一项。':'中期窗口保留技能点。'):''):
  '原回合、事件、实验建设模型及技能点方案以已知育成评价为目标。';
 el('advisorLoad').textContent=joint?'核对本局联合权重':timeCoach()?'加载日本杯用时策略':'加载模型';
 el('advisorLoad').hidden=el('advisorRank').hidden=advisorGoal==='none';
 el('jcWeightInfo').hidden=joint||!timeCoach()||!advisorLoaded;
 el('jcWeightIds').textContent=!joint&&timeCoach()&&advisorLoaded?'教练 SHA-256 '+coachDigests[0]+' · 购物 SHA-256 '+coachDigests[1]:'';
 const key=data.game_id+'/'+data.state_revision+'/'+advisorGoal+'/'+(data.jc_policy||'')+'/'+(data.jc_model_sha256||''), stage=advisorStage(data.game);
 if(key!==advisorKey){
  if(advisorKey&&advisorKey.split('/').slice(3).join('/')!==key.split('/').slice(3).join('/')){
   advisorLoaded=eventModelLoaded=facilityModelLoaded=modelStatusRead=false;planningReads.clear();budgetView=null;autoRankKey='';
  }
  if(advisorKey.split('/')[0]!==data.game_id){advisorLoaded=eventModelLoaded=facilityModelLoaded=modelStatusRead=false;eventLoadNote=facilityLoadNote=''}
  advisorKey=key;advisorRequest=eventAdvice=null;
  el('advisorList').replaceChildren();
  el('advisorStatus').textContent=stage||(advisorLoaded?'模型已加载，可以查看本回合建议。':'加载本地模型可查看当前回合的行动排序。');
 }
 const stale=data.state_revision<advisorSeenRevision;
 advisorBlocked=blocked||stale||!!ppoLoadPending||ppoNeedsRefresh;
 if(advisorGoal==='none'){el('advisorStatus').textContent='';return}
 if(!advisorBlocked&&!modelStatusRead&&!advisorRequest){
  const tag={};
  advisorRequest=tag;
  const identity={game_id:data.game_id,state_revision:data.state_revision};
  if(auto)el('advisorStatus').textContent=joint?'正在核对本局联合权重…':'正在核对本局日本杯教练及购物权重…';
  (timeCoach()?jcRead('status',identity):request('/api/advisor-status',identity)).then(result=>{
   if(advisorKey!==key||advisorRequest!==tag)return;
   if(auto&&!result.loaded)return jcRead('load',identity);
   return result;
  }).then(result=>{
   if(!result||advisorKey!==key||advisorRequest!==tag)return;
   if(result.game_id!==data.game_id||result.state_revision!==data.state_revision)return;
   if(auto&&result.loaded!==true)throw Error('日本杯用时策略未加载，请重试。');
   applyModelStatus(result);
   if(advisorLoaded)el('advisorStatus').textContent=eventLoadNote||advisorStage(data.game)||'模型已加载，可以查看本回合建议。';
  }).catch(e=>{
   if(auto&&advisorRequest===tag){
    eventLoadNote=facilityLoadNote=e.message;
    el('advisorStatus').textContent=(joint?'日本杯联合模型暂不可用。':'日本杯教练暂不可用。')+e.message;
   }
  }).finally(()=>{
   if(advisorRequest===tag){modelStatusRead=true;advisorRequest=null;lock()}
  });
 }
 el('advisorLoad').disabled=advisorBlocked||!!advisorRequest;
 el('advisorRank').disabled=advisorBlocked||!!advisorRequest||!advisorLoaded||!!stage;
 if(auto&&!el('advisorRank').disabled&&autoRankKey!==key){
  autoRankKey=key;
  askAdvisor(false);
 }
}

function applyModelStatus(result){
 if(timeCoach()){
  if(result.goal!=='japan-cup-time')throw Error('日本杯用时策略回执目标不符。');
  const joint=result.mode==='joint';
  if(!joint&&result.loaded===true&&![result.coach_sha256,result.shop_sha256].every(s=>typeof s==='string'&&/^[0-9a-f]{64}$/.test(s)))
   throw Error('日本杯配套权重身份不完整。');
  advisorLoaded=result.loaded===true;
  coachDigests=advisorLoaded&&!joint?[result.coach_sha256,result.shop_sha256]:[];
  coachProfile=result.profile||null;
  eventModelLoaded=facilityModelLoaded=advisorLoaded;
  eventLoadNote=facilityLoadNote='';
  return;
 }
 advisorLoaded=result.loaded===true;
 eventModelLoaded=result.event_loaded===true;
 eventLoadNote=result.event_note||'';
 facilityModelLoaded=result.facility_loaded===true;
 facilityLoadNote=result.facility_note||'';
}

function renderEventAdvisor(data){
 const panel=el('eventAdvisor');
 if(!panel)return;
 const event=data.game.event;
 const active=!!event&&advisorScope(data);
 panel.classList.toggle('hidden',!active);
 if(!active){eventAdvice=null;return}
 const status=el('eventAdvisorStatus'),loadButton=el('eventAdvisorLoad');
 loadButton.textContent=timeCoach()?'加载日本杯用时策略并查看事件建议':'加载模型并查看事件建议';
 loadButton.hidden=true;
 if(data.state_revision<advisorSeenRevision){status.textContent='其他页面已更新练习局，请刷新后查看当前事件。';return}
 const choices=event.choices, room=roomPolicy(data);
 if(event.automatic||!Array.isArray(choices)||choices.length===0){
  status.textContent=event.automatic?'自动结算事件，由你点击「继续」。':'当前事件没有可排序的玩家选项。';return;
 }
 if(choices.length===1&&!room){status.textContent='当前事件只有一个选项，由你手动确认。';return}
 if(!data.advisor_event_key){status.textContent='事件身份待核对，请刷新后查看。';return}
 if(!eventModelLoaded){
  status.textContent=eventLoadNote||(timeCoach()?'当前选用日本杯用时策略，请先加载配套权重。':'可在此加载六卡模型，查看当前事件的选项建议。');
  loadButton.hidden=false;loadButton.disabled=advisorBlocked||!!advisorRequest;return;
 }
 const key=advisorKey+'/'+data.advisor_event_key;
 if(eventAdvice?.key!==key){
  if(advisorBlocked){status.textContent='当前操作完成后显示事件建议。';return}
  const record={key};
  eventAdvice=record;
  const body={game_id:data.game_id,state_revision:data.state_revision,event_key:data.advisor_event_key};
  (timeCoach()?jcRead('event',body):request('/api/advisor-event',body)).then(result=>{
   if(eventAdvice!==record)return;
   if(result.event_key!==body.event_key||result.game_id!==body.game_id||
      result.state_revision!==body.state_revision||!Array.isArray(result.ranking))throw Error('选项身份已变化，请刷新后查看。');
   if(room){
    if(choices.length===1&&!result.ranking.length){
     const option=result.options?.length===1?result.options[0]:null;
     if(option?.id!==0||option.label!==choices[0].label||typeof option.selectable!=='boolean'||
        !operationGameEqual(result.required_action,option.selectable?{route:'/api/event',choice:0}:undefined))
      throw Error('事件确认入口与当前选项不符。');
     record.singleSelectable=option.selectable;record.result=result;return;
    }
    const ordered=roomRankedChoices(result);
    const indices=ordered.map(row=>row.choice?.room_action==='event_choice'?row.choice.index:row.choice);
    if(new Set(indices).size!==indices.length||indices.some(index=>!Number.isSafeInteger(index)||!choices[index]))
     throw Error('事件候选与当前可选项不符。');
    const next={route:'/api/event',body:{choice:indices[0],expected_game_id:body.game_id,
     expected_state_revision:body.state_revision}};
    if(!operationGameEqual(result.room_choice.next_action,next))throw Error('事件确认入口与当前选项不符。');
    record.roomIndices=indices;record.result=result;return;
   }
   if(!Array.isArray(result.options)||result.options.length!==choices.length||
      result.options.some((r,i)=>r.id!==i||r.label!==choices[i]?.label))throw Error('选项身份已变化，请刷新后查看。');
   record.result=result;
  }).catch(e=>{if(eventAdvice===record)record.error=e.message}).finally(()=>{
   if(eventAdvice===record&&state?.advisor_event_key===body.event_key)renderEventPanel(state);
  });
 }
 if(eventAdvice.error){
  status.textContent=eventAdvice.error;loadButton.hidden=false;loadButton.disabled=advisorBlocked;return;
 }
 const result=eventAdvice.result;
 if(!result){status.textContent='正在比较当前事件选项…';return}
 if(eventAdvice.singleSelectable!==undefined){
  status.textContent=eventAdvice.singleSelectable?'当前事件只有一个选项，由你手动确认。':'当前选项无法由练习引擎结算。';
  return;
 }
 const buttons=el('eventChoices').querySelectorAll('button');
 if(buttons.length!==choices.length){status.textContent='当前显示选项待核对。';return}
 if(room){
  const [selected,...alternatives]=eventAdvice.roomIndices;
  status.textContent='PPO 采样选中第 '+(selected+1)+' 项，请手动选择。';
  for(const index of [selected,...alternatives]){
   const badge=document.createElement('strong');badge.className='event-advisor-rank';
   badge.style.display='block';badge.textContent=index===selected?'采样选中':'备选';
   buttons[index].dataset.ppoSelected=String(index===selected);buttons[index].append(badge);
  }
  return;
 }
 const ppo=data.jc_policy==='ppo256';
 const first=ppo?result.ranking.find(row=>row.id===result.selected):result.ranking[0];
 const legal=result.options.filter(r=>r.selectable);
 if(first){
  const ties=result.ranking.filter(r=>r.score===first.score).length;
  status.textContent=ppo?'PPO 采样选中第 '+(first.id+1)+' 项，请手动选择。':
   (jointCoach(data)?'日本杯联合模型推荐第 ':timeCoach()?'日本杯用时策略推荐第 ':'事件模型推荐第 ')+(first.id+1)+' 项。'+(ties>1?'最高偏好并列，按原选项顺序列出首项。':'')+'请手动选择。';
 }else status.textContent=legal.length===1?'当前只有第 '+(legal[0].id+1)+' 项可由练习引擎结算，请手动确认。':'当前选项含练习引擎未支持的效果，无法排序。';
 for(const row of result.options){
  const badge=document.createElement('strong'),detail=document.createElement('span');
  badge.className='event-advisor-rank';badge.style.display='block';
  const rank=result.ranking.find(r=>r.id===row.id);
  const label=!row.selectable?'引擎无法结算':!first?'唯一可结算选项':row.id===first.id?(ppo?'采样选中':'推荐'):!ppo&&rank?.score===first.score?'并列':'备选';
  badge.textContent=label+' · 选项 '+(row.id+1)+' · '+row.label;
  detail.className='sub';detail.style.cssText='display:block;white-space:pre-line';
  const effect=(row.reference_only?'来源候选（仅供参考） ':row.alternatives?'可能结果（互斥） ':'')+row.summary;
  detail.textContent=[row.selectable&&!row.complete?'可手选，估值不全':'',...row.context,
   row.common_summary?'共同结算 '+row.common_summary:'',effect,...row.risks].filter(Boolean).join(' · ');
  if(ppo)buttons[row.id].dataset.ppoSelected=String(row.selectable&&row.id===result.selected);
  buttons[row.id].append(badge,detail);
 }
}

function roomAdviceBlocked(data){
 return pageClosed||reconnectActive||planningBlocked(data);
}

function roomPostChoice(label,route,body={}){
 return {label,next:{route,body},apply:()=>post(route,body)};
}

function roomAdviceAction(data,kind,choice,originalDraft){
 const g=data.game, tag=choice?.room_action;
 const expected={expected_game_id:data.game_id,expected_state_revision:data.state_revision};
 if(Number.isSafeInteger(choice)&&kind==='turn'){
  if(g.done||g.event||g.planning||g.final_shop||g.turn_in_progress||!Array.isArray(g.legal))return null;
  if(choice===9){
   return g.friend_unlocked===true&&Number.isInteger(g.outing_stage)&&g.outing_stage>=0&&
    g.outing_stage<5&&g.legal.includes(6)&&g.camp_training===false?
    roomPostChoice('塔可外出第 '+(g.outing_stage+1)+' 次','/api/friend-outing',expected):null;
  }
  if(choice<0||choice>8||!g.legal.includes(choice)||choice<5&&g.positions_available===false)return null;
  if(choice===7){
   if(!g.goal&&!g.ura_stage)return null;
   const name=g.goal?.[1]||(Object.hasOwn(uraLabels,g.ura_stage)?uraLabels[g.ura_stage]:'目标赛事');
   return roomPostChoice('参加 '+name,'/api/action',{action:7,...expected});
  }
  return roomPostChoice(actions[choice],'/api/action',{action:choice,...expected});
 }
 if((['turn','facility','skills'].includes(kind)&&tag==='buy_skill')||
    (kind==='skills'&&choice?.action==='buy')){
  if(!Number.isSafeInteger(choice.cost)||choice.points_before!==undefined&&choice.points_before!==g.skill_pt)return null;
  const quote=roomPurchaseQuote(data,choice.name,choice.cost);
  if(!quote)return null;
  const name=shopSkillName(quote.name);
  return roomPostChoice('购买 '+(name==='名称未收录'?quote.name:name)+' · '+quote.cost+' 点',
   '/api/buy-skill',{name:quote.name});
 }
 if(kind==='skills'&&tag==='evolve_skill'){
  const index=roomEvolutionIndex(data,choice.target_id);
  if(index<0||choice.revision!==g.evolution.revision)return null;
  const name=projectNumericSkillName(choice.target_id,g.evolution.candidates[index].target_name);
  return {label:'进化 '+name.display,next:{route:'/api/evolve',
   body:{target_id:choice.target_id,evolution_revision:choice.revision}},apply:()=>chooseEvolution(index)};
 }
 if(kind==='skills'&&choice?.action==='finish'&&g.final_shop){
  return roomPostChoice('结束终局商店','/api/finish-episode');
 }
 if(kind==='skills'&&choice?.action==='wait')return {label:'保留技能点'};
 if(kind==='turn'&&tag==='race'){
  const race=roomOptionalRace(data,choice.race_id);
  return race?roomPostChoice('参加 '+race.name,'/api/action',{action:7,race_id:race.race_id,...expected}):null;
 }
 if(kind==='turn'&&tag==='clinic'&&clinicTarget(data)===choice.target){
  const snapshot=clinicSnapshot(data);
  return {label:'保健室 · 治疗懒散',next:{route:'/api/clinic',body:clinicRequestBody(data,choice.target)},
   apply:snapshot?()=>visitClinic(choice.target,snapshot):null};
 }
 if(kind==='turn'&&tag==='race_reward_source')return {label:'赛后奖励来源 '+choice.source+'，请在赛事区手动核对'};
 if(kind==='facility')return roomFacilityAction(data,choice,originalDraft);
 return null;
}

function roomRankedChoices(payload){
 const {ranking,selected}=payload;
 const id=value=>Number.isSafeInteger(value)||typeof value==='string'&&value.length>0;
 if(!Array.isArray(ranking)||!id(selected)||
    ranking.some(row=>!row||!id(row.id)||!Number.isFinite(row.score)||!Object.hasOwn(row,'choice'))||
    new Set(ranking.map(row=>String(row.id))).size!==ranking.length)throw Error('练习房候选回执无法核对。');
 const picked=ranking.find(row=>row.id===selected);
 if(!picked||payload.room_choice?.id!==selected||!operationGameEqual(payload.room_choice.choice,picked.choice)||
    !payload.room_choice.next_action)throw Error('采样动作不在当前候选中。');
 return [picked,...ranking.filter(row=>row!==picked)];
}

function renderRoomChoices(parent,data,kind,payload,isCurrent,originalDraft){
 const rows=roomRankedChoices(payload);
 const list=parent.tagName==='OL'||parent.tagName==='UL';
 const rest=document.createElement(list?'ol':'div');
 for(const [index,row] of rows.entries()){
  const action=roomAdviceAction(data,kind,row.choice,originalDraft);
  const item=document.createElement(list?'li':'div');
  const title=document.createElement('strong');
  title.textContent=(index===0?'采样选中':'备选')+' · '+(action?.label||'动作待核对');
  item.append(title);
  const detail=document.createElement('div');detail.className='sub';
  detail.textContent='相对推荐值 '+row.score.toFixed(2);item.append(detail);
  if(index===0&&action?.apply&&!operationGameEqual(payload.room_choice.next_action,action.next)){
   detail.textContent+=' · 确认入口与当前候选不符';
  }else if(index===0&&action?.apply){
   const button=document.createElement('button');button.type='button';
   button.textContent=action.confirm||'确认'+action.label.split(' · ')[0];
   button.onclick=()=>{
    if(button.disabled||state!==data||!isCurrent()||roomAdviceBlocked(data))return;
    button.disabled=true;
    return action.apply();
   };
   item.append(button);
  }
  (index<3?parent:rest).append(item);
 }
 if(rows.length>3){
  const details=document.createElement('details'),summary=document.createElement('summary');
  summary.textContent='查看其余 '+(rows.length-3)+' 个候选';
  details.append(summary,rest);
  if(list){
   const item=document.createElement('li');item.append(details);parent.append(item);
  }else parent.append(details);
 }
}

function advisorEvidence(row,g){
 const {id,members}=row, p=id<5?g.previews.find(p=>p.action===id):null;
 const cards=members.map(i=>currentSupportCard(g,g.cards[i]).name).join('、');
 if(p){
  const details=[gainText(p.gains),'技能点 +'+p.skill];
  details.push('体力变化 '+p.hp,trainingFailureText(p));
  if(cards)details.push('在场支援卡 '+cards);
  return details.join(' · ');
 }
 if(id===9)return '塔可外出已解锁，下一次为第 '+(g.outing_stage+1)+' 次。';
 if(id===10)return '当前可治疗懒散。';
 if(id===8)return '持券 '+g.ticket+' 张'+(cards?' · 开放设施的支援卡 '+cards:'');
 if(id===7)return g.goal?'本回合有育成目标赛事。':g.ura_stage?uraLabels[g.ura_stage]:
  '目标外赛事 · '+(g.optional_races.find(r=>r.race_id===row.race_id)?.name||row.race_id);
 return '当前体力 '+g.hp+' / '+g.max_hp+' · 心情 '+['','很差','较差','普通','不错','很好'][g.mood];
}

async function askAdvisor(load){
 const button=el(load?'advisorLoad':'advisorRank');
 if(button.disabled||!advisorScope(state))return;
 const snapshot=state, key=advisorKey, requestTag={loading:load};
 advisorRequest=requestTag;
 if(load){advisorLoaded=eventModelLoaded=facilityModelLoaded=false;modelStatusRead=true;eventLoadNote=facilityLoadNote='正在校验本地模型…';eventAdvice=null;
  if(timeCoach()){planningReads.clear();renderSkillBudget(snapshot)}
  if(typeof renderFacilityAdvisor==='function')renderFacilityAdvisor(snapshot);
  if(snapshot.game.event)renderEventPanel(snapshot)}
 el('advisorList').replaceChildren();
 el('advisorStatus').textContent=load?'正在校验本地模型…':'正在计算本回合排序…';
 el('advisorLoad').disabled=el('advisorRank').disabled=true;
 try{
  const body={game_id:snapshot.game_id,state_revision:snapshot.state_revision};
  const result=timeCoach()?await jcRead(load?'load':'turn',body):
   await request(load?'/api/advisor-load':'/api/advisor-rank',body);
  if(advisorKey!==key||advisorRequest!==requestTag)return;
  if(result.game_id!==body.game_id||result.state_revision!==body.state_revision)throw Error('当前局或回合已变化，请刷新后重新查看。');
  if(load){
   if(result.loaded!==true)throw Error('模型加载结果未知。');
   applyModelStatus(result);
   el('advisorStatus').textContent=timeCoach()?(jointCoach(snapshot)?'已核对本局联合权重。':'已加载日本杯教练及购物权重。')+(advisorStage(snapshot.game)||'可以查看本回合建议。'):
    [eventLoadNote||advisorStage(snapshot.game)||'回合及事件模型已加载，可以查看本回合建议。',facilityLoadNote].filter(Boolean).join(' ');
  }else{
   const rows=result.ranking, g=snapshot.game;
   if(roomPolicy(snapshot)){
    if(result.required_action)throw Error('当前动作需在原面板手动核对。');
    el('advisorStatus').textContent='第 '+g.turn+' 回合 · PPO 采样动作及其他候选。';
    renderRoomChoices(el('advisorList'),snapshot,'turn',result,()=>advisorKey===key);
    return;
   }
   el('advisorStatus').textContent=rows.length?'第 '+g.turn+' 回合 · '+(timeCoach()?'日本杯行动相对偏好，仅用于本回合排序。':'按相对推荐值排序，仅比较本回合行动。终局练习分范围取模型预测的第 10 至 90 百分位，取整到百位。'):'当前阶段没有可供模型排序的回合行动。';
   const ppo=snapshot.jc_policy==='ppo256';
   let shown=rows.slice(0,3);
   if(ppo&&rows.length){
    const selected=rows.find(row=>row.id===result.selected);
    if(!selected)throw Error('PPO 采样动作无法核对。');
    shown=[selected,...rows.filter(row=>row.id!==result.selected).slice(0,2)];
    el('advisorStatus').textContent='第 '+g.turn+' 回合 · PPO 采样动作及其他高分候选。';
   }
   for(const [index,row] of shown.entries()){
    const item=document.createElement('li'), title=document.createElement('strong'), detail=document.createElement('div');
    const name=[...actions,'塔可外出','保健室'][row.id];
    title.textContent=(index===0?(ppo?'采样选中':'推荐'):'备选')+' · '+name;
    const range=timeCoach()?'':' · 终局练习分参考范围约 '+row.terminal_range.map(n=>Math.round(n/100)*100).join('–');
    detail.className='sub';detail.textContent='相对推荐值 '+row.score.toFixed(2)+range+' · '+advisorEvidence(row,g);
    item.append(title,detail);
    if(ppo&&row.id===result.selected){
     const apply=document.createElement('button');
     apply.type='button';apply.textContent='执行采样动作';
     apply.onclick=()=>{
      if(apply.disabled||state!==snapshot||advisorKey!==key||advisorBlocked||busy||watching)return;
      apply.disabled=true;
      const version={expected_game_id:result.game_id,expected_state_revision:result.state_revision};
      if(row.id===10)return visitClinic(clinicTarget(snapshot),clinicSnapshot(snapshot));
      if(row.id===9)return post('/api/friend-outing',version);
      return post('/api/action',{action:row.id,...version,...(row.race_id?{race_id:row.race_id}:{})});
     };
     item.append(apply);
    }
    el('advisorList').append(item);
   }
  }
 }catch(e){
  if(advisorRequest===requestTag){if(load)eventLoadNote=facilityLoadNote=e.message;el('advisorList').replaceChildren();el('advisorStatus').textContent=e.message}
 }finally{
  if(advisorRequest===requestTag){
   advisorRequest=null;
   if(load)advisorChannel?.postMessage({type:'models',game:snapshot.game_id,goal:advisorGoal});
   lock();
  }
 }
}
