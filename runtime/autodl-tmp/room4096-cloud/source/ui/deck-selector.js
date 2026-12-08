// Setup reads and previews a local model. Only deckStart calls the existing room opener.
const selectorTucker={card_id:'tucker-bryne-instinct',level:50};
const profileKey=(cardId,level)=>cardId+'@'+level;
const validPpoSha=h=>typeof h==='string'&&/^[a-f0-9]{64}$/.test(h);
const ppoArchitectureLabels=new Map([
 ['deep1536','PPO 深网 · 主干 4×1536 · 卡片 2×128'],
 ['deep4096','PPO 深网 · 主干 5×4096 · 卡片 2×512'],
 ['deep4096_context','PPO 深网 deep4096_context · 主干 5×4096 · 卡片 2×512 · 事件与购物上下文 32 维'],
 ['deep4096_context256','PPO 深网 deep4096_context256 · 主干 5×4096 · 卡片 2×512 · 上下文输入 32 维 · 事件与购物各 2×256'],
 ['deep4096_visible256','PPO 深网 deep4096_visible256 · 主干 5×4096 · 卡片 2×512 · 局内可见状态 v1 · 事件与购物各 2×256'],
 ['deep4096_room256','PPO 深网 deep4096_room256 · 主干 5×4096 · 卡片 2×512 · 练习房动作 v1 · 事件与购物各 2×256'],
]);
const validPpoArchitecture=a=>a===undefined||a===null||ppoArchitectureLabels.has(a);
const ppoArchitecture=a=>ppoArchitectureLabels.has(a)?a:null;
const ppoLabel=a=>ppoArchitectureLabels.get(a)||'PPO256';
function validPpoModelMetadata(architecture,schema){
 return validPpoArchitecture(architecture)&&(architecture==='deep4096_room256'?
  schema==='jc-room-action/v1':schema===undefined||schema===null);
}
let ppoLoadedSha=null, ppoLoadedArchitecture=null, ppoLoadPending=null, ppoNeedsRefresh=false;
async function loadPpo256(custom=false){
 if(ppoLoadPending||busy||watching)return;
 const file=custom?el('ppoFile').files?.[0]:null;
 if(custom&&!file){el('ppoStatus').textContent='请先选择 JSON 或 NPZ 文件。';return}
 const npz=!!file&&/\.npz$/i.test(file.name);
 if(file&&(!file.size||file.size>(npz?640:8)*1024*1024)){el('ppoStatus').textContent='文件为空或超过大小限制。';return}
 const tag={},previousSha=ppoLoadedSha,previousArchitecture=ppoLoadedArchitecture,before=state&&{game_id:state.game_id,state_revision:state.state_revision};
 ppoLoadPending=tag;ppoLoadedSha=null;ppoLoadedArchitecture=null;ppoNeedsRefresh=true;
 advisorKey='';advisorRequest=eventAdvice=null;advisorLoaded=eventModelLoaded=facilityModelLoaded=modelStatusRead=false;
 planningReads.clear();budgetView=null;autoRankKey='';
 if(deckDraft?.selector){deckDraft.result=null;deckDraft.pending=null;deckDraft.slots=[];el('deckStart').hidden=true;el('deckStart').disabled=true;el('selectorResult').replaceChildren()}
 el('ppoBuiltin').disabled=el('ppoCustom').disabled=true;
 el('ppoStatus').textContent='正在加载并核对权重…';
 try{
  let r;
  if(npz){
   const response=await fetch('/api/jc-ppo256-load',{method:'POST',cache:'no-store',signal:AbortSignal.timeout(600000),
    headers:{'Content-Type':'application/x-npz','X-Room-Token':token},body:file});
   r=await timedJson(response);
   if(!response.ok)throw Error(r.error||'请求失败');
  }else r=await rawRequest('/api/jc-ppo256-load',custom?{model_text:await file.text()}:{});
  if(r.status!=='ready'||!validPpoSha(r.model_sha256)||!validPpoModelMetadata(r.architecture,r.room_action_schema)||(npz&&!ppoArchitectureLabels.has(r.architecture))||!(r.active_game===null||
    (typeof r.active_game?.game_id==='string'&&Number.isSafeInteger(r.active_game.state_revision)&&r.active_game.state_revision>=0)))throw Error('模型加载回执无效。');
  if(before&&(!state||state.game_id!==before.game_id||state.state_revision!==before.state_revision))throw Error('加载期间局面已变化，请重新核对。');
  const currentRoom=state?.configuration?.schema==='practice-config.user-island.v1';
  if(currentRoom&&r.active_game&&before&&(r.active_game.game_id!==before.game_id||r.active_game.state_revision!==before.state_revision))throw Error('模型加载回执的当前局与页面不一致。');
  if(currentRoom){
   const fresh=await request('/api/state',{});
   if(!state||state.game_id!==before?.game_id||state.state_revision!==before?.state_revision||fresh.game_id!==before.game_id||fresh.state_revision!==before.state_revision)throw Error('当前局已变化，请刷新页面。');
   if(r.active_game&&(fresh.jc_coach_mode!=='joint'||fresh.jc_policy!=='ppo256'||fresh.jc_model_sha256!==r.model_sha256||
      !validPpoModelMetadata(fresh.jc_architecture,fresh.jc_room_action_schema)||ppoArchitecture(fresh.jc_architecture)!==ppoArchitecture(r.architecture)))
    throw Error('当前局的模型身份未能核对，请刷新页面。');
   advisorKey='';advisorRequest=eventAdvice=null;advisorLoaded=eventModelLoaded=facilityModelLoaded=modelStatusRead=false;
   planningReads.clear();budgetView=null;autoRankKey='';state=fresh;render(state);
   advisorChannel?.postMessage({type:'models',game:fresh.game_id,goal:'japan-cup-time'});
  }
  ppoNeedsRefresh=false;ppoLoadedSha=r.model_sha256;ppoLoadedArchitecture=ppoArchitecture(r.architecture);el('selectorPolicy').options[1].textContent='已加载 '+ppoLabel(ppoLoadedArchitecture);el('ppoStatus').textContent='已加载 '+ppoLabel(ppoLoadedArchitecture)+' · SHA-256 '+r.model_sha256+(currentRoom&&r.active_game?' · 已核对当前局':' · 可用于后续配卡，当前局策略不因此切换');
 }catch(e){
  let recovered=false;
  try{
   const fresh=await request('/api/state',{});
   if(before&&state?.game_id===before.game_id&&state.state_revision===before.state_revision&&fresh.game_id===before.game_id&&fresh.state_revision===before.state_revision){
    state=fresh;ppoNeedsRefresh=false;ppoLoadedSha=previousSha;ppoLoadedArchitecture=previousArchitecture;recovered=true;render(state);
    advisorChannel?.postMessage({type:'models',game:fresh.game_id,goal:'japan-cup-time'});
   }
  }catch(_){}
  el('ppoStatus').textContent='加载或核对失败：'+e.message+(recovered?' · 已重新核对当前局，可继续使用其原策略。':' · 当前局状态待核对，请重新加载或刷新页面。');
 }
 finally{if(ppoLoadPending===tag){ppoLoadPending=null;el('ppoBuiltin').disabled=el('ppoCustom').disabled=false;if(state)lock()}}
}

function prepareSelectorDialog(d){
 const active=d.selector;
 el('selectorSetup').hidden=!active;el('freeDeckFields').hidden=active;
 el('deckPreset').hidden=active;el('deckStart').hidden=active;
 el('deckPickerTitle').textContent=active?'第一步 · 选择育成角色':'选择本局六张支援卡';
 el('deckStart').textContent=active?'确认这六张并开局':'使用所选六卡开局';
 if(!active)return;
 d.kept=[];d.result=null;d.pending=null;d.character=null;
 el('selectorPolicy').value='joint';el('selectorPolicy').onchange=()=>{if(deckDraft===d&&d.pool&&d.character&&!d.sending)renderKeptCards(d)};
 el('selectorCharacter').hidden=false;el('chooseChrono').disabled=true;el('selectorCharacterSettings').hidden=true;el('selectorCharacterSettings').disabled=false;el('selectorCards').hidden=true;
 el('selectorKept').replaceChildren();el('selectorResult').replaceChildren();
}
function chooseSelectorCharacter(){
 const d=deckDraft;
 if(!d?.selector||!d.pool||!d.characterEnabled||!el('deckPicker').open)return;
 d.character='chrono-genesis';el('deckPickerTitle').textContent='第二步 · 配齐六张支援卡';
 el('selectorCharacter').hidden=true;el('selectorCards').hidden=false;
 renderKeptCards(d);
}
function renderKeptCards(d){
 // A change to the partial lineup invalidates every previous proposal.
 d.result=null;d.pending=null;d.slots=[];el('deckStart').disabled=true;el('deckStart').hidden=true;
 el('selectorResult').replaceChildren();el('deckMessage').textContent='';
 const chosen=[selectorTucker,...d.kept],kept=el('selectorKept'),select=el('selectorKeep');
 const occupied=new Set(chosen.map(s=>d.pool.get(s.card_id)?.character_id));
 kept.replaceChildren();select.replaceChildren();
 const options=[];
 for(const c of d.pool.values())if(c.character_id!==d.character&&!occupied.has(c.character_id)){
  for(const level of c.levels){
   if(d.available&&!d.available.has(profileKey(c.card_id,level)))continue;
   options.push({card_id:c.card_id,level});
   select.add(new Option(slotChoice(c)+' Lv'+level,String(options.length-1)));
  }
 }
 d.keepOptions=options;
 select.disabled=el('selectorAdd').disabled=d.kept.length>=5||!options.length;
 el('selectorGenerate').disabled=false;
 for(const [i,s] of chosen.entries()){
  const row=adviceLine(kept,slotChoice(d.pool.get(s.card_id))+' Lv'+s.level+(i===0?' · 锁定':' · 保留'));
  if(i>0){
   const remove=adviceLine(row,'移除保留','button');remove.type='button';
   remove.onclick=()=>{if(deckDraft===d&&!d.sending){d.kept.splice(i-1,1);renderKeptCards(d)}};
  }
 }
}
function keepSelectorCard(){
 const d=deckDraft;
 if(!d?.selector||d.sending||el('selectorAdd').disabled)return;
 const s=d.keepOptions[Number(el('selectorKeep').value)];
 if(!s||d.kept.length>=5)return;
 d.kept.push({...s});renderKeptCards(d);
}
async function generateSelectorDeck(){
 const d=deckDraft;
 if(!d?.selector||d.character!=='chrono-genesis'||!d.pool||d.sending||d.pending)return;
 const policy=d.legacy?'joint':el('selectorPolicy').value,sha=ppoLoadedSha,architecture=ppoLoadedArchitecture;
 if(policy==='ppo256'&&(!validPpoSha(sha)||ppoLoadPending)){el('selectorResult').textContent='请先加载并核对 PPO 权重。';return}
 const requestTag={},box=el('selectorResult');
 d.pending=requestTag;d.result=null;d.slots=[];
 el('selectorGenerate').disabled=true;el('deckStart').hidden=true;el('deckStart').disabled=true;
 box.textContent='正在按当前已选卡逐槽比较候选…';
 const current=()=>deckDraft===d&&d.pending===requestTag&&el('deckPicker').open;
 try{
  const snapshot={character:d.character,selected:d.kept};
  if(policy==='ppo256')snapshot.model_sha256=sha;
  if(d.poolRevision!==undefined)snapshot.pool_revision=d.poolRevision;
  const response=await fetch(d.legacy?'/api/jc-deck-select':'/api/jc-joint-deck',{cache:'no-store',signal:AbortSignal.timeout(60000),
   headers:{'X-Room-Token':token,'X-Advisor-Snapshot':JSON.stringify(snapshot)}});
  const r=await response.json();if(!current())return;
  if(!response.ok)throw Error(r.error||'无法读取本地选卡模型。');
  const validSha=h=>typeof h==='string'&&/^[a-f0-9]{64}$/.test(h);
  const validMode=d.legacy?r.training_policy==='deployed_japan_cup_coach'&&[r.coach_sha256,r.shop_sha256].every(validSha):
   r.mode==='joint'&&(policy==='ppo256'?r.policy==='ppo256'&&r.model_sha256===sha&&ppoLoadedSha===sha&&
    validPpoModelMetadata(r.architecture,r.room_action_schema)&&ppoArchitecture(r.architecture)===architecture&&
    ppoLoadedArchitecture===architecture:r.policy!=='ppo256');
  if(r.status!=='ready'||r.character!==d.character||!lockedTrialSlots(r.deck,d.pool)||
     !Array.isArray(r.steps)||!validMode||![r.model_sha256,r.deck_identity_sha256].every(validSha)||
     (d.available&&(r.pool_revision!==d.poolRevision||r.deck.some(s=>!d.available.has(profileKey(s.card_id,s.level)))))||
     !d.kept.every(k=>r.deck.some(s=>s.card_id===k.card_id&&s.level===k.level)))throw Error('模型六槽回执与选择不符。');
  d.result=r;d.policy=policy;d.slots=r.deck.map(({card_id,level})=>({card_id,level}));
  box.replaceChildren();adviceLine(box,'本局将使用这六张卡','h3');
  const list=document.createElement('ol');list.id='selectorDeckList';
  for(const s of d.slots){
   const item=adviceLine(list,slotChoice(d.pool.get(s.card_id))+' Lv'+s.level+(s.card_id===selectorTucker.card_id?' · 锁定':''),'li');
   item.dataset.cardId=s.card_id;item.dataset.level=String(s.level);
  }
  box.append(list);
  const details=document.createElement('details');adviceLine(details,'查看逐槽模型选择与权重','summary');
  for(const [i,step] of r.steps.entries()){
   const s=step.selected;if(!d.pool.has(s?.card_id))continue;
   adviceLine(details,'补选第 '+(i+1)+' 张 · '+slotChoice(d.pool.get(s.card_id))+' Lv'+s.level);
   const rows=step.candidates||[];
   for(const c of rows.slice(0,3))if(d.pool.has(c.card_id)&&Number.isFinite(c.score))
    adviceLine(details,slotChoice(d.pool.get(c.card_id))+' · 模型补齐偏好 '+c.score.toFixed(3),'small');
  }
  adviceLine(details,(d.legacy?'选卡权重':'联合权重')+' SHA-256 '+r.model_sha256);box.append(details);
  adviceLine(box,d.legacy?'确认开局后会使用原六卡训练得到的教练权重。每项行动仍由你手动确认。':
  (policy==='ppo256'?ppoLabel(architecture):'模式 joint')+' · 本局将用同一份权重给出回合、事件、建设和购物建议。请在原控件确认每项行动。');
  el('deckStart').hidden=false;el('deckStart').disabled=false;
 }catch(e){if(current())box.textContent=e.message}
 finally{if(current()){d.pending=null;el('selectorGenerate').disabled=false}}
}

function expandedProfiles(data,pool){
 if(!Number.isSafeInteger(data.pool_revision)||data.pool_revision<0||!Array.isArray(data.profiles))throw Error('卡池版本或档案无效。');
 const seen=new Set();
 for(const p of data.profiles){
  const key=profileKey(p?.card_id,p?.level),card=pool.get(p?.card_id);
  if(!card?.levels.includes(p.level)||seen.has(key)||
     !['enabled','archived','locked','eligible'].every(f=>typeof p[f]==='boolean'))throw Error('卡档设置与目录不一致。');
  seen.add(key);
 }
 if(seen.size!==[...pool.values()].reduce((n,c)=>n+c.levels.length,0))throw Error('卡档设置不完整。');
 return data.profiles;
}

function validateCharacterPool(data){
 if(!Number.isSafeInteger(data?.character_revision)||data.character_revision<0||!Array.isArray(data.characters)||
    data.characters.length!==1||data.characters[0]?.character_id!=='chrono-genesis'||
    data.characters[0]?.name!=='时代创世'||typeof data.characters[0]?.enabled!=='boolean')throw Error('马娘设置回执无效');
 return data;
}
async function readCharacterPool(){
 const response=await timedFetch('/api/jc-character-pool',{cache:'no-store',headers:{'X-Room-Token':token}});
 const data=await timedJson(response);
 if(!response.ok)throw Error(data.error||'读取马娘设置失败');
 return validateCharacterPool(data);
}
function openCharacterSettingsFromSelector(){
 if(deckDraft?.sending)return;
 el('deckPicker').close();showExpandedPoolSettings();
}
let characterSettingsRequest=null;
async function loadCharacterPoolSettings(change=null){
 const dialog=el('expandedPoolSettings'),status=el('characterPoolStatus'),list=el('characterPoolList');
 if(!dialog.open||characterSettingsRequest)return;
 const tag={};characterSettingsRequest=tag;
 syncExpandedSettingsClose();
 list.replaceChildren();el('characterPoolReload').disabled=true;
 status.textContent=change?'正在保存马娘设置…':'正在读取马娘设置…';
 try{
  let data;
  if(change){
   const response=await timedFetch('/api/jc-character-pool',{cache:'no-store',method:'POST',body:JSON.stringify(change),
    headers:{'X-Room-Token':token,'Content-Type':'application/json'}});
   const result=await timedJson(response);
   if(!response.ok)throw Error(response.status===409?'马娘设置已变化，请刷新后重试':(result.error||'保存马娘设置失败'));
   data=validateCharacterPool(result);
   if(data.character_revision<=change.revision||data.characters[0].enabled!==change.enabled)throw Error('保存回执与请求不一致，请刷新核对');
  }else data=await readCharacterPool();
  if(!dialog.open||characterSettingsRequest!==tag)return;
  const character=data.characters[0],row=adviceLine(list,'','li'),label=adviceLine(row,'','label'),checkbox=document.createElement('input');
  checkbox.type='checkbox';checkbox.checked=character.enabled;
  checkbox.onchange=()=>loadCharacterPoolSettings({revision:data.character_revision,character_id:character.character_id,enabled:checkbox.checked});
  label.append(checkbox,character.name+' · 启用');
  status.textContent=change?'马娘设置已保存。':'马娘设置已读取。';
 }catch(e){
  if(dialog.open&&characterSettingsRequest===tag){list.replaceChildren();status.textContent='马娘设置加载或保存失败：'+e.message+'。请刷新核对。'}
 }finally{
  if(characterSettingsRequest===tag){characterSettingsRequest=null;el('characterPoolReload').disabled=false;syncExpandedSettingsClose()}
 }
}
let expandedSettingsRequest=null;
function syncExpandedSettingsClose(){
 if(!el('expandedPoolSettings').open)return;
 el('expandedPoolClose').disabled=!!(expandedSettingsRequest||characterSettingsRequest);
 el('expandedPoolReload').disabled=!!expandedSettingsRequest;
}
function showExpandedPoolSettings(){
 const dialog=el('expandedPoolSettings');
 if(dialog.open)return;
 dialog.oncancel=e=>{if(expandedSettingsRequest||characterSettingsRequest)e.preventDefault()};
 dialog.showModal();syncExpandedSettingsClose();loadExpandedPoolSettings();loadCharacterPoolSettings();
}
function renderExpandedPoolSettings(data){
 const pool=deckPool({...data,active_game:data.active_game??null});
 const profiles=expandedProfiles(data,pool);
 const active=el('expandedPoolActive'),archive=el('expandedPoolArchive');
 const count=profiles.filter(p=>p.archived).length;
 el('expandedPoolArchiveTitle').textContent='已归档（'+count+'）';
 active.replaceChildren();archive.replaceChildren();
 for(const p of profiles){
  const card=pool.get(p.card_id),list=p.archived?archive:active;
  const row=adviceLine(list,'','li');
  row.dataset.profile=profileKey(p.card_id,p.level);
  adviceLine(row,slotChoice(card)+' · '+card.title+' · Lv'+p.level,'span');
  const change=action=>loadExpandedPoolSettings({revision:data.pool_revision,card_id:p.card_id,level:p.level,action});
  if(!p.archived){
   const label=adviceLine(row,'','label'),checkbox=document.createElement('input');
   checkbox.type='checkbox';checkbox.checked=p.enabled;checkbox.disabled=p.locked;
   checkbox.onchange=()=>change(checkbox.checked?'enable':'disable');
   label.append(checkbox,p.locked?'锁定启用':'启用');
  }else adviceLine(row,p.enabled?'取回后启用':'取回后关闭','span');
  if(!p.locked){
   const action=adviceLine(row,p.archived?'取回':'归档','button');action.type='button';
   action.onclick=()=>change(p.archived?'restore':'archive');
  }
 }
}
async function loadExpandedPoolSettings(change=null){
 const dialog=el('expandedPoolSettings'),status=el('expandedPoolStatus');
 if(!dialog.open||expandedSettingsRequest)return;
 expandedSettingsRequest={};
 syncExpandedSettingsClose();
 const previouslyEnabled=[...dialog.querySelectorAll('button:enabled,input:enabled')].filter(control=>!control.closest('#characterPoolList')&&control.id!=='characterPoolReload'&&control.id!=='expandedPoolClose');
 previouslyEnabled.forEach(control=>control.disabled=true);
 status.textContent=change?'正在保存…':'正在读取卡档…';
 try{
  const response=await timedFetch('/api/jc-expanded-pool',{cache:'no-store',method:change?'POST':'GET',body:change?JSON.stringify(change):undefined,
   headers:{'X-Room-Token':token,...(change?{'Content-Type':'application/json'}:{})}});
  const data=await timedJson(response);
  if(!response.ok)throw Error(data.error||'卡池设置暂不可用。');
  renderExpandedPoolSettings(data);
  const ready=data.profiles.filter(p=>p.enabled&&!p.archived&&p.eligible).length;
  status.textContent=(change?'已保存。':'')+'当前有 '+ready+' 个卡档参与联合配卡。';
 }catch(e){
  status.textContent=e.message;
  el('expandedPoolActive').replaceChildren();el('expandedPoolArchive').replaceChildren();
  el('expandedPoolArchiveTitle').textContent='已归档';
 }finally{
  previouslyEnabled.forEach(control=>control.disabled=false);
  expandedSettingsRequest=null;
  syncExpandedSettingsClose();
 }
}
function renderSelectorGrowing(data,blocked){
 if(el('ppoBuiltin'))el('ppoBuiltin').disabled=el('ppoCustom').disabled=!!blocked||!!ppoLoadPending;
 const panel=el('selectorGrowing');if(!panel)return;
 const active=coachAutomatic(data);
 panel.classList.toggle('hidden',!active);
 if(active)el('selectorPolicyName').textContent=jointCoach(data)?
  (data.jc_policy==='ppo256'?ppoLabel(data.jc_architecture):'模式 joint · 联合权重')+' SHA-256 '+data.jc_model_sha256:
  '日本杯用时策略 · 原六卡训练权重迁移到当前牌池。回合、事件、建设与购买由你手动确认。';
}
