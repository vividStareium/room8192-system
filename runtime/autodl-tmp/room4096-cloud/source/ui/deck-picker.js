// The draft belongs to this dialog opening. Reading the pool never starts a game.
const deckTypes={speed:'速度',stamina:'耐力',power:'力量',guts:'根性',wisdom:'智力',friend:'友人'};
let deckDraft=null;

function validDeckSlots(slots,pool=null){
 if(!Array.isArray(slots)||slots.length!==6)return false;
 const owners=new Set();
 for(const slot of slots){
  if(!supportCardId(slot?.card_id)||!Number.isSafeInteger(slot.level)||slot.level<1)return false;
  const card=pool?.get(slot.card_id);
  if(pool&&!card?.levels.includes(slot.level))return false;
  owners.add(card?.character_id??slot.card_id);
 }
 return owners.size===6;
}
function validPickedReset(body,before){
 return body&&Object.keys(body).sort().join(',')==='deck,expected_game_id,expected_state_revision,preset_id'&&
  body.expected_game_id===before.game_id&&body.expected_state_revision===before.state_revision&&
  !!deckDraft?.pool&&validDeckSlots(body.deck,deckDraft.pool);
}
function deckPool(data){
 const cards=new Map();
 if(!Array.isArray(data?.cards))throw Error('卡池格式无效');
 for(const card of data.cards){
  if(!supportCardId(card?.card_id)||!supportCardId(card.character_id)||cards.has(card.card_id)||typeof card.name!=='string'||!card.name.trim()||
    !Object.hasOwn(deckTypes,card.type)||!Array.isArray(card.levels)||!card.levels.length||
    !card.levels.every(n=>Number.isSafeInteger(n)&&n>0))throw Error('卡片或支持等级无效');
  cards.set(card.card_id,card);
 }
 if(!validDeckSlots(data.default_deck,cards))throw Error('指定预设无效');
 const active=data.active_game;
 if(active!==null&&(!active||typeof active.game_id!=='string'||!active.game_id||
    !Number.isSafeInteger(active.state_revision)||active.state_revision<0))throw Error('用户房进度无法核对');
 return cards;
}
function slotChoice(card){
 const labels=projectSupportCard({card_id:card.card_id},{name:card.name,title:card.title});
 return (labels.status==='known'?labels.name:card.name)+' · '+deckTypes[card.type];
}
function renderDeckSlots(draft){
 const rows=el('deckSlots');
 rows.replaceChildren();
 draft.slots.forEach((slot,index)=>{
  const row=document.createElement('div'),label=document.createElement('label');
  row.className='deck-slot';
  const card=document.createElement('select'),level=document.createElement('select');
  label.textContent='槽位 '+(index+1);label.htmlFor=card.id='deckCard'+index;
  level.setAttribute('aria-label','槽位 '+(index+1)+' 等级');
  card.add(new Option('请选择支援卡',''));
  draft.pool.forEach(value=>card.add(new Option(slotChoice(value),value.card_id)));
  card.value=slot.card_id;
  function updateLevels(){
   level.replaceChildren();
   for(const n of draft.pool.get(slot.card_id)?.levels||[])level.add(new Option('Lv'+n,String(n)));
   level.value=String(slot.level);level.disabled=!slot.card_id;
  }
  card.onchange=()=>{
   slot.card_id=card.value;slot.level=draft.pool.get(card.value)?.levels[0]??null;
   updateLevels();refreshDeckDraft(draft);
  };
  level.onchange=()=>{slot.level=Number(level.value);refreshDeckDraft(draft)};
  updateLevels();row.append(label,card,level);rows.append(row);
 });
 refreshDeckDraft(draft);
}
function refreshDeckDraft(draft){
 draft.slots.forEach((slot,index)=>{
  for(const option of el('deckCard'+index).options){
   option.disabled=!!option.value&&draft.slots.some((other,j)=>j!==index&&
    draft.pool.get(other.card_id)?.character_id===draft.pool.get(option.value).character_id);
  }
 });
 const valid=validDeckSlots(draft.slots,draft.pool);
 el('deckStart').disabled=!valid;
 el('deckPreset').disabled=false;
 el('deckMessage').textContent=valid?'':'请选择六张不同的支援卡，并选择卡池支持的等级。';
}
async function showDeckPicker(selector=false){
 const dialog=el('deckPicker'),preset=resetPreset(state);
 if(!preset||busy||watching||dialog.open)return;
 const manual=preset===userIslandPreset;
 const draft={before:state,manual,pool:null,sending:false,selector:selector===true||selector==='legacy',legacy:selector==='legacy'};
 deckDraft=draft;
 if(typeof prepareSelectorDialog==='function')prepareSelectorDialog(draft);
 if(el('deckTrial'))el('deckTrial').open=false;
 el('deckSlots').replaceChildren();
 el('deckPresetSummary').textContent='';
 el('deckMessage').textContent='正在读取本房卡池…';
 el('deckDestination').textContent=manual?'当前用户房的进度只保存在内存中。确认开局将替换本局；取消可继续当前回合。':
  '所选六卡和指定预设用于独立用户房，进度只保存在本次服务的内存中。原房进度保留。选择「以默认牌组重开原房」会替换原房当前局，沿用原房的存储方式。';
 el('deckDefault').hidden=manual||draft.selector;el('deckDefault').disabled=false;
 el('deckResume').hidden=true;el('deckResume').disabled=false;
 el('deckStart').disabled=true;el('deckPreset').disabled=true;el('deckCancel').disabled=false;
 dialog.oncancel=e=>{if(draft.sending)e.preventDefault()};
 dialog.onclose=()=>{if(!dialog.open&&deckDraft===draft)deckDraft=null};
 dialog.showModal();
 try{
  const joint=draft.selector&&!draft.legacy;
  const response=await timedFetch(joint?'/api/jc-expanded-pool':'/api/user-deck-pool',{headers:{'X-Room-Token':token},cache:'no-store'});
  const data=await timedJson(response);
  if(!response.ok)throw Error(data.error||'读取卡池失败');
  if(!dialog.open||draft!==deckDraft)return;
  draft.pool=deckPool(data);draft.active=data.active_game;draft.preset=data.default_deck;
  if(joint&&data.pool_mode!=='classic'){
   const profiles=expandedProfiles(data,draft.pool);
   draft.poolRevision=data.pool_revision;
   draft.available=new Set(profiles.filter(p=>p.enabled&&!p.archived&&p.eligible).map(p=>profileKey(p.card_id,p.level)));
  }
  if(!draft.selector&&typeof initDeckTrial==='function')initDeckTrial(draft);
  if(manual&&(draft.active?.game_id!==draft.before.game_id||draft.active?.state_revision!==draft.before.state_revision)){
   draft.pool=null;el('deckMessage').textContent='用户房进度已变化，请刷新页面后重新选卡。';return;
  }
  // Pending events hide training positions and their cards, even with a complete deck.
  const slots=manual?(draft.before.configuration.selected.deck??draft.before.game.cards):data.default_deck;
  if(!validDeckSlots(slots,draft.pool))throw Error('本局六张卡与卡池不一致');
  draft.slots=slots.map(({card_id,level})=>({card_id,level}));
  el('deckPresetSummary').textContent='指定预设：'+draft.preset.map(slot=>
   slotChoice(draft.pool.get(slot.card_id))+' Lv'+slot.level).join(' / ');
  if(!manual&&draft.active&&!draft.selector){
   el('deckResume').hidden=false;
   el('deckDestination').textContent+=' 已有用户局，可直接继续，重新开局会替换该用户局。';
  }
  if(draft.selector){
   draft.slots=[];
   try{
    const characters=await readCharacterPool();
    if(!dialog.open||draft!==deckDraft)return;
    draft.characterEnabled=characters.characters[0].enabled;
    el('chooseChrono').disabled=!draft.characterEnabled;
    el('selectorCharacterSettings').hidden=draft.characterEnabled;
    el('deckMessage').textContent=draft.characterEnabled?'':'当前没有可用马娘，请前往卡池设置启用时代创世。';
   }catch(e){
    if(!dialog.open||draft!==deckDraft)return;
    draft.characterEnabled=false;el('chooseChrono').disabled=true;
    el('selectorCharacterSettings').hidden=false;
    el('deckMessage').textContent='读取马娘设置失败：'+e.message+'。请前往设置刷新，或取消后重试。';
   }
  }else renderDeckSlots(draft);
 }catch(e){
  if(dialog.open&&draft===deckDraft){
   draft.pool=null;
   el('deckMessage').textContent=e.message+'。请取消并重新打开选卡。';
  }
 }
}
async function submitDeckChoice(mode){
 const dialog=el('deckPicker'),draft=deckDraft;
 if(!dialog.open||!draft||draft.sending||busy||watching)return;
 if(!['default','selected','preset','resume'].includes(mode))return;
 if(draft.selector&&(mode!=='selected'||!draft.result||!lockedTrialSlots(draft.slots,draft.pool)||
    JSON.stringify(draft.result.deck)!==JSON.stringify(draft.slots)))return;
 if(draft.policy==='ppo256'&&(ppoLoadPending||draft.result.model_sha256!==ppoLoadedSha||!validPpoArchitecture(draft.result.architecture)||ppoArchitecture(draft.result.architecture)!==ppoLoadedArchitecture)){el('deckMessage').textContent='权重已变化，请重新生成牌组。';return}
 if(draft.manual&&(mode==='default'||mode==='resume'))return;
 const slots=mode==='preset'?draft.preset:draft.slots;
 if(mode!=='default'&&!draft.pool)return;
 if((mode==='selected'||mode==='preset')&&!validDeckSlots(slots,draft.pool))return;
 if(mode==='resume'&&!draft.active)return;
 if(!sameOperationSnapshot(draft.before,state)||resetPreset(draft.before)!==resetPreset(state)){
  el('deckMessage').textContent='本局已变化，请取消并重新打开选卡。';return;
 }
 if((mode==='default'||draft.manual||draft.active&&mode!=='resume')&&
    !window.confirm(mode==='default'?'替换原房当前局，并以默认牌组开始？':'替换已有用户局，并以这六张支援卡开始？'))return;
 draft.sending=true;
 dialog.querySelectorAll('button,select').forEach(control=>control.disabled=true);
 try{
  if(mode==='default'){dialog.close();await restart();return}
  const body={preset_id:userIslandPreset};
  if(mode!=='resume'){
   body.deck=slots.map(({card_id,level})=>({card_id,level}));
   if(draft.legacy)body.coach_setup=draft.kept;
   else if(draft.selector){
    body.joint_setup={selected:draft.kept,model_sha256:draft.result.model_sha256};
    if(draft.policy==='ppo256')body.joint_setup.policy='ppo256';
    if(draft.poolRevision!==undefined)body.joint_setup.pool_revision=draft.poolRevision;
   }
   const target=draft.manual?draft.before:draft.active;
   body.expected_game_id=target?.game_id??null;
   body.expected_state_revision=target?.state_revision??null;
  }
  if(draft.manual){
   await post('/api/reset',body);
   dialog.close();
   if(state.game_id!==draft.before.game_id)location.reload();
   return;
  }
  await roomLock(async()=>{
   assertActionClear();
   const fresh=await verifyPageState(draft.before);
   if(!unifiedConfiguration(fresh))throw Error('原房配置已变化');
   assertActionClear();
   const result=await rawRequest('/api/open-user-island',body);
   if(result.preset_id!==userIslandPreset||!Number.isInteger(result.port)||result.port<1||result.port>65535)throw Error('用户房间地址无效');
   dialog.close();
   location.assign('http://127.0.0.1:'+result.port+'/');
  });
 }catch(e){
  draft.pool=null;
  el('deckMessage').textContent=e.message+'。请取消并重新打开选卡，核对当前进度。';
  el('deckCancel').disabled=false;
 }finally{draft.sending=false}
}
