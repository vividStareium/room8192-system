// Detached display projection. This subset is supplied from the fixed lexicon.
// Retain the existing embedding slot; the page supplies story and skill rows.
const presentationLexicon = __STORY_LEXICON__;
const twSkillNames = Object.freeze(__TW_SKILL_NAMES__);
function twSkillDisplay(name,fallback){
 if(typeof name==='string'&&name.trim()){
  if(Object.hasOwn(twSkillNames,name))return twSkillNames[name];
  const norm=name.replace(/◯/g,'○').trim();
  if(Object.hasOwn(twSkillNames,norm))return twSkillNames[norm];
  if(name.includes('（')){
   const head=name.split('（',1)[0].trim();
   if(Object.hasOwn(twSkillNames,head))return twSkillNames[head];
  }
 }
 return fallback;
}
const storyLexicon = presentationLexicon.filter(row=>row?.kind==='story_title'||row?.kind==='story_choice');
const skillLexicon = presentationLexicon.filter(row=>['skill_source_key','skill_numeric','skill_content','skill_numeric_source_name'].includes(row?.kind));
const cardLexicon = presentationLexicon.filter(row=>row?.kind==='card');
function projectStoryEvent(event){
 if(!event || typeof event!=='object' || Array.isArray(event) || isLegacyActorEvent(event))return null;
 const titles=storyLexicon.filter(x=>x.kind==='story_title' && x.key.event_id===event.event_id);
 // Keep the legacy route untouched; content events with incomplete identity fail closed.
 if(event.kind!=='content_effect_v1' && !titles.length && !Object.hasOwn(event,'event_content_version') && !Object.hasOwn(event,'event_choice_ids'))return null;
 const choices=Array.isArray(event.choices)?event.choices:[];
 const raw=[event.title,...choices.map(x=>x&&x.label)].filter(x=>typeof x==='string');
 const unknown=()=>({title:'事件名称未收录',choices:choices.map(()=> '选项名称未收录'),raw});
 if(event.kind!=='content_effect_v1'||event.event_content_version!=='island-practice-unified-v1'||event.event_owner_kind!=='character'||titles.length!==1)return unknown();
 const title=titles[0];
 if(event.event_owner_id!==title.owner_id || (event.title!==title.original && event.title!=='【资料事件】'+title.original))return unknown();
 const entries=storyLexicon.filter(x=>x.kind==='story_choice'&&x.key.event_id===event.event_id);
 const ids=event.event_choice_ids;
 if(event.automatic!==false||!Array.isArray(ids)||!Array.isArray(event.choices)||!entries.length||ids.length!==entries.length||choices.length!==entries.length||new Set(ids).size!==ids.length)return unknown();
 const labels=[];
 for(let i=0;i<ids.length;i++){
  const found=entries.filter(x=>x.key.choice_id===ids[i]);
  if(found.length!==1||ids[i]!==entries[i].key.choice_id||!choices[i]||choices[i].label!==found[0].original)return unknown();
  labels.push(found[0].zh_cn);
 }
 return {title:title.zh_cn,choices:labels,raw};
}

// Exact typed keys only. Source-key rows describe the name-only shop namespace;
// they do not establish numeric IDs or equivalence with other namespaces.
function skillDisplayKey(kind,key){
 const shapes={skill_source_key:['skill_prices_canonical_alias','source_key'],skill_numeric:['bwiki_numeric_skill_id','skill_id'],skill_content:['content_unified_skill_id','skill_id'],skill_numeric_source_name:['bwiki_numeric_skill_source_name','skill_id','source_name']};
 if(typeof kind!=='string'||!Object.hasOwn(shapes,kind)||!key||typeof key!=='object'||Array.isArray(key))return null;
 const [namespace,...fields]=shapes[kind];
 if(Object.keys(key).length!==fields.length+1||!Object.hasOwn(key,'namespace')||key.namespace!==namespace||fields.some(field=>!Object.hasOwn(key,field)||typeof key[field]!=='string'||!key[field].trim()))return null;
 if((kind==='skill_numeric'||kind==='skill_numeric_source_name')&&!/^[0-9]+$/.test(key.skill_id))return null;
 return JSON.stringify([kind,namespace,...fields.map(field=>[field,key[field]])]);
}
// The page embeds fixed JSON once. No runtime dictionary replacement is
// supported: freeze that detached data so an indexed unknown cannot become a
// stale known after a row/key/array mutation. Game and queue data are untouched.
const skillDisplayIndex=(()=>{
 const freeze=value=>{if(value&&typeof value==='object'&&!Object.isFrozen(value)){Object.values(value).forEach(freeze);Object.freeze(value)}return value};
 freeze(presentationLexicon);Object.freeze(storyLexicon);Object.freeze(skillLexicon);
 const index=new Map(),empty=Object.freeze([]);
 for(const row of skillLexicon){
  const identity=skillDisplayKey(row.kind,row.key);
  if(identity===null)continue;
  if(!index.has(identity))index.set(identity,[]);
  index.get(identity).push(row);
 }
 for(const rows of index.values())Object.freeze(rows);
 // Keep the mutable Map private; expose only frozen buckets containing every
 // duplicate. Exact original/status/anchor checks remain at the call sites.
 return Object.freeze({rows:identity=>index.get(identity)||empty});
})();
function projectSkillName(kind,key,original){
 const unknown={status:'unknown',display:'名称未收录'};
 const identity=skillDisplayKey(kind,key);
 if(identity===null||typeof original!=='string'||!original.trim())return unknown;
 if(kind==='skill_numeric_source_name'&&key.source_name!==original)return unknown;
 const matches=skillDisplayIndex.rows(identity);
 if(matches.length===1){
  const row=matches[0];
  if(typeof row.original==='string'&&row.original===original&&row.identity_status==='resolved'&&typeof row.zh_cn==='string'&&row.zh_cn.trim()){
   const tw=twSkillDisplay(key?.skill_id,twSkillDisplay(original,row.zh_cn));
   return {status:'known',display:tw};
  }
  return unknown;
 }
 if(matches.length===0){
  const tw=twSkillDisplay(key?.skill_id,twSkillDisplay(original,null));
  if(typeof tw==='string'&&tw.trim())return {status:'known',display:tw};
 }
 return unknown;
}
function shopSkillName(name){return projectSkillName('skill_source_key',{namespace:'skill_prices_canonical_alias',source_key:name},name).display}
function projectNumericSkillName(id,name){
 const unknown={status:'unknown',display:'名称未收录'};
 const numericKey={namespace:'bwiki_numeric_skill_id',skill_id:id};
 const sourceKey={namespace:'bwiki_numeric_skill_source_name',skill_id:id,source_name:name};
 const numericIdentity=skillDisplayKey('skill_numeric',numericKey),sourceIdentity=skillDisplayKey('skill_numeric_source_name',sourceKey);
 if(numericIdentity===null||sourceIdentity===null)return unknown;
 const numericRows=skillDisplayIndex.rows(numericIdentity);
 const sourceRows=skillDisplayIndex.rows(sourceIdentity);
 // Duplicate relevant identities are never resolved by picking a first row.
 if(numericRows.length>1||sourceRows.length>1)return unknown;
 const primary=projectSkillName('skill_numeric',numericKey,name);
 if(!sourceRows.length)return primary;
 const source=projectSkillName('skill_numeric_source_name',sourceKey,name),row=sourceRows[0];
 if(source.status!=='known'||typeof row.traditional_anchor!=='string'||!row.traditional_anchor.trim())return unknown;
 // A separately resolved source key may cover an unresolved numeric lookup,
 // but it cannot contradict the numeric row's recorded anchor or known label.
 if(numericRows.length){const numeric=numericRows[0];if(numeric.original!==row.traditional_anchor||(numeric.identity_status==='resolved'&&(typeof numeric.zh_cn!=='string'||!numeric.zh_cn.trim()||twSkillDisplay(id,numeric.zh_cn)!==source.display)))return unknown}
 if(primary.status==='known')return primary.display===source.display?primary:unknown;
 return source;
}
function numericSkillName(id,name){return projectNumericSkillName(id,name).display}
function skillRawDetails(values){
 const raw=values.filter(value=>typeof value==='string');
 return raw.length?'<details><summary>技能原文</summary><p class="sub">中文名称按本地资料整理，台服官方译名未核实；原文见详情。</p><span data-exact-raw>'+raw.map(escapeRaw).join('、')+'</span></details>':'';
}

// A separate card namespace; neither names nor translated labels locate IDs.
function supportCardId(value){return typeof value==='string'&&/^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/.test(value)}
function supportCardKey(key){return !!key&&typeof key==='object'&&!Array.isArray(key)&&Reflect.ownKeys(key).length===1&&Object.hasOwn(key,'card_id')&&supportCardId(key.card_id)}
const cardDisplayIndex=(()=>{
 const index=new Map(),empty=Object.freeze([]);Object.freeze(cardLexicon);
 for(const row of cardLexicon){const id=row.key?.card_id;if(!supportCardId(id))continue;if(!index.has(id))index.set(id,[]);index.get(id).push(row)}
 for(const rows of index.values())Object.freeze(rows);
 return Object.freeze({rows:id=>index.get(id)||empty});
})();
function projectSupportCard(key,original){
 const unknown={status:'unknown',name:'支援卡名称未收录',title:'卡标题未收录'};
 const labels=value=>value&&typeof value==='object'&&!Array.isArray(value)&&Reflect.ownKeys(value).length===2&&['name','title'].every(field=>Object.hasOwn(value,field)&&typeof value[field]==='string'&&value[field].trim());
 if(!supportCardKey(key)||!labels(original))return unknown;
 const rows=cardDisplayIndex.rows(key.card_id);if(rows.length!==1)return unknown;
 const row=rows[0];
 if(!supportCardKey(row.key)||!labels(row.original)||row.original.name!==original.name||row.original.title!==original.title||!labels(row.zh_cn)||Object.hasOwn(row,'identity_status')&&row.identity_status!=='resolved')return unknown;
 return {status:'known',name:row.zh_cn.name,title:row.zh_cn.title};
}
function currentSupportCardIdentity(g,card){
 return !!card&&typeof card==='object'&&!Array.isArray(card)&&Array.isArray(g?.cards)&&g.cards.includes(card)&&supportCardId(card.card_id)&&supportCardId(card.instance_id)&&g.cards.filter(row=>row?.instance_id===card.instance_id).length===1&&g.cards.filter(row=>row?.card_id===card.card_id).length===1;
}
function currentSupportCard(g,card){
 return projectSupportCard(currentSupportCardIdentity(g,card)?{card_id:card.card_id}:null,{name:card?.name,title:card?.title});
}
function projectTrainingCardHints(g,position,rawNames){
 const unknown={status:'unknown',names:['提示来源未核实']};
 if(!Number.isInteger(position)||position<0||position>4||!Array.isArray(g?.cards)||!Array.isArray(rawNames)||Object.keys(rawNames).length!==rawNames.length||!Array.from(rawNames).every(name=>typeof name==='string'))return unknown;
 // Validate the actual view instances before filtering in its original order.
 if(Object.keys(g.cards).length!==g.cards.length||!Array.from(g.cards).every(card=>currentSupportCardIdentity(g,card)&&Number.isInteger(card.position)&&card.position>=-1&&card.position<=5&&typeof card.hint_mark==='boolean'))return unknown;
 const selected=g.cards.filter(card=>card.position===position&&card.hint_mark===true);
 if(rawNames.length!==selected.length||!rawNames.every((name,i)=>name===selected[i].name))return unknown;
 const projected=selected.map(card=>currentSupportCard(g,card));if(projected.some(card=>card.status!=='known'))return unknown;
 return {status:'known',names:projected.map(card=>card.name)};
}
function supportCardRawDetails(card){
 const raw={};for(const field of ['card_id','instance_id','name','title']){const value=card?.[field];raw[field]=value===null||['string','boolean','number'].includes(typeof value)?value:'格式未知'}
 return '<details><summary>支援卡原文</summary><p class="sub">名称按本地资料整理，台服官方译名未核实。</p><span data-exact-raw>'+escapeRaw(JSON.stringify(raw))+'</span></details>';
}
function trainingCardHintDetails(rawNames){
 const text=value=>value===null?'null':typeof value==='string'||typeof value==='boolean'||typeof value==='number'?JSON.stringify(value):'格式未知';
 const raw=Array.isArray(rawNames)?'['+Array.from(rawNames,text).join(',')+']':text(rawNames);
 return '<details><summary>未核实提示来源原文</summary><span data-exact-raw>'+escapeRaw(raw)+'</span></details>';
}

// Query-only sidecar. Never install DTO data into state or touch pending storage.
let legacyDisplayObserved=null,legacyDisplayCache=null,legacyDisplayFlight=null,legacyDisplayEpoch=0,legacyDisplaySuspended=false;
function presentationWire(value){
 const seen=new Set();
 const encode=x=>{
  if(x===null)return 'null';
  if(typeof x==='string'||typeof x==='boolean')return JSON.stringify(x);
  if(typeof x==='number'){if(!Number.isFinite(x))throw Error('Non-JSON number');return Object.is(x,-0)?'-0':JSON.stringify(x)}
  if(!x||typeof x!=='object'||seen.has(x))throw Error('Non-JSON value');
  seen.add(x);let result;
  if(Array.isArray(x)){
   if(Object.keys(x).length!==x.length||Reflect.ownKeys(x).length!==x.length+1)throw Error('Sparse or extended array');
   const parts=[];for(let i=0;i<x.length;i++){if(!Object.hasOwn(x,i))throw Error('Sparse array');parts.push(encode(x[i]))}result='['+parts.join(',')+']';
  }else{
   if(Object.prototype.toString.call(x)!=='[object Object]'||Reflect.ownKeys(x).length!==Object.keys(x).length)throw Error('Non-JSON object');
   result='{'+Object.keys(x).sort().map(key=>JSON.stringify(key)+':'+encode(x[key])).join(',')+'}';
  }
  seen.delete(x);return result;
 };
 return encode(value);
}
function isLegacyActorEvent(event){
 return Number.isSafeInteger(event?.random_event_id)&&[10,11,12,13,15,16,17].includes(event.random_event_id);
}
function isLegacyActorOuting(event){
 return Number.isSafeInteger(event?.random_event_id)&&event.random_event_id>=18&&event.random_event_id<=22;
}
function legacyDisplayBinding(data){
 if(typeof pageGeneration==='undefined'||typeof pageClosed==='undefined'||pageClosed||!Number.isSafeInteger(pageGeneration)||typeof data?.game_id!=='string'||!data.game_id||!Number.isSafeInteger(data.state_revision)||data.state_revision<0||!data?.game?.event||projectStoryEvent(data.game.event)!==null)return null;
 const outing=isLegacyActorOuting(data.game.event),actor=outing||isLegacyActorEvent(data.game.event);
 const actorTurn=actor?data.game.turn:null;
 if(outing&&data.game.turn_in_progress!==true)return null;
 if(actor&&(!Number.isSafeInteger(actorTurn)||actorTurn<1||actorTurn>72))return null;
 try{return {generation:pageGeneration,game_id:data.game_id,state_revision:data.state_revision,event:presentationWire(data.game.event),actorTurn}}catch(_){return null}
}
function sameLegacyBinding(a,b){return !!a&&!!b&&a.generation===b.generation&&a.game_id===b.game_id&&a.state_revision===b.state_revision&&a.event===b.event&&a.actorTurn===b.actorTurn}
function clearLegacyPresentation(){legacyDisplayEpoch++;legacyDisplayObserved=null;legacyDisplayCache=null;legacyDisplaySuspended=true;if(typeof state!=='undefined'&&state?.game?.event&&typeof renderEventPanel==='function')renderEventPanel(state)}
function legacyUnknown(event){let raw;try{raw=JSON.stringify(event,null,2)}catch(_){raw='事件原文格式无法展示'}return {title:'事件名称未收录',choices:(Array.isArray(event?.choices)?event.choices:[]).map(()=> '选项名称未收录'),outcomes:[],automaticLabels:[],sampleLabels:[],raw:[raw],legacy:true}}
function validateActorDisplay(projection,event,binding){
 const object=value=>!!value&&typeof value==='object'&&!Array.isArray(value);
 const keys=(value,expected)=>{
  const fields=expected.split(',');
  return object(value)&&Object.keys(value).length===fields.length&&fields.every(field=>Object.hasOwn(value,field));
 };
 const text=value=>typeof value==='string'&&value.trim().length>0;
 const outing=isLegacyActorOuting(event),kind=outing?'legacy_actor_outing/v1':'legacy_actor/v1';
 if(!(outing||isLegacyActorEvent(event))||!keys(projection,'automatic,choices,classification,details,kind,status,title')||
    projection.kind!==kind||projection.status!=='known'||!text(projection.title)||
    projection.automatic!==false||projection.classification!=='player_choice')return null;
 const details=projection.details;
 const detailFields='label_kind,original_event,owner,source_baseline';
 if(!keys(details,outing?detailFields+',phase,observed_turn':detailFields)||details.label_kind!=='整理显示标签'||
    details.source_baseline!=='e1380116eb9c73c84d91ff32a13a1074f323b28a')return null;
 const owner=details.owner;
 if(!keys(owner,'binding_id,character_id,content_version,event_id,selected_sha256,variant_id')||
    owner.character_id!=='chrono-genesis'||!['chrono-genesis-historian','chrono-genesis-historian-stories-v1'].includes(owner.variant_id)||
    !['island-practice-v1','island-practice-unified-v1','island-practice-rules-v1'].includes(owner.content_version)||
    owner.event_id!=='chrono-genesis-legacy-events'||owner.binding_id!=='legacy.character.chrono-genesis'||
    typeof owner.selected_sha256!=='string'||!/^[a-f0-9]{64}$/.test(owner.selected_sha256))return null;
 const eventFields='_classified,automatic,card_index,category,choices,classification,note,probability,random_event_id,source,title,trigger';
 const phaseFields=outing?',schedule_probability,schedule_simulated_probability,schedule_source,schedule_status':',pre_action_turn';
 const count=outing&&event.random_event_id===20?3:2;
 if(!keys(event,eventFields+phaseFields)||presentationWire(details.original_event)!==binding.event||event.automatic!==false||
    event._classified!==true||event.classification!=='player_choice'||!Number.isSafeInteger(binding.actorTurn)||
    event.card_index!==null||event.trigger!==null||event.probability!==null||
    !text(event.title)||!text(event.source)||!text(event.note)||
    !Array.isArray(event.choices)||event.choices.length!==count||
    !Array.isArray(projection.choices)||projection.choices.length!==count)return null;
 if(outing){
  if(details.phase!=='post_action'||details.observed_turn!==binding.actorTurn||event.category!=='角色外出'||
     owner.variant_id!=='chrono-genesis-historian-stories-v1'||owner.content_version!=='island-practice-unified-v1'||
     owner.selected_sha256!=='23a44c6d769204e3a4883ecf4146537f515cac21cbd256b79b4364e0f2bd7532'||
     event.schedule_source!=='https://altema.jp/umamusume/balancetyousei'||event.schedule_status!=='simulated_assumption'||
     event.schedule_probability!==null||event.schedule_simulated_probability!==1)return null;
 }else if(event.pre_action_turn!==binding.actorTurn||
          event.category!==(event.random_event_id<=13?'角色随机事件':'胜负服事件'))return null;
 const labels=[];
 for(let index=0;index<event.choices.length;index++){
  const choice=event.choices[index],row=projection.choices[index];
  if(!keys(choice,'effect,label')||!text(choice.label)||!object(choice.effect)||
     !keys(row,'choice_index,label')||row.choice_index!==index||!text(row.label))return null;
  labels.push(row.label);
 }
 return {title:projection.title,choices:labels,raw:[JSON.stringify(event,null,2)],actor:true,mixedPool:!outing};
}
function boundLegacySampleLabels(samples,choices,projected){
 // The producer emits one sample per classified choice or outcome. Raw
 // indices refer to the original template, independently of those positions.
 const count=choices.reduce((sum,choice)=>sum+(choice.outcomes?.length??1),0);
 if(samples.length!==count||count>32)return [];
 const rawIndices=new Set(),positions=new Set(),labels=[];
 const index=value=>Number.isSafeInteger(value)&&value>=0;
 for(const sample of samples){
  const ci=sample?.choice_index,oi=sample?.outcome_index,ri=sample?.raw_index;
  if(!index(ri)||ri>=count||!index(ci)||!choices[ci])return [];
  const choice=choices[ci],grouped=Object.hasOwn(choice,'outcomes');
  if(grouped?(!index(oi)||oi>=choice.outcomes.length):oi!==null)return [];
  const position=ci+':'+oi;
  const original=grouped?choice.outcomes[oi].label:choice.label;
  if(rawIndices.has(ri)||positions.has(position)||sample.label!==original)return [];
  rawIndices.add(ri);positions.add(position);
  const label=grouped?projected[ci].outcomes[oi].label:projected[ci].label;
  labels.push({wire:presentationWire(sample),label});
 }
 return labels;
}
function validateLegacyDisplay(dto,binding){
 const object=x=>!!x&&typeof x==='object'&&!Array.isArray(x),text=x=>typeof x==='string'&&x.trim().length>0;
 if(!object(dto)||Object.keys(dto).sort().join(',')!=='event,game_id,legacy_event,schema,state_revision'||dto.schema!=='practice-presentation-zh/v1'||dto.game_id!==binding.game_id||dto.state_revision!==binding.state_revision||presentationWire(dto.event)!==binding.event)return null;
 presentationWire(dto);
 const event=dto.event,p=dto.legacy_event,head=p?.details?.original_event;
 if(isLegacyActorEvent(event)||isLegacyActorOuting(event)||p?.kind==='legacy_actor/v1'||p?.kind==='legacy_actor_outing/v1')
  return validateActorDisplay(p,event,binding);
 if(!object(event)||!object(p)||p.status!=='known'||!text(p.title)||p.details?.title?.original!==event.title||typeof p.automatic!=='boolean'||p.automatic!==event.automatic||p.classification!==(p.automatic?'automatic':'player_choice')||!object(head)||head.title!==event.title||head.automatic!==p.automatic||head.classification!==p.classification||!Array.isArray(head.choices)||!Array.isArray(p.choices)||!Array.isArray(event.choices)||!head.choices.length||p.choices.length!==head.choices.length)return null;
 if(p.automatic?(event.choices.length!==0||head.choices.length!==1):event.choices.length!==head.choices.length)return null;
 const context=p.details.context,owner=head.legacy_card_candidate||head.legacy_tucker_candidate;
 if(!object(context)||context.status!=='known'||context.source?.status!=='known'||context.baseline!=='a2082475b07f329f39a73204be0a52e2a49e3082'||context.template_version!==context.baseline||context.source.template_version!==context.template_version||!object(owner)||!text(owner.card_id)||!text(owner.instance_id)||!text(owner.kind)||!text(owner.event_id)||!text(owner.binding_id)||typeof owner.selection_sha256!=='string'||!/^[a-f0-9]{64}$/.test(owner.selection_sha256)||context.selection_sha256!==owner.selection_sha256||context.event_identity?.instance_id!==owner.instance_id||context.event_identity.family!==(Object.hasOwn(head,'legacy_card_candidate')?'legacy':'tucker'))return null;
 for(const field of ['title','automatic','classification','_classified','legacy_card_candidate','legacy_tucker_candidate','legacy_card_slot','legacy_tucker_slot','card_index','random_event_id','kind','tucker_slot','pre_action_turn']){
  if(Object.hasOwn(head,field)!==Object.hasOwn(event,field)||Object.hasOwn(head,field)&&presentationWire(head[field])!==presentationWire(event[field]))return null;
 }
 const key={card_id:owner.card_id,kind:owner.kind};
 if(Object.hasOwn(head,'legacy_card_candidate')){if(!Number.isSafeInteger(owner.ordinal)||owner.ordinal<0)return null;key.ordinal=owner.ordinal}else if(owner.kind==='outing')key.stage=owner.stage;
 if(presentationWire(key)!==presentationWire(context.event_identity?.key))return null;
 const result={title:p.title,choices:[],outcomes:[],automaticLabels:[],sampleLabels:[],raw:[JSON.stringify(event,null,2),JSON.stringify(head,null,2)],legacy:true};
 for(let i=0;i<p.choices.length;i++){
  const row=p.choices[i],raw=head.choices[i],preview=p.automatic?raw:event.choices[i];
  if(!object(row)||!object(raw)||!object(preview)||row.choice_index!==i||!Number.isSafeInteger(row.choice_index)||!text(row.label)||row.role!==(p.automatic?'automatic':'player_choice')||typeof raw.label!=='string'||preview.label!==raw.label||row.details?.original!==raw.label||!Array.isArray(row.outcomes))return null;
  const has=Object.hasOwn(raw,'outcomes');
  if(has?(!Array.isArray(raw.outcomes)||!raw.outcomes.length||!text(raw.outcome_kind)||row.outcome_kind!==raw.outcome_kind||!Object.hasOwn(preview,'outcomes')||!Array.isArray(preview.outcomes)||preview.outcome_kind!==raw.outcome_kind||preview.outcomes.length!==raw.outcomes.length||row.outcomes.length!==raw.outcomes.length):(Object.hasOwn(row,'outcome_kind')||Object.hasOwn(preview,'outcomes')||row.outcomes.length!==0))return null;
  const labels=[];
  for(let j=0;j<row.outcomes.length;j++){
   const outcome=row.outcomes[j];if(!object(outcome)||outcome.outcome_index!==j||!Number.isSafeInteger(outcome.outcome_index)||outcome.role!=='outcome'||!text(outcome.label)||!object(raw.outcomes[j])||!object(preview.outcomes[j])||preview.outcomes[j].label!==raw.outcomes[j].label||outcome.details?.original!==raw.outcomes[j].label)return null;
   labels.push(outcome.label);
  }
  result.outcomes.push(labels);if(p.automatic)result.automaticLabels.push(row.label);else result.choices.push(row.label);
 }
 // Compare each source to its counterpart in the independently verified
 // head. Card numeric evidence and the outer event can cite different sources.
 const explanation=event.card_effect_explanation,verified=head.card_effect_explanation;
 const standard=Object.hasOwn(head,'legacy_card_candidate'),tucker=Object.hasOwn(head,'legacy_tucker_candidate');
 result.mixedPool=standard!==tucker&&(standard?['normal','chain'].includes(owner.kind):
  owner.kind==='guidance'&&owner.pre_action===true&&owner.turn===head.pre_action_turn);
 const occurrence=standard?head.random_event_id:owner.occurrence_key;
 if(standard!==tucker&&text(occurrence)&&context.event_identity.occurrence_key===occurrence&&
    owner.binding_id==='legacy.card.'+owner.card_id&&text(event.source)&&event.source===head.source&&
    object(explanation)&&object(verified)&&explanation.schema==='card-effect-explanation/v1'&&
    explanation.status==='known'&&text(explanation.source)&&explanation.card_id===owner.card_id&&
    explanation.instance_id===owner.instance_id&&presentationWire(explanation)===presentationWire(verified)&&
    Array.isArray(verified.samples)){
  result.sampleLabels=boundLegacySampleLabels(verified.samples,head.choices,p.choices);
 }
 return result;
}
function legacySampleLabel(sample,projection){try{const wire=presentationWire(sample),rows=projection.sampleLabels.filter(row=>row.wire===wire);return rows.length===1?rows[0].label:'名称未收录'}catch(_){return '名称未收录'}}
function legacyProjectionFor(data){
 if(!data?.game?.event)return null;
 const binding=legacyDisplayBinding(data);
 if(!legacyDisplaySuspended&&sameLegacyBinding(binding,legacyDisplayObserved)&&sameLegacyBinding(binding,legacyDisplayBinding(state))&&sameLegacyBinding(binding,legacyDisplayCache?.binding)&&legacyDisplayCache.epoch===legacyDisplayEpoch)return legacyDisplayCache.projection||legacyUnknown(data.game.event);
 return legacyUnknown(data.game.event);
}
function syncLegacyPresentation(data){
 const binding=legacyDisplayBinding(data);
 if(!sameLegacyBinding(binding,legacyDisplayObserved)){
  legacyDisplayEpoch++;legacyDisplayObserved=binding;legacyDisplayCache=null;
 }
 legacyDisplaySuspended=false;
 if(binding&&!legacyDisplayFlight&&!legacyDisplayCache&&typeof request==='function')void queryLegacyPresentation();
}
async function queryLegacyPresentation(){
 if(legacyDisplayFlight||legacyDisplaySuspended||!legacyDisplayObserved)return;
 const binding=legacyDisplayObserved,epoch=legacyDisplayEpoch,flight={binding,epoch};legacyDisplayFlight=flight;
 try{
  const dto=await request('/api/presentation-zh',{});
  if(legacyDisplaySuspended||epoch!==legacyDisplayEpoch||!sameLegacyBinding(binding,legacyDisplayObserved)||!sameLegacyBinding(binding,legacyDisplayBinding(state)))return;
  let projection=null;try{projection=validateLegacyDisplay(dto,binding)}catch(_){}
  legacyDisplayCache={binding,epoch,projection};renderEventPanel(state);
 }catch(_){
  if(!legacyDisplaySuspended&&epoch===legacyDisplayEpoch&&sameLegacyBinding(binding,legacyDisplayObserved)&&sameLegacyBinding(binding,legacyDisplayBinding(state))){legacyDisplayCache={binding,epoch,projection:null};renderEventPanel(state)}
 }finally{
  if(legacyDisplayFlight===flight)legacyDisplayFlight=null;
  if(!legacyDisplaySuspended&&legacyDisplayObserved&&!legacyDisplayCache&&sameLegacyBinding(legacyDisplayObserved,legacyDisplayBinding(state)))void queryLegacyPresentation();
 }
}
