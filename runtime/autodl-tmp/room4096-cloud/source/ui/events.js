// Event choices and references, plus read-only refresh after an ambiguous reply.
async function refreshEventConflict(e){try{const fresh=await request('/api/state');state=fresh;render(fresh)}catch(_){}error((e.conflict==='event_state'?'状态已变化；已尝试刷新，请重新核对。':'操作结果未知；不会自动重发，请刷新并核对。')+' '+e.message)}

function isEventSourceText(source){
 return typeof source==='string'&&source.length<=2000&&source.trim().length>0&&
  !/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff<>]/u.test(source);
}
function hasEventSources(sources){
 return Array.isArray(sources)&&sources.length>0&&Array.from(sources).every(isEventSourceText);
}
function appendEventSourceDetails(container,title,sources){
 const details=document.createElement('details'),summary=document.createElement('summary');
 summary.textContent=title;
 details.appendChild(summary);
 for(const source of sources){
  const original=document.createElement('div');
  original.className='detail';
  original.setAttribute('data-exact-raw','');
  original.textContent=source;
  details.appendChild(original);
 }
 container.appendChild(details);
}

function eventReferenceConfirmed(event){
 const ref=event?.reference_selection;
 return !!ref&&typeof ref==='object'&&!Array.isArray(ref)&&ref.status==='community_reference_TW_unverified'&&hasEventSources(ref.sources);
}
function eventPreviewReferenceConsistent(event,effect){
 const hasRef=Object.hasOwn(event,'reference_selection'),hasDisagreements=Object.hasOwn(event,'source_disagreements'),stage=event.title==='塔可外出第1次'?1:event.title==='塔可外出第2次'?2:0;
 if(!hasRef&&!hasDisagreements)return stage===0;
 const ref=event.reference_selection,items=event.source_disagreements;
 if(!eventReferenceConfirmed(event)||!isEventSourceText(event.source)||typeof ref.rationale!=='string'||!ref.rationale.trim()||!Array.isArray(items)||!items.length||!effect||typeof effect!=='object'||Array.isArray(effect))return false;
 const sources=event.source.split(' | '),indices={speed:0,stamina:1,power:2,guts:3,wisdom:4};
 if(!ref.sources.every(x=>sources.includes(x)))return false;
 if(stage){
  const expectedSources=['https://gamewith.jp/uma-musume/article/show/504764','https://umamusumelabo.com/chara_support/ssr-tuckerbryne','https://game8.jp/umamusume/700422'];
  const sameKeys=(obj,keys)=>obj&&typeof obj==='object'&&!Array.isArray(obj)&&Object.keys(obj).length===keys.length&&keys.every(k=>Object.hasOwn(obj,k));
  const item=items[0],extraSource='https://wiki.biligame.com/umamusume/【本能有在咆哮嗎！？】塔可拜茵';if((sources.length!==3&&sources.length!==4)||(sources.length===4&&sources[3]!==extraSource)||!expectedSources.every((v,i)=>sources[i]===v)||ref.sources.length!==2||!ref.sources.every((v,i)=>v===expectedSources[i])||items.length!==1||!item||item.source!==expectedSources[2]||item.field!==(stage===1?'stats':'stats_and_hint')||!sameKeys(item.selected,stage===1?['stamina']:['speed','hint'])||!sameKeys(item.reported,stage===1?['speed']:['stamina','hint']))return false;
  const otherStat=item.reported[stage===1?'speed':'stamina'];if(typeof otherStat!=='number'||!Number.isFinite(otherStat)||(stage===2&&item.reported.hint!=='未列'))return false;
 }
 for(const item of items){
  if(!item||typeof item!=='object'||Array.isArray(item)||!['stats','stats_and_hint'].includes(item.field)||typeof item.source!=='string'||!sources.includes(item.source)||ref.sources.includes(item.source))return false;
  const validMap=x=>x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).length>0&&Object.keys(x).every(k=>Object.hasOwn(indices,k)||(item.field==='stats_and_hint'&&k==='hint'))&&Object.keys(x).some(k=>Object.hasOwn(indices,k));
  if(!validMap(item.selected)||!validMap(item.reported)||(item.field==='stats_and_hint'&&!Object.hasOwn(item.selected,'hint')))return false;
  if(!Array.isArray(effect.stats)||effect.stats.length!==5)return false;
  for(const key of new Set([...Object.keys(item.selected),...Object.keys(item.reported)])){
   if(Object.hasOwn(indices,key)){const selected=Object.hasOwn(item.selected,key)?item.selected[key]:0;if(typeof selected!=='number'||!Number.isFinite(selected)||effect.stats[indices[key]]!==selected)return false}
  }
  for(const [key,value] of Object.entries(item.selected)){
   if(key==='hint'){const hint=effect.hint;if(!Array.isArray(value)||value.length!==2||typeof value[0]!=='string'||typeof value[1]!=='number'||!Number.isFinite(value[1])||!Array.isArray(hint)||hint.length!==2||hint[0]!==value[0]||hint[1]!==value[1])return false}
   else if(typeof value!=='number'||!Number.isFinite(value)||!Array.isArray(effect.stats)||effect.stats.length!==5||effect.stats[indices[key]]!==value)return false;
  }
 }
 return true;
}
function randomConditionText(value){
 const object=value&&typeof value==='object'&&!Array.isArray(value);
 const name=object?value.name:value;const p=object?value.probability:null;
 const probability=typeof p==='number'&&Number.isFinite(p)&&p>=0&&p<=1?Number((p*100).toPrecision(12))+'%':'未知';
 return conditionName(name)+'；概率：'+probability;
}
function tuckerNewYearHintName(event,effect,projection){
 const owner=event.legacy_tucker_candidate,hint=effect.hint;
 if(event._classified!==true||event.classification!=='automatic'||
    owner?.card_id!=='tucker-bryne-instinct'||owner.instance_id!=='deck-tucker-bryne-instinct'||
    owner.kind!=='new_year'||owner.turn!==25||owner.occurrence_key!=='tucker.v1:deck-tucker-bryne-instinct:new_year:25'||
    !Array.isArray(hint)||hint.length!==2||hint[0]!=='端緒'||hint[1]!==3)return null;

 const samples=event.card_effect_explanation?.samples;
 if(!projection?.legacy||projection.automaticLabels?.length!==1||projection.outcomes?.[0]?.length!==0||
    projection.sampleLabels?.length!==1||!Array.isArray(samples)||samples.length!==1)return null;
 const sample=samples[0];
 if(sample?.raw_index!==0||sample.choice_index!==0||sample.outcome_index!==null||sample.value_basis!=='effective')return null;
 const sampleLabel=legacySampleLabel(sample,projection);
 if(sampleLabel==='名称未收录'||sampleLabel!==projection.automaticLabels[0])return null;
 try{
  if(presentationWire(sample.candidate_effect)!==presentationWire(effect))return null;
 }catch(_){return null}

 // The bound Japanese hint has an explicit source identity in the fixed dictionary.
 const sourceKey={namespace:'skill_prices_canonical_alias',source_key:'开端'};
 const numericKey={namespace:'bwiki_numeric_skill_id',skill_id:'203242'};
 const rows=skillDisplayIndex.rows(skillDisplayKey('skill_source_key',sourceKey));
 if(rows.length!==1||rows[0].source_skill_id!==numericKey.skill_id||
    rows[0].japanese_source_name!==hint[0]||rows[0].traditional_anchor!=='開端')return null;
 const source=projectSkillName('skill_source_key',sourceKey,sourceKey.source_key);
 const numeric=projectSkillName('skill_numeric',numericKey,rows[0].traditional_anchor);
 return source.status==='known'&&numeric.status==='known'&&
  source.display===sourceKey.source_key&&numeric.display===source.display?source.display:null;
}
function eventAutomaticEffectText(event,projection){
 if(!event||event.automatic!==true||!Array.isArray(event.choices)||event.choices.length!==0)return '';
 const effect=event.automatic_effect;if(!effect||typeof effect!=='object'||Array.isArray(effect)||!eventPreviewReferenceConsistent(event,effect))return '';
 const labels={max_hp:'体力上限',hp:'体力',mood:'心情',pt:'技能点',bond:'塔可羁绊',card_bond:'卡片羁绊',pioneer:'开拓点',boost:'次回合得意率',unique_gain:'固有技能等级变化'};
 const number=v=>typeof v==='number'&&Number.isFinite(v)?(v>=0?'+':'')+v:'未知（格式不支持）';
 const parts=[];
 for(const [key,value] of Object.entries(effect)){
  if(Object.hasOwn(labels,key))parts.push(labels[key]+' '+number(value));
  else if(key==='stats')parts.push('五维：'+(Array.isArray(value)&&value.length===5?value.map((v,i)=>names[i]+' '+number(v)).join('、'):'未知（格式不支持）'));
  else if(key==='hint'){
   if(!Array.isArray(value)||value.length!==2||typeof value[0]!=='string'){
    parts.push('技能提示：未知（格式不支持）');
   }else{
    const name=event.kind==='tucker_classic_new_year'?
     (tuckerNewYearHintName(event,effect,projection)??'名称未收录'):hintName(value[0]);
    parts.push('技能提示：'+name+' '+number(value[1]));
   }
  }
  else if(key==='condition')parts.push('状态：'+(typeof value==='string'?conditionName(value):'未知（格式不支持）'));
  else if(key==='random_condition')parts.push('随机状态：'+randomConditionText(value));
  else if(key==='unlock')parts.push(value===true?'解锁塔可外出':value===false?'不解锁塔可外出':'外出解锁效果未知');
  else if(key==='clear_known_bad')parts.push(value===true?'解除已收录负面状态：练习下手、容易发胖、有点熬夜':value===false?'不解除已收录负面状态':'负面状态解除效果未知');
  else parts.push('未识别效果字段：'+key+'（效果未知）');
 }
 const note=typeof event.automatic_effect_note==='string'&&event.automatic_effect_note?'\n'+event.automatic_effect_note:'';
 return '自动结算前候选效果（非实际变化；体力、属性、羁绊等上限和当前状态可能影响实际变化）：\n'+(parts.length?parts.join(' · '):'未列效果字段，具体效果未知。')+note;
}
function eventReferenceText(event,sourceDetails){
 if(!event||typeof event!=='object'||Array.isArray(event))return '';
 if(event.kind==='content_effect_v1'){
  // Reject whole malformed fields: never coerce objects or silently truncate evidence.
  const safeText=(x,max)=>typeof x==='string'&&x.length>0&&x.length<=max&&x.trim()===x&&!/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff<>]/u.test(x)?x:'未知（未提供或格式不支持）';
  const id=x=>typeof x==='string'&&x.length<=160&&/^[A-Za-z0-9][A-Za-z0-9._:-]*$/.test(x)?x:'未知（未提供或格式不支持）';
  const trigger=event.event_trigger&&typeof event.event_trigger==='object'&&!Array.isArray(event.event_trigger)?event.event_trigger:null;
  const probability=trigger&&trigger.probability&&typeof trigger.probability==='object'&&!Array.isArray(trigger.probability)?trigger.probability:null;
  const rate=probability&&typeof probability.value==='number'&&Number.isFinite(probability.value)&&probability.value>=0&&probability.value<=1?String(probability.value):'未知（未提供或格式不支持）';
  const sourceIds=probability&&Array.isArray(probability.source_ids)&&probability.source_ids.length>0&&probability.source_ids.length<=32&&probability.source_ids.every(x=>id(x)===x)?probability.source_ids.join('、'):'未知（未提供或格式不支持）';
  const turn=Number.isSafeInteger(event.occurrence_turn)&&event.occurrence_turn>=1&&event.occurrence_turn<=72?String(event.occurrence_turn):'未知（未提供或格式不支持）';
  const phase=event.event_phase==='pre_action'?'行动前（pre_action）':event.event_phase==='post_action'?'行动后（post_action）':'未知（未提供或格式不支持）';
  return ['资料事件（练习房）：', '事件 ID：'+id(event.event_id), '资料版本：'+id(event.event_content_version), '本局发生回合：'+turn, '发生阶段：'+phase, '练习触发概率值（0–1）：'+rate, '概率依据来源 ID：'+sourceIds, '练习假设：'+safeText(probability&&probability.practice_assumption,1000), '台服触发时点、条件及概率：未知；练习值不代表台服实测。'].join('\n');
 }
 const ref=event.reference_selection,items=event.source_disagreements;
 if(!ref||typeof ref!=='object'||Array.isArray(ref)||!Array.isArray(items))return '';
 const namesByField={speed:'速度',stamina:'耐力',power:'力量',guts:'意志',wisdom:'智力',hint:'技能提示',upper_bond:'上选项羁绊',stats:'属性',stats_and_hint:'属性与技能提示'};
 const label=k=>Object.hasOwn(namesByField,k)?namesByField[k]:String(k);
 const value=(v,k)=>{
  if(v===null||v===undefined)return '未知';
  if(typeof v==='number')return Number.isFinite(v)?(v>=0?'+':'')+v:'未知';
  if(typeof v==='string')return v;
  if(Array.isArray(v))return k==='hint'&&v.length===2&&typeof v[0]==='string'&&typeof v[1]==='number'&&Number.isFinite(v[1])?hintName(v[0])+' 提示'+(v[1]>=0?'+':'')+v[1]:'未知（格式不支持）';
  if(typeof v==='object'){const entries=Object.entries(v);return entries.length?entries.map(([key,x])=>label(key)+' '+value(x,key)).join('、'):'未知（未列字段）'}
  return '未知（格式不支持）';
 };
 const knownSources=hasEventSources(ref.sources);
 const confirmed=eventReferenceConfirmed(event)&&(event.automatic!==true||!!eventAutomaticEffectText(event));
 const lines=[(confirmed?'练习房选用来源：':'记录的来源（选用状态未知）：')+(knownSources?'见原文':'未知')];
 if(knownSources)sourceDetails?.push([confirmed?'选用来源原文':'候选来源原文',ref.sources]);
 lines.push('来源依据：'+(typeof ref.rationale==='string'&&ref.rationale?ref.rationale:'未知'));
 lines.push('来源状态：'+(ref.status==='community_reference_TW_unverified'?'社区参考，台服未验证':typeof ref.status==='string'&&ref.status?ref.status:'未知'));
 if(event.automatic===true)lines.push(!confirmed?'自动事件：仅能继续；来源选用或效果尚未核验，以下为来源候选。':eventAutomaticEffectText(event)?'自动事件：仅能继续；以下列出来源分歧。':'自动事件：仅能继续；以下选定值只覆盖已暴露的分歧字段，其余选定奖励字段未提供。');
 for(const item of items){
  if(!item||typeof item!=='object'||Array.isArray(item)){lines.push('来源分歧：未知（格式不支持）');continue}
  const field=typeof item.field==='string'?item.field:'未知',knownSource=isEventSourceText(item.source);
  if(knownSource)sourceDetails?.push(['分歧报告来源原文',[item.source]]);
  lines.push(label(field)+(confirmed?'：练习选用 ':'：记录的候选 ')+value(item.selected,field)+'；'+
   (knownSource?'来源见原文':'来源未知')+' 报告 '+value(item.reported,field)+'。');
 }
 return lines.join('\n');
}
// The display snapshot carries effects; the original event remains the action contract.
function queuedEventDisplay(game){
 const event=game.event,display=game.event_display;
 if(!event||display?.schema!=='practice-event-display/v1'||typeof display.automatic!=='boolean'||
    display.automatic!==event.automatic||!Array.isArray(display.choices)||
    !Array.isArray(event.choices)||!isEventSourceText(display.title))return null;
 if(display.automatic?event.choices.length!==0:display.choices.length!==event.choices.length)return null;
 if(Object.hasOwn(display,'event_id')&&display.event_id!==(event.event_id??event.random_event_id??null))return null;
 if(Object.hasOwn(display,'kind')&&display.kind!==(event.kind??null))return null;
 if(Object.hasOwn(display,'positive_condition_practice')&&
    !samePreviewEffect(display.positive_condition_practice,event.positive_condition_practice))return null;
 for(const key of ['random_event_id','occurrence_turn']){
  if(Object.hasOwn(display,key)&&display[key]!==event[key])return null;
 }
 for(const [index,row] of display.choices.entries()){
  if(!row||row.index!==(display.automatic?null:index)||!isEventSourceText(row.label)||
     (row.effect!==null&&!eventEffectObject(row.effect))||!Array.isArray(row.outcomes)||
     row.outcomes.some(outcome=>!eventEffectObject(outcome)))return null;
  if(!display.automatic){
   const original=event.choices[index];
   if(!original||!samePreviewEffect(row.effect,original.effect??null)||
      !samePreviewEffect(row.outcomes,original.outcomes??[]))return null;
  }
 }
 return display;
}

function eventEffectObject(value){
 return !!value&&typeof value==='object'&&!Array.isArray(value);
}
function samePreviewEffect(left,right){
 try{return typeof presentationWire==='function'?presentationWire(left)===presentationWire(right):
  JSON.stringify(left)===JSON.stringify(right)}catch(_){return false}
}
function eventPreviewLabel(text,fallback){
 if(!isEventSourceText(text))return fallback;
 const label=displayText(text);
 return /\p{Script=Han}/u.test(label)&&!/[\p{Script=Hiragana}\p{Script=Katakana}]/u.test(label)?label:fallback;
}
function commonEventPreviewEffect(effects){
 return Object.fromEntries(Object.entries(effects[0]).filter(([key,value])=>
  effects.every(effect=>Object.hasOwn(effect,key)&&samePreviewEffect(effect[key],value))));
}
function eventPreviewRate(value){
 return typeof value==='number'&&Number.isFinite(value)&&value>=0&&value<=1?
  Number((value*100).toPrecision(12))+'%':null;
}
function completeEventPreviewRates(weights){
 return weights.every(weight=>eventPreviewRate(weight)!==null)&&
  Math.abs(weights.reduce((sum,weight)=>sum+weight,0)-1)<=1e-6;
}
function supportStatPreviewRates(row,outcomeCount){
 // Native outcomes intentionally retain their original unweighted payload.
 // Use the two estimates in display order only when both are available.
 if(outcomeCount!==2||!Array.isArray(row?.outcome_display)||row.outcome_display.length!==2)return null;
 if(!row.outcome_display.every(outcome=>outcome?.probability_basis==='support_stat'&&
    outcome.probability_kind==='practice_assumption'))return null;
 const weights=row.outcome_display.map(outcome=>outcome?.probability);
 return completeEventPreviewRates(weights)?weights:null;
}
function eventPreviewCondition(name){
 if(name==='切れ者'||name==='聪明伶俐')return '聪明伶俐（天赋异禀）';
 if(['练习上手','练习上手◎','爱娇'].includes(name))return name;
 return conditionName(name);
}
function eventPreviewEffect(effect,descriptions){
 const fields={max_hp:'体力上限',hp:'体力',mood:'心情',pt:'技能点',bond:'塔可羁绊',card_bond:'支援卡羁绊',
  pioneer:'开拓点',boost:'次回合得意率',guests:'嘉宾',unique_gain:'固有技能等级'};
 const signed=n=>(n>=0?'+':'')+n;
 const parts=[];
 for(const [key,value] of Object.entries(effect)){
  if(Object.hasOwn(fields,key)&&Number.isFinite(value))parts.push(fields[key]+' '+signed(value)+(key==='mood'?' 档':''));
  else if(key==='stats'&&Array.isArray(value)&&value.length===5&&value.every(Number.isFinite)){
   if(value[0]!==0&&value.every(n=>n===value[0]))parts.push('五维各 '+signed(value[0]));
   else value.forEach((n,i)=>{if(n)parts.push(names[i]+' '+signed(n))});
  }else if(key==='hint'&&Array.isArray(value)&&value.length===2&&typeof value[0]==='string'&&Number.isFinite(value[1])){
   const label=hintName(value[0]);
   parts.push((label==='名称未收录'?'技能名待核':label)+'提示 '+signed(value[1])+' 级');
  }else if(key==='condition'&&typeof value==='string')parts.push('获得状态：'+eventPreviewCondition(value));
  else if(key==='random_condition'&&(typeof value==='string'||eventEffectObject(value))){
   const name=typeof value==='string'?value:value.name;
   const rate=eventPreviewRate(value?.probability);
   parts.push('随机状态候选：'+eventPreviewCondition(name)+'（'+(rate===null?'练习比例未提供':'本地练习 '+rate)+'）');
  }else if(key==='random_stats'&&Number.isInteger(value?.count)&&value.count>=1&&value.count<=5&&Number.isFinite(value.value)){
   parts.push('五维中随机抽 '+value.count+' 项，各 '+signed(value.value)+'（等概率取组合）');
  }else if(key==='unlock'&&value===true)parts.push('解锁塔可外出');
  else if(key==='unlock_occurs'&&value===true)parts.push('排入塔可外出解锁事件');
  else if(key==='clear_known_bad'&&value===true)parts.push('解除已收录负面状态');
  else if(key==='christmas_turn'&&(value===71||value===72))parts.push('采用 12 月'+(value===71?'前半':'后半')+'的圣诞时点');
  else if(key==='ending_rule'&&typeof value==='string')parts.push('采用此选项对应的结局参考规则');
  else if((key==='card_event'||key==='extra_event')&&Number.isInteger(value)&&value>=0)parts.push('追加后续事件');
  else if(Array.isArray(descriptions)){
   const text=descriptions.find(row=>row?.kind===key&&samePreviewEffect(row.value,value))?.text;
   if(isEventSourceText(text)&&!text.startsWith(key+'：'))parts.push(text);
  }
 }
 return parts.join('、');
}
function eventPreviewLines(row,{outcomeLabels=[],nativeOutcomeKind,nativeRateModel,inferUniform=true,positivePractice=[]}={}){
 if(row.resolution==='conditional')return isEventSourceText(row.note)?[row.note]:[];
 const base=eventEffectObject(row.effect)?row.effect:{};
 const outcomes=Array.isArray(row.outcomes)?row.outcomes:[];
 const candidates=outcomes.filter(outcome=>eventEffectObject(outcome?.effect));
 const complete=outcomes.length===candidates.length;
 const kind=nativeOutcomeKind??row.outcome_mode??row.outcome_kind,rateModel=nativeRateModel??row.rate_model;
 const random=kind==='random';
 const effective=random?candidates.map(outcome=>({...base,...outcome.effect})):candidates.map(outcome=>outcome.effect);
 const common=complete&&candidates.length&&(random||kind==='unknown_common')?commonEventPreviewEffect(effective):{};
 const shared=random&&outcomes.length?common:row.resolution==='unknown'&&!outcomes.length&&
  Array.isArray(row.effects)&&!row.effects.length?{}:{...base,...common};
 const randomKey=key=>key==='random_condition'||key==='random_stats';
 const fixed=eventPreviewEffect(Object.fromEntries(Object.entries(shared).filter(([key])=>!randomKey(key))),row.effects);
 const lines=fixed?[((candidates.length&&Object.keys(common).length)?'共同效果：':'固定效果：')+fixed]:[];
 const additional=eventPreviewEffect(Object.fromEntries(Object.entries(shared).filter(([key,value])=>randomKey(key)&&
  !(key==='random_condition'&&value?.probability_basis==='user_positive_condition_practice'&&
    positivePractice.some(record=>record.condition===value.name&&record.probability===value.probability)))));
 if(additional)lines.push(additional);
 if(candidates.length){
  const supportStat=rateModel==='support_stat';
  const estimates=random&&complete&&supportStat?supportStatPreviewRates(row,candidates.length):null;
  const weights=estimates??candidates.map((outcome,index)=>outcome.probability??
   (complete&&!supportStat?row.outcome_display?.[index]?.probability:null));
  const weighted=random&&complete&&completeEventPreviewRates(weights);
  const uniform=random&&complete&&inferUniform&&!rateModel&&weights.every(weight=>weight==null);
  const mode=random?'系统抽取的结果':kind==='unknown_common'?'来源分歧（仅共有效果结算）':'条件或来源候选';
  for(const [index,outcome] of candidates.entries()){
   const description=complete?row.outcome_display?.[index]:null;
   const label=eventPreviewLabel(outcomeLabels[index]??description?.label??outcome.label,'候选 '+(index+1));
   const effect=eventPreviewEffect(Object.fromEntries(Object.entries(effective[index]).filter(([key])=>!Object.hasOwn(common,key))),description?.effects);
   const rate=weighted?eventPreviewRate(weights[index]):uniform?eventPreviewRate(1/candidates.length):null;
   lines.push(mode+' · '+label+(effect?'：'+effect:'')+(rate?'（本地练习'+(estimates?'估计 ':' ')+rate+'）':''));
  }
  if(random&&!weighted&&!uniform){
   lines.push(supportStat?'属性对应的本地练习估计比例未知。':'本地练习分支比例未提供。');
  }
 }
 if(!lines.length&&row.resolution!=='unknown'){
  const text=Array.isArray(row.effect_text)?row.effect_text:
   typeof row.effect_text==='string'?row.effect_text.split(/\r?\n/):[];
  lines.push(...text.filter(isEventSourceText));
 }
 if(isEventSourceText(row.note)&&!lines.includes(row.note))lines.push(row.note);
 return lines;
}
function positiveEventRows(event,index){
 const rows=Array.isArray(event?.positive_condition_practice)?event.positive_condition_practice:[];
 return rows.filter(row=>row?.choice_index===index&&row.probability===0.1&&row.real_probability===null&&
  row.probability_basis==='user_positive_condition_practice'&&typeof row.condition==='string'&&
  eventPreviewCondition(row.condition)!=='状态未知');
}
function positiveEventPreview(event,index,choice,rows=positiveEventRows(event,index)){
 const labels=[...new Set(rows.map(row=>eventPreviewCondition(row.condition)))];
 const lines=labels.map(name=>'本选项获得'+name+'的练习机会合计 10%。');
 const outcomes=choice?.outcomes;
 if(event.failure_worst===true&&index===1&&labels.includes('练习上手')&&Array.isArray(outcomes)&&outcomes.length===3&&
    outcomes.every(outcome=>eventPreviewRate(outcome?.probability)!==null)){
  const recovery=outcomes.find(outcome=>outcome.effect?.hp===10&&outcome.effect.condition==='练习上手');
  const injuries=outcomes.filter(outcome=>outcome!==recovery&&outcome.effect?.mood<0);
  if(recovery&&injuries.length===2){
   const injuryRate=eventPreviewRate(injuries.reduce((sum,outcome)=>sum+outcome.probability,0));
   if(injuryRate!==null)lines.unshift('本地练习：重伤合计 '+injuryRate+'，恢复 '+eventPreviewRate(recovery.probability)+'。');
  }
 }
 return lines;
}
function hasDisplayPositiveSummary(display,row,positivePractice){
 // The typed native rows are the authority. Text is checked only to avoid
 // repeating a rate the backend already explains for this choice.
 return Array.isArray(display?.positive_condition_practice)&&positivePractice.length>0&&
  isEventSourceText(row.note)&&positivePractice.every(record=>
   row.note.includes(eventPreviewCondition(record.condition)))&&
  /(?:^|[^0-9.])10(?:\.0+)?%/.test(row.note);
}
function eventButtonPreviews(event,display,projection){
 if(!Array.isArray(event?.choices)||event.automatic!==false)return null;
 if(!display&&(event._classified!==true||projection?.hideChoiceEffects))return null;
 const positive=event.choices.some((_,index)=>positiveEventRows(event,index).length>0);
 if(!display&&!positive&&(!projection||projection.title==='事件名称未收录'))return null;
 return event.choices.map((choice,index)=>{
  if(!choice||(!display&&!positive&&!choice.outcomes?.length))return null;
  const row=display?.choices[index]??choice,label=projection?.choices?.[index];
  const positivePractice=positiveEventRows(event,index);
  const positiveSummary=hasDisplayPositiveSummary(display,row,positivePractice);
  return {label:label&&label!=='选项名称未收录'?label:
   eventPreviewLabel(row.label,'选项 '+(index+1)),
   lines:[...eventPreviewLines(row,{outcomeLabels:projection?.outcomes?.[index],
    nativeOutcomeKind:choice.outcome_kind,nativeRateModel:choice.rate_model,positivePractice}),
    ...(positiveSummary?[]:positiveEventPreview(event,index,choice,positivePractice))]};
 });
}
function automaticQueuedPreview(event,display,projection){
 if(display?.automatic!==true)return '';
 return display.choices.map((row,index)=>{
  const positivePractice=positiveEventRows(event,index);
  const positiveSummary=hasDisplayPositiveSummary(display,row,positivePractice);
  const lines=eventPreviewLines(row,{outcomeLabels:projection?.outcomes?.[index],
   nativeOutcomeKind:projection?.resultPreview?'random':undefined,positivePractice,
   inferUniform:event.random_event_id!=='chrono_training_practice_0'});
  const label=display.choices.length>1?eventPreviewLabel(row.label,'候选 '+(index+1)):'';
  const opportunities=positiveSummary?[]:positiveEventPreview(event,index,row,positivePractice);
  return [...(lines.length?[label,...lines]:[]),...opportunities].filter(Boolean).join('\n');
 }).filter(Boolean).join('\n');
}

function eventButtons(event,identity,projection,previews){
 if(!event)return '';
 if(event.automatic===true)return Array.isArray(event.choices)&&event.choices.length===0?`<button onclick="post('/api/resolve-event',{},'',${identity})" ${busy||watching||planUncertain?'disabled':''}>继续</button>`:'<span>自动事件状态未知，请核对状态。</span>';
 if(!Array.isArray(event.choices)||!event.choices.length||event.choices.some(c=>!c||typeof c!=='object'||Array.isArray(c)||typeof c.label!=='string'))return '<span>事件选项未知，请核对状态。</span>';
 return event.choices.map((c,i)=>{
  const preview=previews?.[i];
  const label=preview?escapeRaw(preview.label):projection?escapeRaw(projection.choices[i]??'选项名称未收录'):
   esc(event.title==='塔可外出第3次'&&c.label==='上'?'恢复体力：体力+80、心情+1、次回合得意率+30，羁绊来源有差异':
    event.title==='塔可外出第3次'&&c.label==='下'?'提升属性：心情+1、五项属性+10、技能点+13、次回合得意率+30、羁绊+5':c.label);
  const effect=preview||projection?.hideChoiceEffects?'':eventEffects(c.effect);
  const lines=preview?preview.lines.map(escapeRaw):effect?[esc(effect)]:[];
  const effects=lines.map(line=>'<br><span class="sub">'+line+'</span>').join('');
  return `<button onclick="post('/api/event',{choice:${i}},'',${identity})" ${busy||watching||planUncertain?'disabled':''}>${label}${effects}</button>`;
 }).join('')
}
function eventEffects(e){e=e||{};const out=[];if(Array.isArray(e.stats)) e.stats.forEach((v,i)=>{if(v)out.push(names[i]+(v>0?'+':'')+v)});for(const [key,label] of [['hp','体力'],['max_hp','体力上限'],['mood','心情'],['pt','技能点'],['bond','塔可羁绊'],['card_bond','卡片羁绊'],['pioneer','开拓点'],['boost','次回合得意率'],['guests','嘉宾'],['unique_gain','固有技能等级变化']]) if(e[key])out.push(label+(e[key]>0?'+':'')+e[key]);if(e.clear_known_bad)out.push('解除已收录负面状态：练习下手、容易发胖、有点熬夜');if(e.hint)out.push(hintName(e.hint[0])+'提示+'+e.hint[1]);if(e.condition)out.push('状态：'+conditionName(e.condition));if(e.random_condition)out.push('随机状态：'+randomConditionText(e.random_condition)+'（由系统处理）');if(e.random_stats)out.push('随机属性'+e.random_stats.count+'项，各+'+e.random_stats.value+'（由系统处理）');return out.join(' · ')}

const mixedPoolSchedulingNote='练习房在符合条件且候选池非空的回合抽一次，整池命中率为 40%。命中后从合格条目中等概率抽一条。单条发生概率取决于候选池，连锁后续和事件结果各按自身规则处理。台服实际概率待核。';
// This is the exact suffix emitted by legacy_dispatch.PRE_ACTION_NOTE.
const legacyMixedPoolSuffix=' 行动前发生为日服社区参考；40%和池内等权为练习假设，固定事件及合宿例外不完整，无人岛台服适用未知。';

function eventUncertainty(event,projection,showMixedPool=false,display){
 if(!event)return '';
 if(projection?.uncertainty)return projection.uncertainty;
 const notes=[];
 if(!projection?.legacy&&typeof event.note==='string'&&event.note){
  const note=showMixedPool&&projection?.actor&&event.note.endsWith(legacyMixedPoolSuffix)?
   event.note.slice(0,-legacyMixedPoolSuffix.length)+' 固定事件及合宿例外不完整。':event.note;
  if(note)notes.push(note.replace(/unknown/g,'未知'));
 }
 for(const [i,c] of (Array.isArray(event.choices)?event.choices:[]).entries()){
  if(!c||typeof c!=='object'||!Array.isArray(c.outcomes)||!c.outcomes.length)continue;
  const rated=c.outcomes.every(o=>o&&typeof o==='object'&&typeof o.probability==='number');
  const supportStat=c.outcome_kind==='random'&&c.rate_model==='support_stat';
  const estimates=supportStat?supportStatPreviewRates(display?.choices?.[i],c.outcomes.length):null;
  const heading=estimates?'本地练习估计，台服实际概率未知':
   supportStat&&!rated?'属性对应的本地练习估计比例未知':
   c.outcome_kind==='random'?(rated?'系统按大约概率结算':'这项还没有查到大约概率'):'来源或条件存在分歧';
  notes.push((projection?projection.choices[i]:(c.label||'事件'))+'：'+heading+'；'+c.outcomes.map((o,j)=>{
   if(!o||typeof o!=='object')return '效果未知';const rate=estimates?eventPreviewRate(estimates[j]):percentText(o.probability);
   const label=projection?.legacy?(projection.outcomes[i]?.[j]??'结果名称未收录'):(o.label||eventEffects(o.effect)||'效果未知');
   return rate?rate+'：'+label:label;
  }).join('；'));
 }
 if(projection?.legacy&&event.automatic===true&&projection.automaticLabels?.length)notes.push('系统自动结果（不可选择）：'+projection.automaticLabels.map((label,i)=>label+(projection.outcomes[i]?.length?'；'+projection.outcomes[i].join('；'):'')).join('；'));
 if(Array.isArray(event.candidates)&&event.candidates.length)notes.push('可能的结局奖励（互斥，具体取决于所选规则及评价）：'+event.candidates.map(c=>!c||typeof c!=='object'?'候选效果未知':'五项属性各+'+(Array.isArray(c.stats)&&c.stats.every(v=>v===c.stats[0])?c.stats[0]:'未知')+'，技能点+'+(c.skill_points??'未知')+(Array.isArray(c.hint)?'，'+hintName(c.hint[0])+'提示+'+c.hint[1]:'')).join('；'));
 return notes.length?notes.join('。'):'暂无进一步说明；效果和概率仅供练习参考。';
}

function cardEffectExplanationText(event,projection,sourceDetails,sampleRaw){
 if(!event||!Object.hasOwn(event,'card_effect_explanation'))return '';
 const x=event.card_effect_explanation,unknown='卡事件数值依据：未知，无法解释；不视为基础值或零加成。';
 const obj=v=>v&&typeof v==='object'&&!Array.isArray(v);
 const text=v=>typeof v==='string'&&v.length>0&&v.length<=2000&&!/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff<>]/u.test(v);
 const index=v=>Number.isSafeInteger(v)&&v>=0;
 const number=v=>typeof v==='number'&&Number.isFinite(v);
 const unknownName='名称未收录';
 const labels=Array.isArray(x?.samples)&&x.samples.length<=32?x.samples.map(sample=>{
  const label=projection?.legacy&&text(sample?.label)?legacySampleLabel(sample,projection):unknownName;
  if(label===unknownName&&typeof sample?.label==='string')sampleRaw?.push(sample.label);
  return label;
 }):[];
 if(!obj(x)||x.schema!=='card-effect-explanation/v1'||!['known','unknown'].includes(x.status)||x.actual_delta!=='journal_before_after_only'||!text(x.card_id)||!text(x.instance_id)||!Number.isSafeInteger(x.level)||x.level<1||x.level>50||!isEventSourceText(x.source)||!Array.isArray(x.samples)||x.samples.length>32)return unknown;
 if(x.status==='unknown')return unknown;
 const fields={hp:'体力',pt:'技能点',max_hp:'体力上限',mood:'心情',bond:'塔可羁绊',card_bond:'卡片羁绊',boost:'次回合得意率',pioneer:'开拓点',stats:'属性'};
 const units={hp:'hp_point',pt:'skill_point',max_hp:'hp_cap_point',mood:'mood_step',bond:'bond_point',card_bond:'bond_point',boost:'specialty_percentage_point',pioneer:'pioneer_point',stats:'stat_gain_before_add_stats'};
 const rounding={already_effective_no_rescale:'已加成值，不再乘算',identity_not_bonus_target:'非加成对象，原值保留',floor_each_positive_component:'逐分量精确乘算后向下取整',unknown_bonus:'加成未知，候选值未知'};
 const lines=['卡事件数值依据（服务端固定练习资料，台服未验证）',x.card_id+' / '+x.instance_id+' / Lv'+x.level,'以下均为结算前候选值；属性增量尚未经过当前状态的换算，体力、属性、羁绊等上限可能改变实际增量。实际变化见记录的前后帧。'];
 if(!x.samples.length)return unknown;
 for(const [i,sample] of x.samples.entries()){
  if(!obj(sample)||!index(sample.choice_index)||!(sample.outcome_index===null||index(sample.outcome_index))||!['base','effective'].includes(sample.value_basis)||!Array.isArray(sample.amounts)||!sample.amounts.length||sample.amounts.length>32)return unknown;
  if(!index(sample.raw_index)||!text(sample.label))return unknown+' 样本'+unknownName+'。';
  lines.push('选项 '+(sample.choice_index+1)+(sample.outcome_index===null?'':' / 系统结果 '+(sample.outcome_index+1)+'（不可由玩家指定）')+'：'+labels[i]+'；'+(sample.value_basis==='base'?'基础值':'已加成有效值'));
  for(const a of sample.amounts){
   if(!obj(a)||!Object.hasOwn(fields,a.field)||a.unit!==units[a.field]||!Number.isSafeInteger(a.source_value)||!(a.resolved_value===null||Number.isSafeInteger(a.resolved_value))||!Object.hasOwn(rounding,a.rounding)||!(a.bonus_field===null||['event_heal','event_effect'].includes(a.bonus_field))||!(a.bonus_percent===null||(number(a.bonus_percent)&&a.bonus_percent>=0))||!(a.field==='stats'?index(a.component)&&a.component<5:a.component===null))return unknown;
   const label=a.field==='stats'?['速度','耐力','力量','意志','智力'][a.component]:fields[a.field];
   const contribution=a.bonus_field===null?'不适用':a.bonus_percent===null?'未知':String(a.bonus_percent)+'%';
   lines.push(label+'：原值 '+a.source_value+'；卡自身贡献 '+contribution+'；'+rounding[a.rounding]+'；候选值 '+(a.resolved_value===null?'未知':a.resolved_value));
  }
 }
 sourceDetails?.push(['卡事件资料原文',[x.source]]);
 lines.push('资料：见原文');
 return lines.join('\n');
}

function projectFanLetterEvent(game){
 const event=game.event;
 if(!event||typeof event!=='object'||Array.isArray(event)||
    event.kind!=='fan_letter_practice'||event.random_event_id!=='fan_letter_practice_v1'||
    event.title!=='ファンレター / 粉丝来信'||event._classified!==true||
    event.automatic!==true||event.classification!=='automatic'||
    !Array.isArray(event.choices)||event.choices.length!==0||
    game.turn_in_progress!==false||!Number.isSafeInteger(event.occurrence_turn)||
    event.occurrence_turn<1||event.occurrence_turn>72||event.occurrence_turn!==game.turn||
    event.probability!==null||event.schedule_simulated_probability!==0.04||
    !isEventSourceText(event.source)||!isEventSourceText(event.note))return null;
 return {title:'粉丝来信',choices:[],raw:[JSON.stringify(event,null,2)],
  note:'回合开始独立触发的 4% 是练习假设，台服官方触发率未知。'};
}

function projectPostActionPracticeEvent(game){
 const {event,turn}=game;
 if(!event||event._classified!==true||game.turn_in_progress!==true||game.camp_training!==false||
    !Number.isSafeInteger(turn)||turn<1||turn>72)return null;
 let expected,title,choices,note,resultPreview,originalCondition,positivePractice=false;
 if(event.title==='抓娃娃'&&turn>=25){
  // The native automatic view has no event ID and no original choice label.
  expected={
   title:'抓娃娃',choices:[],automatic:true,_classified:true,classification:'automatic',
   source:'https://uma-reference.b-cdn.net/guide/percentages-of-events | https://gamewith.jp/uma-musume/article/show/259145',
   note:'约25%为社区近似；固定抓到3个、每局一次及与其他事件共存均为练习假设，无人岛台服未验证。',
   automatic_effect:{hp:10,mood:1,hint:['直线回复',1]},
   automatic_effect_note:'自动结算前的选定候选效果字段，不可由玩家选择；并非实际变化，'+
    '体力、属性、羁绊等可能受上限或当前状态影响。来源选定与未验证信息见事件说明。',
  };
  title='抓娃娃';
  choices=[];
  note='约 25% 是普通外出后触发的社区练习近似，台服真实触发率未知。';
 }else if(event.kind==='chrono_training_practice'&&
          ['chrono_training_practice_0','chrono_training_practice_1'].includes(event.random_event_id)){
  const action=event.training_action;
  if(!Number.isSafeInteger(action)||action<0||action>4)return null;
  const first=event.random_event_id==='chrono_training_practice_0';
  // The native automatic view omits the result branches and has no direct-effect field.
  expected={
   title:first?'七つの塚を経て、繋がる':'逃せない歴史のひと欠片',choices:[],
   source:'https://wikiwiki.jp/vip_umamusu/クロノジェネシス【陸離の編纂者】',
   category:'独立训练后练习事件',
   note:'触发时点是练习假设；非合宿、非URA且无待处理事件的一次训练后按优先级每局一次。'+
    '分支概率未知，本次为练习假设，不是实测概率。无人岛台服未实测。',
   probability:null,kind:'chrono_training_practice',
   random_event_id:first?'chrono_training_practice_0':'chrono_training_practice_1',
   occurrence_turn:turn,training_action:action,
   automatic:true,_classified:true,classification:'automatic',
  };
  title=first?'走过七座古冢，连起往昔':'不容错过的历史片段';
  choices=[];
  note='符合条件的普通训练后按顺序排入，每条每局最多一次。点击「继续」后由系统结算。'+
   (first?'':'两种结果在本地练习中等概率抽取。')+
   '台服实际触发与分支概率未知，实际增量以结算为准，可能受上限影响。';
  resultPreview=first?
   '共同效果：心情 +2 档、五维各 +5、技能点 +30。可能额外获得'+eventPreviewCondition('切れ者')+'。':
   '共同效果：体力 +15、'+names[3]+' −5。再随机结算一项：心情 −1 档，或获得'+conditionName('なまけ癖')+'。';
  if(first)originalCondition='切れ者';
  if(first&&Object.hasOwn(event,'positive_condition_practice')){
   expected.positive_condition_practice=[{choice_index:0,condition:'切れ者',probability:0.1,
    probability_basis:'user_positive_condition_practice',real_probability:null}];
   expected.automatic_effect={mood:2,stats:[5,5,5,5,5],pt:30};
   expected.automatic_effect_note='各结果共有的候选效果；状态按独立列出的练习概率结算。';
   expected.note+=' 本地练习：选定含正面状态的选项后，指定状态有10%机会；其他效果按其原规则结算。台服实际概率未知。 聪明伶俐（天赋异禀）是同一状态。';
   resultPreview='共同效果：'+eventPreviewEffect(expected.automatic_effect)+'。本地练习有 10% 机会获得'+eventPreviewCondition('切れ者')+'。';
   positivePractice=true;
  }
 }else if(event.kind==='chrono_training_practice'&&event.random_event_id==='chrono_training_practice_2'){
  const action=event.training_action;
  if(!Number.isSafeInteger(action)||action<0||action>4)return null;
  const stats=[0,0,0,0,0];
  stats[action]=5;
  expected={
   title:'追加の自主トレ',choices:[
    {label:'クロノの心意気を買うよ！頑張れ！',effect:{hp:-5,stats}},
    {label:'切り上げ時って判断は間違ってないよ',effect:{hp:5}},
   ],
   source:'https://uma-reference.b-cdn.net/guide/percentages-of-events | https://gamewith.jp/uma-musume/article/show/502583',
   category:'独立训练后练习事件',
   note:'成功普通训练后约6%为Global社区练习近似，分母为符合当前练习范围的成功训练；'+
    '样本和台服适用性未知，非台服真值。非合宿、非URA及与其他事件共存'+
    '为未证实的练习假设。负面状态清除范围及无人岛NPC羁绊未知，暂不计入。',
   probability:null,schedule_simulated_probability:0.06,schedule_status:'global_community_practice_approximation',
   kind:'chrono_training_practice',random_event_id:'chrono_training_practice_2',occurrence_turn:turn,
   training_action:action,repeatable_instance_version:1,
   automatic:false,_classified:true,classification:'player_choice',
  };
  title='追加自主训练';
  choices=['我赞赏创世这份干劲！加油！','你决定到此为止没有错'];
  note='约 6% 是成功普通训练后触发的社区练习近似，台服真实触发率未知。';
 }else return null;
 try{
  if(presentationWire(event)!==presentationWire(expected))return null;
 }catch(_){return null}
 const raw=[JSON.stringify(event,null,2)];
 if(originalCondition)raw.push('状态原文：'+originalCondition);
 return {title,choices,note,raw,...(resultPreview?{resultPreview,positivePractice}:{})};
}

function projectOptionalG1Event(game){
 const {event,turn}=game;
 if(!event||event.kind!=='chrono_optional_g1_choice'||game.turn_in_progress!==true||
    game.goal!==null||game.ura_stage!==null||game.done!==false||game.final_shop!==false||
    !Number.isSafeInteger(turn)||turn<1||turn>72||event.race_turn!==turn||
    typeof event.race_id!=='string'||!(/^[a-z][a-z0-9_]*$/).test(event.race_id)||
    !Array.isArray(game.race_results))return null;
 const top3=Object.hasOwn(event,'choice_rule')||Object.hasOwn(event,'race_rank');
 const rank=top3?event.race_rank:1,rule='user-assumed-optional-g1-top3/v1';
 if(top3&&(event.choice_rule!==rule||!Number.isSafeInteger(rank)||rank<1))return null;
 const matches=game.race_results.filter(row=>row?.turn===turn&&row.race_id===event.race_id);
 if(matches.length!==1||matches[0].choice_status!=='pending'||matches[0].rank!==rank||
    matches[0].key!==null||matches[0].participated!==true)return null;
 const hps=top3?(rank<=3?[-5,-20]:[-10,-30]):[-5,-10,-20,-30];
 const storedAwards=rank===1?'共同比赛奖励已入账。':'非首名的比赛奖励与粉丝仍未知。';
 const expected={
  title:rank===1?'レース勝利！(1着)':'G1レース後の選択',
  kind:'chrono_optional_g1_choice',race_turn:turn,race_id:event.race_id,
  category:'比赛后事件',source:'https://gamewith.jp/uma-musume/article/show/502422',
  note:top3?storedAwards+'下选项根据本场练习结算名次分档。分档和候选值按用户指定。组内等概率仅为本地练习假设，真实概率未知。提示是否获得及提示池未知，未发放；台服未核实。':
   '共同奖励已结算；下选项体力按四种结果等概率练习假设，真实概率未知。两项提示是否获得及提示池未知，未发放；台服未核实。',
  choices:[
   {label:'うん、着実に刻まれたよ',effect:{hp:-15}},
   {label:'まだまだ、もっと積み重ねていこう！',effect:{},outcome_kind:'random',
    outcomes:hps.map(hp=>({label:'体力'+hp,effect:{hp}}))},
  ],
  automatic:false,_classified:true,classification:'player_choice',
 };
 if(top3)Object.assign(expected,{race_rank:rank,choice_rule:rule});
 try{
  if(presentationWire(event)!==presentationWire(expected))return null;
 }catch(_){return null}
 const band=rank<=3?'前三':'第 4 名及以后';
 const awards=rank===1?'练习房的共同比赛奖励已计入。':'非首名的比赛奖励与粉丝仍未知。';
 return {title:'G1 赛后选择',choices:['稳妥选择（体力减少 15）','挑战选择（体力随机减少）'],
  note:top3?'本场练习结算名次第 '+rank+' 名（'+band+'）。'+awards+
   '本次选择只处理赛后效果。提示是否获得及提示池未知，未发放。台服未核实。':
   '练习房的共同比赛奖励已计入，本次选择只处理赛后效果。提示是否获得及提示池未知，未发放。台服未核实。',
  uncertainty:top3?'挑战项的体力减少候选为 '+hps.map(hp=>-hp).join('、')+
   '，由系统抽取，不可选择。分档和候选值按用户指定。组内等概率仅为本地练习假设，真实概率未知。':
   '挑战项的体力减少候选为 5、10、20、30，由系统抽取，不可选择。各结果等概率仅为练习假设，真实概率未知。',
  hideChoiceEffects:true,raw:[JSON.stringify(event,null,2)]};
}

const readEventDisplaySnapshots=new WeakMap();
function readEventDisplayAfterAction(data){
 if(typeof state==='undefined'||state!==data||typeof request!=='function'||!busy||
    typeof pageClosed==='undefined'||pageClosed||typeof pageGeneration==='undefined'||
    (typeof pendingOperation==='function'&&pendingOperation())||
    !data.game.event||Object.hasOwn(data.game,'event_display')||readEventDisplaySnapshots.has(data)||
    typeof data.game_id!=='string'||!Number.isSafeInteger(data.state_revision))return;
 readEventDisplaySnapshots.set(data,null);
 const generation=pageGeneration;
 void request('/api/state').then(fresh=>{
  if(pageClosed||pageGeneration!==generation||state!==data||fresh?.game_id!==data.game_id||
     (typeof pendingOperation==='function'&&pendingOperation())||
     fresh.state_revision!==data.state_revision||!queuedEventDisplay(fresh.game))return;
  const {event_display,...nativeGame}=fresh.game;
  if(!samePreviewEffect(data.game,nativeGame))return;
  readEventDisplaySnapshots.set(data,event_display);
  renderEventPanel(data);
 }).catch(()=>{});
}

function renderEventPanel(data) {
 const g=data.game;
 const readDisplay=readEventDisplaySnapshots.get(data);
 const display=queuedEventDisplay(readDisplay?{event:g.event,event_display:readDisplay}:g);
 const optionalG1=g.event?.kind==='chrono_optional_g1_choice'||['レース勝利！(1着)','G1レース後の選択'].includes(g.event?.title);
 const projection=optionalG1?(projectOptionalG1Event(g)||{...legacyUnknown(g.event),
  uncertainty:'赛后选项效果和概率未核实。请查看事件原文。',hideChoiceEffects:true}):
  projectStoryEvent(g.event)||projectFanLetterEvent(g)||projectPostActionPracticeEvent(g)||legacyProjectionFor(data);
 const knownProjection=projection?.title&&projection.title!=='事件名称未收录'?projection:null;
 const title=knownProjection?.title??display?.title??projection?.title;
 const buttonPreviews=eventButtonPreviews(g.event,display,projection);
 const queuedPreview=automaticQueuedPreview(g.event,display,projection);
 const directPreview=eventAutomaticEffectText(g.event,projection);
 const positiveAuto=g.event?.automatic===true&&Array.isArray(g.event.positive_condition_practice);
 const automaticFallback=positiveAuto?[directPreview,...positiveEventPreview(g.event,0)].filter(Boolean).join('\n'):directPreview;
 const preview=projection?.positivePractice?projection.resultPreview:
  positiveAuto||g.event?.random_event_id==='chrono_training_practice_0'||g.event?.random_event_id==='chrono_training_practice_1'?
  queuedPreview||projection?.resultPreview||automaticFallback:directPreview||projection?.resultPreview||queuedPreview;
 const showMixedPool=projection?.mixedPool===true&&g.turn_in_progress===false&&
  Number.isSafeInteger(g.turn)&&g.turn>=2&&g.turn<=72&&g.event?.pre_action_turn===g.turn;
 el('eventPanel').classList.toggle('hidden',!g.event);
 el('eventTitle').textContent=g.event?(title??displayText(g.event.title)):'';
 const note=projection?.note??(display?
  (display.automatic?'点击「继续」后由系统结算。':'')+'以下为本地练习预览，实际变化以结算为准。':
  (projection?.actor?'整理显示标签。':'')+'事件效果和概率仅供练习参考；具体分歧见“效果待确认”。');
 el('eventNote').textContent=g.event?[note,showMixedPool?mixedPoolSchedulingNote:'',
  !projection?.positivePractice&&isEventSourceText(display?.note)?display.note:''].filter(Boolean).join(''):'';
 el('eventUncertainty').textContent=displayText(eventUncertainty(g.event,projection,showMixedPool,display));
 const source=el('eventSource'),knownSource=isEventSourceText(g.event?.source),sourceDetails=[],sampleRaw=[];
 source.textContent=g.event&&!knownSource?'资料：未知':'';
 if(knownSource)appendEventSourceDetails(source,'资料原文',[g.event.source]);
 el('eventReference').textContent=[preview,eventReferenceText(g.event,sourceDetails),cardEffectExplanationText(g.event,projection,sourceDetails,sampleRaw)].filter(Boolean).join('\n');
 if(sampleRaw.length)appendEventSourceDetails(el('eventUncertainty'),'卡事件样本名称原文',sampleRaw);
 for(const [title,sources] of sourceDetails)appendEventSourceDetails(source,title,sources);
 if(g.event){const effects=[g.event.automatic_effect,...(Array.isArray(g.event.candidates)?g.event.candidates.map(candidate=>({hint:candidate?.hint})):[]),...(Array.isArray(g.event.choices)?g.event.choices.flatMap(c=>[c?.effect,...(Array.isArray(c?.outcomes)?c.outcomes.map(o=>o?.effect):[])]):[])];const raw=[];for(const effect of effects){if(!effect||typeof effect!=='object')continue;for(const k of ['condition','random_condition']){const value=effect[k],name=k==='random_condition'&&value&&typeof value==='object'&&!Array.isArray(value)?value.name:value;if(typeof name==='string'&&!Object.hasOwn(conditionLabels,name))raw.push(name)}if(Array.isArray(effect.hint)&&typeof effect.hint[0]==='string'&&skillSourceProjection(effect.hint[0]).status!=='known')raw.push(effect.hint[0])}if(raw.length){const details=document.createElement('details'),summary=document.createElement('summary'),text=document.createElement('span');summary.textContent='未收录名称原文';text.setAttribute('data-exact-raw','');text.textContent=raw.join('、');details.appendChild(summary);details.appendChild(text);el('eventReference').appendChild(details)}}
 if(projection&&projection.raw.length){const details=document.createElement('details'),summary=document.createElement('summary'),text=document.createElement('span');summary.textContent='事件原文';text.setAttribute('data-exact-raw','');text.textContent=projection.raw.join('\n');details.appendChild(summary);details.appendChild(text);el('eventReference').appendChild(details)}
 el('eventChoices').innerHTML=eventButtons(g.event,escapeRaw(JSON.stringify({game_id:data.game_id,state_revision:data.state_revision})),projection,buttonPreviews);
 if(typeof renderEventAdvisor==='function')renderEventAdvisor(data);
 if(!display)readEventDisplayAfterAction(data);
}
