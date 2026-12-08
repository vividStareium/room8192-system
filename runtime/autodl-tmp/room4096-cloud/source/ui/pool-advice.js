// The pool experiment has its own rule policy. Prefilling the dialog is local only.
function lockedTrialSlots(slots,pool){
 return !!pool&&validDeckSlots(slots,pool)&&slots.some(c=>c.card_id==='tucker-bryne-instinct'&&c.level===50);
}
function initDeckTrial(draft){
 const section=el('deckTrial'),view=el('deckTrialResult');
 section.open=false;view.replaceChildren();
 let read=false;
 section.ontoggle=async()=>{
  if(!section.open||read||deckDraft!==draft)return;
  read=true;view.textContent='正在读取独立配卡试验报告…';
  try{
   const res=await fetch('/api/jc-deck-trial',{cache:'no-store',signal:AbortSignal.timeout(30000),headers:{'X-Room-Token':token}});
   const a=await res.json();
   if(deckDraft!==draft||!el('deckPicker').open)return;
   view.replaceChildren();
   if(!res.ok||a.status!=='ready'){
    view.textContent=a.reason||'配卡报告尚未就绪，可以继续手动选卡。';return;
   }
   if(a.schema!=='jc-deck-pool-trial/tucker-v3'||a.universe_size!==252||a.locked_card?.card_id!=='tucker-bryne-instinct'||
      a.locked_card.level!==50||![a.deck,a.recommended_deck,a.reference_deck,...(a.top3||[]).map(r=>r.deck)].every(d=>lockedTrialSlots(d,draft.pool))||
      a.metric!=='mean_raw_seconds'||a.races_per_horse!==36||
      !Number.isFinite(a.delta_seconds)||!Number.isFinite(a.reference_mean_seconds)||!Number.isFinite(a.candidate_mean_seconds))
    throw Error('配卡试验回执无法核对。');
   const slots=a.deck.map(({card_id,level})=>({card_id,level}));
   const describe=c=>{const card=draft.pool?.get(c.card_id);return (card?slotChoice(card):c.card_id)+' Lv'+c.level};
   adviceLine(view,'独立养法：'+a.policy+'。主日本杯教练仅支持原指定六卡。');
   adviceLine(view,'保留塔可的 '+a.universe_size+' 套中，已有 '+a.measured_combinations+' 套实测。锁卡条件在原数据收集后追加；原宽域 '+
    a.historical_universe_size+' 套、实测 '+a.historical_measured_combinations+' 套，仅作历史记录。');
   adviceLine(view,a.confirmation_reused?'受限候选赛选出的挑战组与原封存者相同，沿用原 '+a.validation_n+' 对独立复核回执。':
    '独立留出 '+a.validation_n+' 个育成源局。');
   if(a.stages){
    const info=document.createElement('details');adviceLine(info,'筛选与复核范围','summary');
    for(const [key,title] of [['fit','组合模型拟合'],['tournament','入围候选赛'],['confirmation','封存后配对复核']]){
     const stage=a.stages[key];if(!stage)continue;
     const n=Array.isArray(stage.decks)?stage.decks.length:stage.decks;
     const roots=Array.isArray(stage.source_seeds)?stage.source_seeds.length:stage.source_seeds;
     const method={'skill_budget.skill_advice':'按已知评价预算购技','jc_shop.neutral_shop_advice':'用 36 场实测比较中立购物候选'}[stage.shop]||stage.shop;
     adviceLine(info,title+' · '+n+' 套 · '+roots+' 个源局'+(method?' · '+method:''));
    }
    view.append(info);
   }
   if(Number.isInteger(a.reference_tournament_rank)&&Number.isInteger(a.candidate_tournament_rank))
    adviceLine(view,'候选赛同场排名：原组第 '+a.reference_tournament_rank+'，入围挑战组第 '+a.candidate_tournament_rank+'。');
   adviceLine(view,'独立留出均值：原组 '+a.reference_mean_seconds.toFixed(3)+' 秒，入围挑战组 '+a.candidate_mean_seconds.toFixed(3)+
    ' 秒；候选减原组 '+a.delta_seconds.toFixed(3)+' 秒（负值更快）。');
   if(Array.isArray(a.ci95_seconds)&&a.ci95_seconds.length===2&&a.ci95_seconds.every(Number.isFinite))
    adviceLine(view,'配对差的 95% 区间 '+a.ci95_seconds.map(n=>n.toFixed(3)).join(' 至 ')+' 秒。');
   const supported=a.recommendation==='swap'&&a.delta_seconds<0&&Array.isArray(a.ci95_seconds)&&
    a.ci95_seconds.length===2&&a.ci95_seconds.every(Number.isFinite)&&a.ci95_seconds[1]<0;
   const crosses=a.ci95_seconds?.[0]<=0&&a.ci95_seconds?.[1]>=0;
   const conclusion=supported?'该入围挑战组在本次独立对照中更快。':
    (a.delta_seconds>0?'入围挑战组的留出均值更慢。':'')+
    (crosses?'配对区间包含零，尚未证实优于原组。':'')+'保留原组，挑战组可供试用。';
   adviceLine(view,conclusion);
   adviceLine(view,'入围挑战组（候选赛非原组中样本最快，复核前封存）：'+slots.map(describe).join(' / '));
   const removed=draft.preset.filter(c=>!slots.some(s=>s.card_id===c.card_id&&s.level===c.level));
   const added=slots.filter(c=>!draft.preset.some(s=>s.card_id===c.card_id&&s.level===c.level));
   if(added.length)adviceLine(view,'换出 '+removed.map(describe).join('、')+'；换入 '+added.map(describe).join('、')+'。');
   function prefill(id,title,selection,parent=view){
    const fill=adviceLine(parent,title,'button');fill.type='button';fill.id=id;
    fill.onclick=()=>{
     if(deckDraft!==draft||!el('deckPicker').open||draft.sending||!lockedTrialSlots(selection,draft.pool))return;
     draft.slots=selection.map(c=>({...c}));renderDeckSlots(draft);
     el('deckMessage').textContent='已填入六槽。请核对卡片与等级，再决定是否开局。';
    };
   }
   prefill('deckApplyTrial',supported?'预填试验推荐六卡':'预填入围挑战组供试用',slots);
   prefill('deckFillOriginal','预填原组六卡',draft.preset);
   if(a.top3?.length){
    const ranking=document.createElement('details');adviceLine(ranking,'候选赛实测前三（独立复核前）','summary');
    a.top3.slice(0,3).forEach((row,i)=>{
     if(!lockedTrialSlots(row.deck,draft.pool)||!Number.isFinite(row.mean_raw_seconds))return;
     adviceLine(ranking,'第 '+(i+1)+' · '+row.mean_raw_seconds.toFixed(3)+' 秒 · '+row.deck.map(describe).join(' / '));
     prefill('deckRank'+(i+1),'预填第 '+(i+1)+' 组',row.deck,ranking);
    });
    view.append(ranking);
   }
   const limits=document.createElement('details');adviceLine(limits,'试验范围与限制','summary');
   for(const note of a.limitations||[])if(typeof note==='string')adviceLine(limits,note);
   view.append(limits);
  }catch(e){if(deckDraft===draft)view.textContent=e.message}
 };
}

let poolRuleResult=null;
function poolSnapshot(data){
 return {game_id:data.game_id,state_revision:data.state_revision,draft:data.game.planning?draft.map(c=>({type:c.type,branch:c.branch})):[]};
}
function renderPoolAdvice(data){
 const section=el('poolAdvice');if(!section)return;
 const visible=data.tucker_trial_room===true&&!coachAutomatic(data)&&!data.game.done;
 section.classList.toggle('hidden',!visible);
 if(!visible){poolRuleResult=null;return}
 const button=el('poolAdviceRead'),view=el('poolAdviceResult');
 const key=JSON.stringify(poolSnapshot(data));
 if(data.state_revision<advisorSeenRevision||poolRuleResult?.key!==key){
  poolRuleResult=null;view.textContent='';
 }
 button.disabled=busy||watching||data.state_revision<advisorSeenRevision||!!poolRuleResult?.pending;
}
async function readPoolAdvice(){
 const data=state;
 if(!data?.tucker_trial_room||el('poolAdviceRead').disabled)return;
 const body=poolSnapshot(data),key=JSON.stringify(body),record={key,pending:true};
 poolRuleResult=record;renderPoolAdvice(data);
 const view=el('poolAdviceResult');view.textContent='正在读取当前规则选择…';
 try{
  const r=await fetch('/api/jc-pool-advice',{cache:'no-store',signal:AbortSignal.timeout(300000),
    headers:{'X-Room-Token':token,'X-Advisor-Snapshot':key}});
  const dto=await r.json();
  if(poolRuleResult!==record||JSON.stringify(poolSnapshot(state))!==key)return;
  if(!r.ok)throw Error(dto.error||'无法读取规则选择。');
  if(dto.game_id!==body.game_id||dto.state_revision!==body.state_revision||JSON.stringify(dto.draft)!==JSON.stringify(body.draft))
   throw Error('局面或草稿已变化。');
  const a=dto.advice;
  if(a.kind==='turn'){
   const name=[...actions,'塔可外出','保健室'][a.choice];
   const race=data.game.optional_races?.find(x=>x.race_id===a.race_id);
   view.textContent='试验规则选择：'+name+(race?' · '+race.name:'')+'。请在行动区手动选择。';
  }else if(a.kind==='event')view.textContent='试验规则选第一项：'+a.label;
  else if(a.kind==='facility')view.textContent='待追加：'+(a.steps.map(s=>s.label).join(' → ')||'无')+'。核对后手动确认。';
  else if(a.kind==='shop_final'){
   view.textContent='中立候选实测选中 '+a.selected+'（36 场平均原始用时 '+a.mean_raw_seconds.toFixed(3)+' 秒）。当前 '+a.points_before+
    ' 点，购后余 '+a.points_after+' 点。按顺序手动购买：'+(a.steps.map(s=>(s.display_name||s.name)+'（'+s.cost+' 点）').join(' → ')||'无需购买')+'。';
   if(a.steps.length){
    const locate=adviceLine(view,'定位第一项购买按钮 · '+(a.steps[0].display_name||a.steps[0].name),'button');
    locate.type='button';locate.onclick=()=>{
     if(poolRuleResult!==record||JSON.stringify(poolSnapshot(state))!==key)return;
     const i=state.game.shop.findIndex(s=>s.name===a.steps[0].name&&!s.learned);
     const target=el('shop').querySelectorAll(':scope > button')[i];
     if(target&&!target.disabled){target.scrollIntoView({block:'center'});target.focus({preventScroll:true})}
    };
   }
   for(const c of a.candidates||[])if(Number.isFinite(c.mean_raw_seconds))adviceLine(view,c.label+' · '+c.mean_raw_seconds.toFixed(3)+' 秒');
  }else if(a.kind==='race_conflict')view.textContent='试验规则采用 GameWith 来源，请手动核对。';
  else view.textContent=a.kind==='automatic_event'?'自动结算事件，请手动继续。':a.reason||'当前无规则选择。';
 }catch(e){if(poolRuleResult===record)view.textContent=e.message}
 finally{if(poolRuleResult===record){record.pending=false;renderPoolAdvice(state)}}
}
