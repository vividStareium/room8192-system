// Skill and evolution panels, score details, and recovery for individual purchases.
// Minimum authoritative Room /api/state contract used for purchase recovery.
// Missing or malformed core state is never evidence, even at a newer revision.
function authoritativeSkillState(s,gameId){
 const obj=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
 const integer=x=>Number.isSafeInteger(x)&&x>=0;
 const nullableObject=x=>x===null||obj(x),nullableString=x=>x===null||typeof x==='string';
 const g=s?.game;
 return obj(s)&&typeof gameId==='string'&&gameId.length>0&&s.game_id===gameId&&integer(s.state_revision)
  &&obj(s.race_simulation)&&nullableObject(s.report)&&nullableString(s.report_job_id)&&nullableString(s.training_job_id)
  &&obj(g)&&integer(g.seed)&&integer(g.turn)&&g.turn>=1&&integer(g.hp)&&integer(g.max_hp)&&integer(g.mood)
  &&Array.isArray(g.stats)&&g.stats.length===5&&g.stats.every(integer)&&Array.isArray(g.caps)&&g.caps.length===5&&g.caps.every(integer)
  &&['done','failed','final_shop','turn_in_progress'].every(k=>typeof g[k]==='boolean')
  &&(g.event===null||obj(g.event))&&Array.isArray(g.legal)&&g.legal.every(integer)
  &&Array.isArray(g.shop)&&g.shop.every(x=>obj(x)&&typeof x.name==='string'&&x.name.length>0&&typeof x.learned==='boolean'&&(x.cost===null||integer(x.cost)))
  &&Array.isArray(g.skills)&&g.skills.every(x=>typeof x==='string'&&x.length>0)&&integer(g.skill_pt);
}
function confirmedSingleSkill(before,after,name){
 const b=before?.game,a=after?.game;
 if(typeof name!=='string'||!authoritativeSkillState(before,before?.game_id)||!authoritativeSkillState(after,before.game_id)||a.seed!==b.seed||after.state_revision!==before.state_revision+1)return false;
 const previous=b.shop.filter(s=>s?.name===name),current=a.shop.filter(s=>s?.name===name);
 if(previous.length!==1||current.length!==1||previous[0].learned!==false||current[0].learned!==true||!Number.isSafeInteger(previous[0].cost)||previous[0].cost<0||b.skill_pt<previous[0].cost||b.skills.includes(name))return false;
 return a.skill_pt===b.skill_pt-previous[0].cost&&JSON.stringify(a.skills)===JSON.stringify([...b.skills,name]);
}
// Room builds game on a detached candidate; successful actions advance revision.
// Compare the complete JSON game recursively, ignoring object key order. Training
// progress/report live at the top level and may change independently.
function sameRevisionGame(a,b){
 if(a===b)return true;
 if(a===null||b===null||typeof a!==typeof b||typeof a!=='object')return false;
 if(Array.isArray(a)||Array.isArray(b))return Array.isArray(a)&&Array.isArray(b)&&a.length===b.length&&a.every((v,i)=>sameRevisionGame(v,b[i]));
 const ak=Object.keys(a).sort(),bk=Object.keys(b).sort();
 return ak.length===bk.length&&ak.every((k,i)=>k===bk[i]&&sameRevisionGame(a[k],b[k]));
}
async function recoverSingleSkillLocked(pending){
 if(pendingEvolution())throw Error('进化结果待核对，技能恢复暂停。');
 const records=singleSkillRecords(),i=records.findIndex(r=>r.room===pending.room&&r.game_id===pending.game_id&&r.purchase_id===pending.purchase_id);
 if(i<0)return null;
 if(!pending.purchase_id||!pending.before)throw Error('旧购买记录缺少标识，保护保留。');
 const status=await request('/api/skill-purchase-status',{purchase_id:pending.purchase_id,game_id:pending.game_id});
 const receipt=status?.skill_purchase;
 if(!receipt||receipt.purchase_id!==pending.purchase_id||receipt.game_id!==pending.game_id)throw Error('购买查询结果未知。');
 if(!receipt||receipt.purchase_id!==pending.purchase_id||receipt.game_id!==pending.game_id||receipt.name!==pending.name||receipt.status!=='committed'||receipt.current_game!==true||!confirmedSingleSkill(pending.before,receipt.result,pending.name))throw Error('购买结果仍未知，保护保留。');
 const fresh=await request('/api/state'),g=fresh?.game,committed=receipt.result;
 if(!authoritativeSkillState(fresh,pending.game_id)||fresh.state_revision<committed.state_revision||g.seed!==committed.game.seed||g.turn<committed.game.turn)throw Error('当前练习局状态无法核对，保护保留。');
 const quoted=g.shop.filter(s=>s.name===pending.name);
 if(quoted.length!==1||quoted[0].learned!==true||!g.skills.includes(pending.name))throw Error('当前技能证据不足，保护保留。');
 if(fresh.state_revision===committed.state_revision&&!sameRevisionGame(g,committed.game))throw Error('同版本练习局状态与回执不一致，保护保留。');
 const saved=singleSkillRecords(),at=saved.findIndex(r=>r.room===pending.room&&r.game_id===pending.game_id&&r.purchase_id===pending.purchase_id);
 if(at<0)throw Error('购买保护记录已变化。');
 saved.splice(at,1);saveSingleSkillRecords(saved);return fresh;
}
let skillRecoveryTimer=null;
function scheduleSingleSkillRecovery(){if(skillRecoveryTimer!==null||!globalThis.window?.setTimeout||pageClosed)return;skillRecoveryTimer=window.setTimeout(()=>{skillRecoveryTimer=null;recoverSingleSkill()},5000)}
async function recoverSingleSkill(){
 if(pendingEvolution())return;
 if(busy||watching||planRecoveryBusy||!state?.game_id)return;
 let records;try{records=singleSkillRecords()}catch(_){return}
 const pending=records.find(r=>r.room===token&&r.game_id===state.game_id&&r.purchase_id);
 if(!pending)return;
 busy=true;lock();try{await roomLock(async()=>{const fresh=await recoverSingleSkillLocked(pending);if(fresh){state=fresh;render(state)}})}catch(e){error('技能购买结果待核对。'+e.message);scheduleSingleSkillRecovery()}finally{busy=false;lock()}
}

function ordinaryScoreOmissions(o,showName=name=>name){
 const result=[],seenChains=new Set(),covered=new Set();
 const details=o.details&&typeof o.details==='object'&&!Array.isArray(o.details)&&Object.keys(o.details).length?o.details:null;
 const labels={unknown_skill:'身份未识别',score_unverified:'评分待核',chain_unverified:'评分待核',chain_conflict:'来源有冲突',unknown_aptitude:'适性未知或冲突',conflicting_aptitude:'适性未知或冲突',inherited_identity_or_score_unknown:'继承技能身份或评分待核',evolution_chain_unknown:'进化链身份或评分待核'};
 if(details){
  for(const [name,d] of Object.entries(details)){
   if(!d||typeof d!=='object')continue;
   covered.add(name);if(Array.isArray(d.members))for(const member of d.members)covered.add(member);
   // The completeness flag covers score_skills inputs, not details appended
   // later by the engine. Trust only this identified detail's valid mapping.
   if(o.raw_members_complete===true&&typeof d.chain==='string'&&d.chain&&typeof d.status==='string'&&d.status!=='unknown_skill'&&Array.isArray(d.raw_members)&&d.raw_members.every(x=>typeof x==='string'))for(const raw of d.raw_members)covered.add(raw);
   if(d.value!==null&&d.value!==undefined){if(Object.hasOwn(o.chain_conflicts||{},name))result.push(showName(name)+'（已计入近似值，来源有冲突）');continue}
   const chain=d.chain;
   if(chain!=null&&seenChains.has(chain))continue;
   if(chain!=null)seenChains.add(chain);
   result.push(showName(name)+'（'+(labels[d.status]||'身份或评分待核')+'）');
  }
 }
 // Old snapshots can have incomplete details. Only suppress a raw alias when
 // its relationship is explicitly known; other leftovers remain uncertain.
 if(!details)for(const name of new Set(o.unknown_skills||[])){result.push(showName(name)+'（身份或评分待核）');covered.add(name)}
 else{const aliases={'超越憧憬（憧れを越えて）':'憧れを超えて'};const extra=[...new Set(o.unknown_skills||[])].filter(name=>!covered.has(name)&&!(Object.hasOwn(aliases,name)&&details[aliases[name]]?.chain!=null&&details[aliases[name]]?.status!=='unknown_skill'));if(extra.length)result.push('旧格式待核（可能与明细重复）：'+extra.map(showName).join('、'))}
 for(const name of Object.keys(o.missing_aptitudes||{}))if(!covered.has(name)){result.push(showName(name)+'（适性未知或冲突）');covered.add(name)}
 for(const name of Object.keys(o.chain_conflicts||{}))if(!covered.has(name)){result.push(showName(name)+'（来源或评分待核）');covered.add(name)}
 return result;
}
function ordinaryScoreConflictDetails(o,g){
 return Object.entries(o.chain_conflicts||{}).map(([name,c])=>{
  const d=o.details?.[name]||{}, e=d.evidence||{};
  const sources=Array.isArray(c?.sources)?c.sources:[];
  const links=sources.filter(s=>{try{const u=new URL(s);return u.protocol==='https:'&&!u.username&&!u.password}catch(_){return false}}).map(s=>'<a href="'+esc(s)+'" target="_blank" rel="noopener noreferrer">'+esc(s)+'</a>').join('、');
  return '<div>'+skillNameHTML(name,g)+'：'+esc(d.status==='approximate'?'近似估计':'来源待核')+'；已计 '+esc(d.value??'未知')+' 分。'+esc(e.model??c?.reason??'来源有分歧')+'；'+esc(e.alternative??'替代模型待核')+'；'+esc(e.dispute??'尚未核实台服实际值')+'。来源：'+(links||'未知')+'</div>';
 }).join('');
}

// Capture typed evolution results when reconnect owns the original-ID query.
// Other business routes retain their existing recovery and presentation.
let evolutionOutcome=null;
const queryOperationResultForSkills=queryOperationResultLocked;
queryOperationResultLocked=async function(){
 const result=await queryOperationResultForSkills();
 if(result?.route==='/api/evolve')evolutionOutcome={game_id:result.fresh.game_id,status:result.status};
 return result;
};

async function acceptEvolution(raw,p,data){
 const r=data?.evolution_action;
 if(!r||r.action_id!==p.action_id||r.game_id!==p.game_id||!['committed','rejected'].includes(r.status)||JSON.stringify(r.payload)!==JSON.stringify(p))throw Error('回执未知或身份不匹配；保护保留。');
 const fresh=await request('/api/state',{});
 if(!fresh?.game_id||!Number.isSafeInteger(fresh.state_revision)||!fresh.game)throw Error('无法核对当前状态。');
 if(localStorage.getItem(evolutionKey)!==raw)throw Error('保护记录已变化。');
 localStorage.removeItem(evolutionKey);if(localStorage.getItem(evolutionKey)!==null)throw Error('无法清除保护记录。');
 state=fresh;render(state);if(r.status==='rejected')error('进化未提交，请核对候选和版本。');
}
async function recoverEvolution(){
 if(busy||watching||planRecoveryBusy)return;busy=true;lock();
 try{await roomLock(async()=>{const raw=localStorage.getItem(evolutionKey);if(raw===null)return;let p;try{p=JSON.parse(raw)}catch(_){throw Error('保护记录损坏。')}if(!p||typeof p.action_id!=='string'||typeof p.game_id!=='string')throw Error('保护记录无效。');const data=await request('/api/evolution-status',{action_id:p.action_id,game_id:p.game_id});await acceptEvolution(raw,p,data)})}catch(e){error('进化结果未知，不会重发。'+e.message)}finally{busy=false;lock()}
}
async function chooseEvolution(index){
 if(busy||watching||planRecoveryBusy||pendingEvolution()||pendingOperation())return;
 const expected=state, row=expected?.game?.evolution?.candidates?.[index];if(!row||row.selectable!==true)return;
 busy=true;error('');lock();try{await roomLock(async()=>{
  assertActionClear();const fresh=await request('/api/state',{});
  if(fresh.game_id!==expected.game_id||fresh.state_revision!==expected.state_revision||fresh.game?.evolution?.revision!==expected.game.evolution.revision||!sameRevisionGame(fresh.game,expected.game)||fresh.game?.evolution?.candidates?.[index]?.target_id!==row.target_id||fresh.game.evolution.candidates[index].selectable!==true)throw Error('状态已变化，请刷新后重新选择。');
  if(!globalThis.crypto?.randomUUID)throw Error('无法生成动作ID。');
  const p={action_id:crypto.randomUUID(),game_id:fresh.game_id,state_revision:fresh.state_revision,evolution_revision:fresh.game.evolution.revision,target_id:row.target_id};
  evolutionOutcome=null;
  const durable=await operationEnabled();
  if(durable){const result=await submitOperationResultLocked('/api/evolve',p,fresh,durable);state=result.fresh;render(state);if(result.status==='rejected')error('进化未提交，请核对候选和版本。');return}
  const raw=JSON.stringify(p);localStorage.setItem(evolutionKey,raw);if(localStorage.getItem(evolutionKey)!==raw)throw Error('无法保存保护记录，未发送。');
  const data=await request('/api/evolve',p);await acceptEvolution(raw,p,data);
 })}catch(e){if(e.operationState){state=e.operationState;render(state)}error((pendingEvolution()||pendingOperation()?'进化结果待核对，不会重发。':'')+e.message)}finally{busy=false;lock()}
}

const evolutionEligibilityLabels={
 eligible:'符合练习条件',
 ineligible:'不符合练习条件',
 unknown:'未知',
 already_evolved:'已进化',
};
const evolutionReasonLabels={
 not_at_stable_final_shop:'尚未进入可选择进化的终局商店阶段',
 revision_unavailable:'当前练习状态版本无法核对',
 rules_ineligible:'当前状态不符合练习进化条件',
 rules_unknown:'现有资料不足，练习进化条件待核',
 rules_already_evolved:'练习记录显示该技能已进化',
 history_unknown:'无法核对完整的练习进化历史',
 distance_identity_conflict:'距离技能身份或进化历史无法核对，中距离和长距离计数均未知',
 original_identity_unresolved:'未能确认唯一的已学原技能，或进化目标身份未核实',
 inherited_identity_unsupported:'已确认原技能来自继承，练习规则尚未支持据此进化',
 scenario_interactions_unknown:'剧本进化与其他进化是否相容仍待核对',
};
const evolutionGapLabels={
 'skills contains non-string identity':'已学技能记录中有项目的身份格式无效',
 'skills missing or malformed':'已学技能记录缺失或格式异常',
 'character identity missing or unrecognized':'练习角色身份缺失或无法识别',
 'scenario identity not established by Practice adapter':'未能从当前练习配置确认无人岛剧本身份',
 'speed display stat missing or invalid':'面板速度数值缺失或无效',
 'stamina display stat missing or invalid':'面板持久力数值缺失或无效',
 'guts display stat missing or invalid':'面板意志力数值缺失或无效',
 'completion condition unavailable or unrecognized':'无法核对终局是否有聪明伶俐状态',
 'all_island_evaluations_great: incomplete or conflicting evaluation history':'评价记录不完整或有冲突，无法确认五次评价是否均为大成功',
 'final_island_evaluation_great: incomplete or conflicting evaluation history':'评价记录不完整或有冲突，无法确认最后一次评价是否为大成功',
 'G1 wins below threshold or record coverage/identity/chronology unknown':'一级赛事练习胜场未能确认达到 4 场，赛事记录范围、身份或顺序也可能待核',
 'scenario_evolutions_used: complete controlled history unavailable or conflicting':'无法核对完整的练习进化历史，已用剧本进化额度未知',
 'scenario_interactions_clear: complete controlled history unavailable or conflicting':'无法核对完整的练习进化历史，剧本进化与其他进化是否相容仍待确认',
 'fans: fans_estimate is not exact':'粉丝数只有练习估计，进化所需的粉丝条件待核',
};
const evolutionLabel=(labels,code,fallback)=>typeof code==='string'&&Object.hasOwn(labels,code)?labels[code]:fallback;

function evolutionGapText(gap){
 if(typeof gap!=='string')return '缺口待核';
 const fixed=evolutionLabel(evolutionGapLabels,gap,null);
 if(fixed!==null)return fixed;
 // The fact producer appends the stored name verbatim, including unknown names.
 if(gap.startsWith('unresolved or conflicting skill identity: '))return '有已学技能的身份无法识别或存在冲突';
 const distance=/^(middle|long)_skill_count: practice count (None|[01]); below 2 remains unknown$/.exec(gap);
 if(distance&&distance[0]===gap){
  const category=distance[1]==='middle'?'中距离':'长距离';
  const count=distance[2]==='None'?'计数未知':`暂计 ${distance[2]} 条，未能确认达到 2 条`;
  return `${category}技能仅按练习收录的技能链计数，${count}`;
 }
 const classification=/^(front|speed)_skill_count: incomplete classification or untrusted identities\/history; count=(None|[012]); below 3 remains unknown$/.exec(gap);
 if(classification&&classification[0]===gap){
  const category=classification[1]==='front'?'前列':'速度类';
  const count=classification[2]==='None'?'计数未知':`暂计 ${classification[2]} 条，未能确认达到 3 条`;
  return `${category}技能的练习分类覆盖有限，或技能身份及历史待核，${count}`;
 }
 return '缺口待核';
}

function evolutionListText(values,describe,empty,unknown){
 if(!Array.isArray(values))return unknown;
 return values.length?Array.from(values,describe).join('。'):empty;
}

function renderEvolutionPanel(g) {
 const awakening=g.awakening_practice;
 el('awakeningNotice').textContent=awakening?.status==='practice_assumption'&&awakening.level===5?'觉醒 Lv5 是本地练习假设：对应技能以零提示开放购买，不代表已学习或真实账号觉醒。':'觉醒状态未知（包括缺少资料的旧档）；不推断已学习或真实账号觉醒。'+(typeof awakening?.note==='string'?' '+awakening.note:'');
 const ev=g.evolution;
 el('evolutionPanel').classList.toggle('hidden',!g.final_shop||!ev);
 el('evolutionPending').classList.toggle('hidden',!pendingEvolution());
 if(!ev||!Array.isArray(ev.candidates))return;
 const outcome=evolutionOutcome?.game_id===state?.game_id?'<p role="status">'+(evolutionOutcome.status==='rejected'?'进化未提交，请核对候选和版本。':'进化已提交。')+'</p>':'';
 const used=Number.isSafeInteger(ev.scenario_used)&&ev.scenario_used>=0&&ev.scenario_used<=2?ev.scenario_used:'未知';
 const history=ev.history_status==='known'?'已核对练习进化历史':'未知';
 const gaps=evolutionListText(ev.gaps,evolutionGapText,'无已记录缺口','缺口待核');
 const overview=`<p>剧本进化额度（练习假设）：${used} / 2 · 历史：${history}<br>缺口：${escapeRaw(gaps)}</p>`
  +traceRaw('进化资料原文',{scenario_used:ev.scenario_used,history_status:ev.history_status,gaps:ev.gaps});
 const cards=ev.candidates.map((r,i)=>{
  const original=projectNumericSkillName(r?.original_id,r?.original_name);
  const target=projectNumericSkillName(r?.target_id,r?.target_name);
  const names=skillRawDetails([original.status==='known'?r.original_name:null,target.status==='known'?r.target_name:null]);
  const status=evolutionLabel(evolutionEligibilityLabels,r?.eligibility,'未知');
  const reasons=evolutionListText(r?.reasons,code=>evolutionLabel(evolutionReasonLabels,code,'原因待核'),'无已记录原因','原因待核');
  const score=['113301111','113301211','411011','411021','411031','411041','411051','411061'].includes(r?.target_id)?'进化后可按练习模型近似计分，须核对状态，台服实测评分待核':'进化评分未知';
  const raw=traceRaw('进化判定原文',{eligibility:r?.eligibility,reasons:r?.reasons,original_name:r?.original_name,target_name:r?.target_name});
  return `<div class="card"><b>${escapeRaw(original.display)} → ${escapeRaw(target.display)}</b> · ${status} · ${score}`
   +`<br>身份：${r?.identity_resolved===true?'已识别':'未知'} · 原因：${escapeRaw(reasons)}`
   +`<br><button onclick="chooseEvolution(${i})" ${r?.selectable===true&&!pendingEvolution()?'':'disabled'}>选择进化</button>${names}${raw}</div>`;
 }).join('');
 el('evolutionList').innerHTML=outcome+overview+cards;
}

function renderSkillRecoveryNotice(data) {
 el('legacySkillNotice').textContent=pendingSingleSkill()?'技能购买结果待核对，原保护记录保留，不会重发；请保留记录，等待原购买标识查询结果。':legacySkillUnresolved()?(legacySkillBlocks(data)?'旧技能提交结果未知，原保护记录保留；本局暂停购买，可重新开始。':'旧技能提交记录仍保留；当前局与旧记录隔离。'):'';
}

function renderScoreDetails(g) {
 const b=g.score_breakdown,o=b.ordinary,u=b.unique;
 const showName=name=>learnedSkillProjection(name,g).display;
 const omissions=ordinaryScoreOmissions(o,showName);
 if(u.learned&&u.value===null)omissions.push(showName(u.name)+'（固有初始等级或星级未知；已记录等级变化 '+u.level_delta+'）');
 el('scoreDetails').innerHTML='练习分 = 五维属性分 '+esc(b.attribute)+' + 已学技能可计算部分 '+esc(b.known_skill)+'；技能点余额不计分。非完整官方评分。<details><summary>查看计分与待核详情</summary><div>固有技能：'+skillNameHTML(u.name,g)+' · '+esc(u.learned?(u.value===null?'等级或分数未知':'Lv'+u.level+' / '+u.value+'分'):'尚未学习')+'；后续等级变化来自练习选择，粉丝等真实升级条件未知。</div><div>已计普通技能：'+(Object.entries(o.counted||{}).map(([n,v])=>skillNameHTML(n,g)+' '+esc(v)+'分').join('、')||'无')+'</div><div>待核或存在冲突：'+(omissions.length?omissions.map(escapeRaw).join('、'):'无已记录项目')+'。已知合计不保证是完整分或下界。</div>'+ordinaryScoreConflictDetails(o,g)+unknownSkillRawDetails([u.name,...Object.keys(o.counted||{}),...Object.keys(o.details||{}),...(Array.isArray(o.unknown_skills)?o.unknown_skills:[]),...Object.keys(o.missing_aptitudes||{}),...Object.keys(o.chain_conflicts||{})],'未收录计分技能原文',g)+'</details>';
}

function roomPurchaseQuote(data,name,cost){
 const g=data.game;
 if(g.done||g.event||g.turn_in_progress||typeof name!=='string'||!name||
    !Array.isArray(g.shop)||!Number.isSafeInteger(g.skill_pt))return null;
 const found=g.shop.filter(row=>row?.name===name);
 if(found.length!==1)return null;
 const row=found[0];
 return row.learned===false&&row.prerequisite_met===true&&Number.isSafeInteger(row.cost)&&
  row.cost>=0&&row.cost<=g.skill_pt&&(cost===undefined||row.cost===cost)?row:null;
}
function roomEvolutionIndex(data,targetId){
 const g=data.game;
 if(g.final_shop!==true||g.done||g.event||g.turn_in_progress||typeof targetId!=='string'||
    !targetId||typeof g.evolution?.revision!=='string'||!g.evolution.revision||
    !Array.isArray(g.evolution.candidates))return -1;
 const candidates=g.evolution.candidates;
 const index=candidates.findIndex(row=>row?.target_id===targetId);
 return index>=0&&candidates[index].selectable===true&&
  candidates.findLastIndex(row=>row?.target_id===targetId)===index?index:-1;
}

function renderSkillShop(data) {
 const g=data.game;
 el('shop').innerHTML=g.shop.length?g.shop.map((s,i)=>`<button onclick="post('/api/buy-skill',{name:state.game.shop[${i}].name})" ${busy||watching||pendingSingleSkill()||legacySkillBlocks(data)||g.done||!!g.event||g.turn_in_progress||s.cost===null||s.learned||!s.prerequisite_met||s.cost>g.skill_pt?'disabled':''}>${escapeRaw(shopSkillName(s.name))} · 提示Lv${s.hint} · ${s.cost===null?'价格或购买条件未收录':s.cost+'点'}${s.awakening_assumption?' · 觉醒练习假设开放':''}${s.prerequisite?' · 下位：'+escapeRaw(shopSkillName(s.prerequisite))+(s.prerequisite_met?'已学':'未学，先购买下位'):''}${s.implied_by?' · 因上位提示开放，无下位折扣':''}${s.learned?' · 已学习':''}${s.source_note?'<br><span class="sub">'+esc(s.source_note)+'</span>':''}</button>${skillRawDetails([s.name,s.prerequisite])}`).join(''):'当前没有技能提示。';
 el('finishEpisode').classList.toggle('hidden',!g.final_shop);el('finishEpisode').disabled=busy||watching||!!g.event;
 if(typeof renderSkillBudget==='function')renderSkillBudget(data);
}
