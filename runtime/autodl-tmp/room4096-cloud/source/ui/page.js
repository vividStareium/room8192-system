// Shared page state, render order, controls, and page lifecycle.
let state=null,busy=false,watching=false;
const el=id=>document.getElementById(id);

function error(message){
 const node=el('error');
 if(!message){node.textContent=message;node.classList.toggle('hidden',true);return}
 const projection=projectErrorDisplay(message);node.textContent=projection.display;
 if(projection.raw!==null){const details=document.createElement('details'),summary=document.createElement('summary'),raw=document.createElement('span');summary.textContent='原始诊断';raw.setAttribute('data-exact-raw','');raw.textContent=projection.raw;details.appendChild(summary);details.appendChild(raw);node.appendChild(details)}
 node.classList.toggle('hidden',false);
}

// Bare current logs carry no historical owner/event identity. Preserve existing
// Chinese prose and exact known phrases; never identify a past event from today's queue or cards.
// Exact log keys from engine.py:2339 and 1946, with the reviewed labels from
// 5273ba9 legacy_actor._OUTING_TEMPLATES (IDs 18–22, in native choice order).
const outingLogPrefix='普通角色外出事件：';
const outingLogNote="；有未用事件时模拟必定入队（simulated_probability=1.0）是练习假设，实际发生概率未知；独立队列、顺序洗牌及与其他事件共存是练习假设，台服适用未知。";
const outingLogSource="来源 https://altema.jp/umamusume/balancetyousei";
const outingLogLabels=[
 ["【号外】衝撃の事実発覚！","【号外】惊人事实曝光！",[
  ["他にどこか寄りたい場所ある？","还有别的地方想去吗？"],
  ["焦らなくていいよ","不用着急"],
 ]],
 ["【続報】レーストーク禁止チャレンジ！","【后续报道】禁止谈论比赛挑战！",[
  ["……疲れちゃったかな？","……是不是累了？"],
  ["『いろいろ動物レース』面白かったな","《各种动物比赛》很有趣啊"],
 ]],
 ["【特報】衝撃の事実発覚！","【特报】惊人事实曝光！",[
  ["ウサギとカメの動くボールペン","兔子和乌龟会动的圆珠笔"],
  ["オシャレな缶のお菓子","精美铁盒装的点心"],
  ["お揃いではなく記念撮影をする","不买同款，拍张纪念照"],
 ]],
 ["おいでよ、東京レース場","欢迎来到东京赛场",[
  ["クロノはレース場が大好きなんだな","创世真的很喜欢赛场啊"],
  ["他のレース場も案内してあげたいな","还想带你看看其他赛场"],
 ]],
 ["てのひらに歴史を","掌中的历史",[
  ["ああ、一生懸命調べてみるよ！","好，我会努力调查！"],
  ["俺にとって君はレース史の先生だな","对我来说，你就是比赛历史的老师"],
 ]],
];
const currentLogLabels=new Map([
 ['事件 追加の自主トレ：クロノの心意気を買うよ！頑張れ！','事件 追加自主训练：我赞赏创世这份干劲！加油！'],
 ['事件 追加の自主トレ：切り上げ時って判断は間違ってないよ','事件 追加自主训练：你决定到此为止没有错'],
 ['事件 塔可外出第5次：体力+48、心情+1、力量+39、パスファインダー提示+3、次回合得意率+120、羁绊+5','事件 塔可外出第5次：体力+48、心情+1、力量+39、开拓者提示+3、次回合得意率+120、羁绊+5'],
 ['进化 流星光底 → 永永無窮（社区练习假设；未扣技能点）。','进化 流星一瞬 → 永永无穷（社区练习假设；未扣技能点）。'],
 ['进化 全身全霊 → 大地を揺るがす疾走（社区练习假设；未扣技能点）。','进化 全心全力 → 撼动大地的疾驰（社区练习假设；未扣技能点）。'],
 ...outingLogLabels.flatMap(([originalTitle,title,choices])=>[
  [outingLogPrefix+originalTitle+outingLogNote+outingLogSource,outingLogPrefix+title+outingLogNote],
  ...choices.map(([originalLabel,label])=>[`事件 ${originalTitle}：${originalLabel}`,`事件 ${title}：${label}`]),
 ]),
]);
function skillPurchaseLogLabel(value){
 if(typeof value!=='string')return;
 const match=/^学习([^\r\n\u2028\u2029]+)：消耗(0|[1-9][0-9]*)技能点（取整近似）。(?![\s\S])/.exec(value);
 if(!match||typeof skillSourceProjection!=='function')return;
 const [,key,cost]=match, name=skillSourceProjection(key);
 if(name.status==='known')return '学习'+name.display+'：消耗'+cost+'技能点（取整近似）。';
}
function trainingHintLogLabel(value){
 if(typeof value!=='string')return;
 const match=/^训练提示（近似）：([^\r\n\u2028\u2029]+?) · ([^\r\n\u2028\u2029]+) \+([1-9][0-9]*)级。(?![\s\S])/.exec(value);
 if(!match||typeof skillSourceProjection!=='function')return;
 const [,card,key,level]=match;
 // C0, C1 and format character ranges match the existing event source guard.
 if(!card.trim()||/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u3040-\u30ff\u31f0-\u31ff\uff66-\uff9f\u{1aff0}-\u{1b16f}]/u.test(card))return;
 const name=skillSourceProjection(key);
 if(name.status==='known')return '训练提示（近似）：'+card+' · '+name.display+' +'+level+'级。';
}
function appendUnboundLog(parent,value){
 const row=document.createElement('div');row.className='log-entry';
 row.setAttribute('data-history-display','');
 const chinese=typeof value==='string'&&!value.startsWith('训练提示（近似）：')&&!value.startsWith('进化 ')&&/[\u3400-\u9fff]/.test(value)&&!/[\u3040-\u30ff\uff66-\uff9f]/.test(value)&&!/^Clinic turn [0-9]+:/.test(value);
 const label=currentLogLabels.get(value)??skillPurchaseLogLabel(value)??trainingHintLogLabel(value);
 row.textContent=label??(chinese?value:'日志名称或历史上下文未核实');
 if(label!==undefined||!chinese){const details=document.createElement('details'),summary=document.createElement('summary'),raw=document.createElement('span');summary.textContent='日志原文';raw.setAttribute('data-exact-raw','');raw.textContent=typeof value==='string'?value:'非字符串日志（未解析）';details.appendChild(summary);details.appendChild(raw);row.appendChild(details)}
 parent.appendChild(row);return row;
}
function renderCurrentLogs(logs){const node=el('log');node.textContent='';if(Array.isArray(logs))for(let i=logs.length-1;i>=0;i--)appendUnboundLog(node,logs[i]);else node.textContent='日志格式未知。'}

function lock(){if(state&&!busy&&!watching)render(state);if(busy||watching||planRecoveryBusy||trainingRecoveryBlocked||pendingOperation()||pendingTraining()||pendingEvolution()||(!state&&planUncertain))document.querySelectorAll('button').forEach(b=>{if(b.id!=='stopWatch')b.disabled=true});if(pendingEvolution()&&!busy&&!watching&&!planRecoveryBusy)el('evolutionQuery').disabled=false;if(reconnectActive&&planUncertain&&!pendingEvolution()&&!watching&&!planRecoveryBusy&&!pendingRace()&&!raceIsActive()){el('recoverPlan').disabled=false;el('cancelPlan').disabled=false}if(!pendingEvolution()&&(pendingRace()||raceIsActive())&&!busy&&!watching&&!planRecoveryBusy&&!pendingTraining()&&!planUncertain)scheduleLegacyRaceRecovery();applyRaceControls();trainingRecoveryControls();if(typeof refreshManualHistoryControls==='function')refreshManualHistoryControls()}

const practiceModes={
 'current-practice':'默认练习',
 'chrono-stories-practice-v1':'剧情练习',
 'island-rules-practice-v1':'卡事件与继承练习',
};
const userIslandPreset='user-island-six-v1';
const unifiedPracticePreset='island-unified-all-enabled-v1';
function configurationCapability(data){
 const c=data?.configuration,a=c?.capabilities,selected=c?.selected;
 const object=x=>x&&typeof x==='object'&&!Array.isArray(x);
 if(!object(c)||!object(a)||!object(selected))return null;
 const manual=c.schema==='practice-config.user-island.v1';
 const unified=c.schema==='practice-config.v3';
 if(manual&&data.network_training_available!==false)return null;
 const presets=manual?[userIslandPreset]:unified?[unifiedPracticePreset]:c.schema==='practice-config.v1'?Object.keys(practiceModes).slice(0,2):c.schema==='practice-config.v2'?Object.keys(practiceModes):null;
 if(!presets||Object.keys(a).length!==4||!Array.isArray(a.reset_presets)||a.reset_presets.length!==presets.length||!presets.every((id,i)=>a.reset_presets[i]===id)||typeof a.laziness_training!=='boolean'||typeof a.clinic!=='boolean'||a.training_with_laziness_or_clinic!==unified||typeof selected.laziness_training_enabled!=='boolean'||typeof selected.clinic_enabled!=='boolean'||!(selected.preset_id===null||presets.includes(selected.preset_id)))return null;
 const hasDeck=manual&&Object.hasOwn(selected,'deck');
 if(hasDeck&&!validDeckSlots(selected.deck))return null;
 if((unified||manual)&&(Object.keys(selected).length!==(hasDeck?6:5)||a.laziness_training!==true||a.clinic!==true||selected.preset_id!==(manual?userIslandPreset:unifiedPracticePreset)||selected.laziness_training_enabled!==true||selected.clinic_enabled!==true||selected.laziness_refusal_probability!==0.2||selected.clinic_success_probability!==0.85))return null;
 const prob=x=>x===null||(typeof x==='number'&&Number.isFinite(x)&&x>=0&&x<=1);
 if(!prob(selected.laziness_refusal_probability)||!prob(selected.clinic_success_probability)||(!selected.laziness_training_enabled&&selected.laziness_refusal_probability!==null)||(!selected.clinic_enabled&&selected.clinic_success_probability!==null)||!c.clinic_preview||typeof c.clinic_preview!=='object'||Array.isArray(c.clinic_preview))return null;
 for(const target of ['なまけ癖','懒散','懶散']){const p=c.clinic_preview[target];if(!p||typeof p.available!=='boolean'||!(p.reason===null||typeof p.reason==='string')||p.source!=='simulated_assumption'||!prob(p.success_probability)||(p.available&&(p.reason!==null||p.success_probability===null))||(!p.available&&p.reason===null))return null}
 return c;
}
function unifiedConfiguration(data){const c=configurationCapability(data);return c?.schema==='practice-config.v3'?c:null}
// This standalone room announcement is negative-only; omission preserves legacy behavior.
function networkTrainingAnnouncementBlock(data){
 if(data==null||!Object.prototype.hasOwnProperty.call(data,'network_training_available'))return '';
 return data.network_training_available===false?'当前练习房的规则版本暂不支持网络训练或任务恢复。':'网络训练能力公告无效，网络训练和任务恢复已暂停。';
}
function requireTrainingRecoveryAllowed(data){
 const blocked=networkTrainingAnnouncementBlock(data);
 if(blocked)throw Error(blocked);
}
function blockAnnouncedTrainingRecovery(){
 const blocked=networkTrainingAnnouncementBlock(state);
 if(!blocked)return false;
 error(blocked);
 return true;
}
function networkTrainingBlock(data){
 if(!data||typeof data!=='object'||Array.isArray(data))return '当前配置无法核验，网络训练已暂停。';
 const announcedBlock=networkTrainingAnnouncementBlock(data);
 if(announcedBlock)return announcedBlock;
 // Only an absent configuration field keeps the old server fallback.
 if(!Object.prototype.hasOwnProperty.call(data,'configuration'))return '';
 const c=configurationCapability(data);
 if(!c)return '服务端配置存在但无效或不受支持，网络训练已暂停。';
 if(c.schema==='practice-config.v3')return '';
 const selected=c.selected;
 if(selected?.laziness_training_enabled===true||selected?.clinic_enabled===true)return '当前网络训练不支持懒散或医疗配置；现有权重未针对它们训练。';
 return '';
}
function resetPreset(data){
 const c=configurationCapability(data);
 return ['practice-config.v3','practice-config.user-island.v1'].includes(c?.schema)?c.selected.preset_id:null;
}
function settings(){const preset=resetPreset(state);if(!preset)throw Error('当前房间不支持完整新局；历史档案可继续查看和核对原训练任务。');return {preset_id:preset}}
function renderPracticeConfig(data){
 const c=configurationCapability(data),info=el('practiceConfig');
 const deck=el('userIslandDeck'),button=el('openUserIsland'),manual=c?.schema==='practice-config.user-island.v1';
 const poolSettings=el('openExpandedSettings');
 if(poolSettings)poolSettings.disabled=busy||watching;
 if(deck?.classList&&button?.classList){
  deck.classList.toggle('hidden',!(manual||c?.schema==='practice-config.v3'));
  button.classList.toggle('hidden',manual);
  button.disabled=busy||watching;
  if(el('openCoachFlow'))el('openCoachFlow').disabled=busy||watching;
 }
 if(!info)return;
 if(manual){info.textContent='本局使用无人岛用户牌组。点击「重新开始（选卡）」可调整下局的六张卡。';return}
 if(!c){info.textContent=Object.prototype.hasOwnProperty.call(data??{},'configuration')?'当前练习配置无法核验，不能开始完整新局；原记录和训练任务仍可查看核对。':'历史档案：未提供练习配置，原规则未知，不能开始完整新局；原记录和训练任务仍可查看核对。';return}
 if(c.schema==='practice-config.v3'){info.textContent='完整练习，剧情/卡事件/继承/懒散/医疗已启用。数值和概率包含练习近似，台服未知。';return}
 const s=c.selected,prob=x=>typeof x==='number'&&Number.isFinite(x)&&x>=0&&x<=1?(x*100)+'%':'未知';
 const mode=s.preset_id===null?'未知':practiceModes[s.preset_id];
 info.textContent=`历史档案：${mode}；懒散：${s.laziness_training_enabled?'启用（练习拒绝概率 '+prob(s.laziness_refusal_probability)+'）':'关闭'}；医疗：${s.clinic_enabled?'启用（练习成功概率 '+prob(s.clinic_success_probability)+'）':'关闭'}。保留原规则，可查看记录和核对原训练任务；此档案不能开始完整新局。概率为练习近似，台服未知。`;
}

async function restart(){clearLegacyPresentation();try{return await post('/api/reset',settings())}catch(e){error(e.message)}}

function translatePageText(){
 if(document.createTreeWalker){const walker=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);while(walker.nextNode()){const parent=walker.currentNode.parentElement;if(!['SCRIPT','STYLE'].includes(parent?.tagName)&&!parent?.closest('pre')&&!parent?.closest('[data-exact-raw]')&&!parent?.closest('[data-history-display]'))walker.currentNode.nodeValue=displayText(walker.currentNode.nodeValue)}}
 document.querySelectorAll('[title]').forEach(n=>{if(!n.closest('[data-exact-raw]'))n.title=displayText(n.title)});
}
function render(data){
 state=data;
 if(typeof renderCommittedEventReceipt==='function'){
  data=renderCommittedEventReceipt(data)??data;
  state=data;
 }
 const g=data.game;
 syncLegacyPresentation(data);
 renderEvolutionPanel(g);
 renderRace(data);
 renderSkillRecoveryNotice(data);
 renderManualPanel(data);
 el('reset').disabled=busy||watching||planRecoveryBusy||!resetPreset(data);
 // These static controls survive renders; restore them only when actions are clear.
 const automationBlocked=busy||watching||planRecoveryBusy||planUncertain||pendingPlan()
  ||pendingOperation()||pendingRace()||raceIsActive(data)||pendingEvolution()||pendingSingleSkill()||!!pendingTraining();
 const trainingBlock=networkTrainingBlock(data);el('watch').disabled=automationBlocked||trainingRecoveryBlocked||data.configuration?.schema==='practice-config.user-island.v1';el('trainPractice').disabled=automationBlocked||trainingRecoveryBlocked||!!trainingBlock||trainingMode==='disabled'||trainingMode==='unknown';renderPracticeConfig(data);
 if(typeof renderSelectorGrowing==='function')renderSelectorGrowing(data,automationBlocked);
 if(typeof renderSixCardAdvisor==='function')renderSixCardAdvisor(data,automationBlocked);
 if(typeof renderJapanCup==='function')renderJapanCup(data);
 if(typeof renderPoolAdvice==='function')renderPoolAdvice(data);
 el('actualSeed').textContent='本局种子：'+(g.seed??'未知');const configInfo=el('practiceConfig');if(trainingBlock&&configInfo)configInfo.textContent+=' '+trainingBlock;
 renderEventPanel(data);
 el('turn').textContent='第 '+g.turn+' / 78 回合';el('season').textContent=g.done?'练习结束':g.final_shop?'终局购买':g.ura_stage?(uraLabels[g.ura_stage]||'URA阶段未知'):g.planning?'建设计划':g.camp?'无人岛合宿':'日常训练';
 el('hp').textContent=g.hp+' / '+g.max_hp;el('hpBar').style.width=(g.hp/g.max_hp*100)+'%';el('mood').textContent=['','很差','较差','普通','不错','很好'][g.mood];el('practiceScore').textContent=g.score+'（已知合计）';
 renderScoreDetails(g);
 el('stats').innerHTML=g.stats.map((n,i)=>`<div class="metric"><span class="sub">${names[i]}</span><strong>${n}</strong><span class="sub">上限 ${g.caps[i]}</span><div class="bar"><span style="width:${n/g.caps[i]*100}%"></span></div></div>`).join('');
 el('skillPt').textContent='技能点 '+g.skill_pt+'（不计作评价分）';el('progress').textContent='目标已达标 '+g.passed+' / 9';
 renderSkillShop(data);
 renderRaceOverview(data);
 el('finish').classList.toggle('hidden',!g.done);el('finish').textContent='本局已知合计 '+g.score+'（部分估计）';
 renderConstruction(g);
 renderTrainingPreviews(g);
 renderFacilities(g);
 el('aptitudes').textContent=Object.entries(g.aptitudes).map(([k,v])=>k+' '+v).join(' · ');el('skills').innerHTML=g.skills.map(name=>skillNameHTML(name,g)+unknownSkillRawDetails([name],'未收录已学技能原文',g)).join('<br>')+'<p>包括初始技能和已购买技能；继承提示不算已学会。</p>';
 el('legacies').innerHTML=g.legacies.map(l=>`<details><summary>${esc(l.name)}</summary>${l.factors.map(f=>`<span class="factor ${f.kind}">${esc(f.name)} ★${f.stars}</span>`).join('')}</details>`).join('');
 el('inheritance').innerHTML=g.inheritance.map(l=>`<p><b>${esc(l.title)}</b><br>${l.activated.map(esc).join('<br>')||'本次没有触发'}</p>`).join('')+'<b>当前技能提示</b><br>'+Object.entries(g.hints).map(([k,v])=>skillNameHTML(k)+' Lv'+escapeRaw(v)).join('、')+unknownSkillRawDetails(Object.keys(g.hints),'未收录提示原文');
 el('guests').textContent='嘉宾：'+g.guests.length+'人 · 状态：'+(conditionDisplayList(g.conditions).join('、')||'无');const unknownConditions=g.conditions.filter(x=>typeof x==='string'&&!Object.hasOwn(conditionLabels,x));if(unknownConditions.length){const details=document.createElement('details'),summary=document.createElement('summary'),raw=document.createElement('span');summary.textContent='未收录状态原文';raw.setAttribute('data-exact-raw','');raw.textContent=unknownConditions.join('、');details.appendChild(summary);details.appendChild(raw);el('guests').appendChild(details)}
 renderCurrentLogs(g.log);
 renderTrainingReport(data);
 if(planUncertain){document.querySelectorAll('button').forEach(b=>{if(b.id!=='reset'&&b.id!=='stopWatch')b.disabled=true});el('reset').disabled=busy||watching||planRecoveryBusy||!resetPreset(data);el('recoverPlan').classList.remove('hidden');el('recoverPlan').disabled=busy||watching;el('cancelPlan').classList.remove('hidden');el('cancelPlan').disabled=busy||watching;error('设施提交结果待核对，其他操作已暂停；可查询结果或取消待核对提交，不会重发。重新开始会放弃当前局。')}else{el('recoverPlan').classList.add('hidden');el('cancelPlan').classList.add('hidden');}
 applyRaceControls();if(pendingOperation()){document.querySelectorAll('button').forEach(b=>{b.disabled=true});error('\u666e\u901a\u64cd\u4f5c\u5f85\u67e5\u8be2\uff0c\u4e0d\u4f1a\u91cd\u53d1\uff1b\u5237\u65b0\u9875\u9762\u518d\u6b21\u67e5\u8be2\u3002')}if(pendingSingleSkill())document.querySelectorAll('button').forEach(b=>{b.disabled=true});if(typeof refreshManualHistoryControls==='function')refreshManualHistoryControls();translatePageText();
}

async function watch(){if(busy||watching||planRecoveryBusy||syncPlanLock()||pendingTraining()||pendingRace()||raceIsActive())return;try{watching=true;error('');el('stopWatch').classList.remove('hidden');lock();while(watching&&!state.game.done){const expected=state;await roomLock(async()=>{if(!watching)return;assertActionClear();const before=await verifyPageState(expected);if(!watching)return;assertActionClear();const durable=await operationEnabled();if(durable&&(!Number.isSafeInteger(expected.state_revision)||before.state_revision!==expected.state_revision))throw Error('State revision changed');const body={expected_game_id:expected.game_id,expected_state_revision:expected.state_revision};state=durable?await submitOperationLocked('/api/auto-step',body,before,durable):await request('/api/auto-step',body)});render(state);await new Promise(r=>setTimeout(r,260));}}catch(e){await refreshEventConflict(e)}finally{watching=false;el('stopWatch').classList.add('hidden');el('status').textContent='';lock()}}
// A page observes existing training only; it never starts or cancels a server job.
let reconnectActive=false,reconnectInFlight=0,reconnectTimer=null,reconnectGeneration=0,pageClosed=false,pageGeneration=0,initialTimer=null;
function stopReconnect(){reconnectActive=false;reconnectGeneration++;if(reconnectTimer!==null){clearInterval(reconnectTimer);reconnectTimer=null}}
let trainingMode='unknown',trainingRecoveryBlocked=false,trainingObserved=null,trainingInfo=null,trainingResolution=null;
function trainingRecoveryControls(){const q=el('trainingQuery'),r=el('trainingResume'),a=el('trainingAbandon');if(!q||!r||!a)return;const blocked=!!networkTrainingAnnouncementBlock(state)||watching||planRecoveryBusy||pendingOperation()||pendingPlan()||pendingRace()||raceIsActive()||pendingEvolution()||pendingSingleSkill()||legacySkillUnresolved();q.classList.toggle('hidden',!pendingTraining());q.disabled=blocked||busy;r.classList.toggle('hidden',!trainingResolution||!['interrupted','failed'].includes(trainingResolution.status)||trainingResolution.recovery!=='checkpoint_available');r.disabled=blocked||busy||trainingResolution?.legacy===true||trainingMode!=='v3';a.classList.toggle('hidden',!trainingResolution||trainingResolution.status!=='interrupted'||trainingResolution.recovery!=='no_checkpoint');a.disabled=blocked||busy||trainingResolution?.legacy===true||trainingMode!=='v3'}
function storageDisplay(info,data){const n=el('storageStatus');if(!n)return;const mode=trainingCapability(info),c=info?.storage_training;const rev=Number.isSafeInteger(data?.state_revision)&&data.state_revision>=0&&!pendingOperation()&&!pendingTraining()?String(data.state_revision):'未知';n.textContent=(mode==='memory'?'内存房间':mode==='v3'?'持久房间 · V3 训练可用':mode==='disabled'?'持久房间 · V'+c.version+' 训练不可用':'存储版本或训练能力未知')+'；最近确认的状态版本：'+rev+(pendingOperation()||pendingTraining()?'；操作或训练结果待核对':'')+'。'}
async function readTrainingProgress(){const r=await timedFetch('/api/train-progress',{cache:'no-store'});if(!r.ok)throw Error('训练进度不可用');return await timedJson(r)}
function validTrainingProgress(p){return p&&typeof p==='object'&&['idle','running','interrupted','failed','completed','cancelled','rejected'].includes(p.status)&&(p.status==='idle'||typeof p.job_id==='string'&&/^[A-Za-z0-9_-]{1,200}$/.test(p.job_id))}
// A failed memory job cannot resume. V3 must explicitly prove no checkpoint;
// omitted/unknown recovery is never interpreted as a terminal no-checkpoint job.
function trainingFailureTerminal(p,mode){return p?.status==='failed'&&(mode==='memory'||(mode==='v3'&&['no_checkpoint','abandoned'].includes(p.recovery)))}
function trainingNeedsRecovery(p,mode){return ['running','interrupted'].includes(p?.status)||(p?.status==='failed'&&!trainingFailureTerminal(p,mode))}
function startReconnect(){
 if(reconnectActive||pageClosed)return;
 reconnectActive=true;const generation=++reconnectGeneration;busy=true;lock();
 const current=()=>reconnectActive&&!pageClosed&&generation===reconnectGeneration;
 const update=async()=>{
  if(!current()||reconnectInFlight===generation)return;reconnectInFlight=generation;
  try{
   if(pendingOperation()){
    await roomLock(async()=>{if(current()&&pendingOperation())await queryOperationResultLocked()});
    if(!current()||pendingOperation())return;
   }
   const info=await operationInfo();if(!current())return;
   const p=await readTrainingProgress();if(!current())return;
   if(!validTrainingProgress(p))throw Error('训练状态无效');
   const mode=trainingCapability(info),raw=pendingTraining();
   if(raw){const marker=trainingMarker(raw);if(!trainingMarkerMatches(marker,info,state,p))throw Error('训练保护记录与当前房间、局或任务不匹配');if(p.status==='running'&&p.job_id!==marker.job_id)throw Error('训练任务身份不匹配')}
   if(!raw&&!networkTrainingAnnouncementBlock(state)&&mode==='v3'&&trainingNeedsRecovery(p,mode)&&p.status!=='running'){
    await roomLock(async()=>{
     if(!current())return;
     if(pendingTraining()||pendingOperation()||pendingPlan()||pendingRace()||raceIsActive()||pendingEvolution()||pendingSingleSkill())throw Error('其他操作待核对');
     const freshInfo=await operationInfo();if(!current())return;
     const fresh=await request('/api/state');if(!current())return;
     requireTrainingRecoveryAllowed(fresh);
     const check=await readTrainingProgress();if(!current())return;
     if(trainingCapability(freshInfo)!=='v3'||freshInfo.storage_id!==info.storage_id||fresh.game_id!==state?.game_id||check.job_id!==p.job_id||check.status!==p.status||check.recovery!==p.recovery)throw Error('训练状态已变化');
     saveTrainingMarker(freshInfo,fresh.game_id,p.job_id);
    });
    if(!current())return;
   }
   if(p.status==='completed'||p.status==='failed'){
    const response=await timedFetch('/api/state',{cache:'no-store'});if(!current())return;
    if(!response.ok)throw Error('状态不可用');
    const fresh=await timedJson(response);if(!current())return;
    const check=await readTrainingProgress();if(!current())return;
    if(check.job_id!==p.job_id||check.status!==p.status||check.recovery!==p.recovery||(p.status==='completed'&&fresh.training_job_id!==p.job_id)||fresh.game_id!==state?.game_id)throw Error('训练状态已变化');
    state=fresh;
   }
   if(!current())return;
   trainingInfo=info;trainingMode=mode;trainingObserved={...p,game_id:state?.game_id};
   trainingRecoveryBlocked=!!pendingTraining()||trainingNeedsRecovery(p,mode);
   storageDisplay(info,state);
   const out=el('trainingRecovery');
   if(out)out.textContent=trainingFailureTerminal(p,mode)?'任务 '+p.job_id+'：failed；任务已结束。':p.status==='interrupted'||p.status==='failed'?'任务 '+p.job_id+'：'+p.status+'；检查点：'+(p.recovery==='checkpoint_available'?'可用':p.recovery==='no_checkpoint'?'没有':'未知')+'。请先核对，再决定是否继续。':pendingTraining()?'训练保护记录保留；请核对原任务。':'';
   if(p.status==='running'){el('status').textContent=progressText(p);busy=false;lock();return}
   stopReconnect();busy=false;
   el('status').textContent=pendingTraining()?'训练结果待核对；保护记录已保留。':p.status==='idle'?'选一个按钮，开始练习。':'训练状态：'+p.status;
   lock();
  }catch(e){if(current()){trainingRecoveryBlocked=true;trainingMode='unknown';storageDisplay(null,null);el('status').textContent='训练或存储状态未知；保护记录保留，正在重试。';const out=el('trainingRecovery');if(out)out.textContent=e.message;busy=false;lock()}}
  finally{if(reconnectInFlight===generation)reconnectInFlight=0}
 };
 reconnectTimer=setInterval(update,1000);update();
}
async function trainingRecoveryContext(){
 requireTrainingRecoveryAllowed(state);
 if(pendingOperation()||pendingPlan()||planUncertain||pendingRace()||raceIsActive()||pendingEvolution()||pendingSingleSkill()||legacySkillUnresolved()||watching||planRecoveryBusy)throw Error('其他操作待核对');
 const raw=pendingTraining(),marker=trainingMarker(raw),info=await operationInfo(),fresh=await request('/api/state');
 // Resolving even a missing job ID can write. Check the fresh room before that route.
 requireTrainingRecoveryAllowed(fresh);
 const p=await readTrainingProgress();
 if(!validTrainingProgress(p)||pendingTraining()!==raw||(p.status==='running'&&p.job_id!==marker.job_id))throw Error('任务状态或标识不匹配');
 if(!trainingMarkerMatches(marker,info,fresh,p))throw Error('存储实例、练习局或任务身份不匹配');
 if(trainingCapability(info)==='unknown'||trainingCapability(info)==='disabled')throw Error('训练能力未知或不可用');
 return {raw,marker,info,fresh,p};
}
async function queryTraining(){
 if(busy||watching||blockAnnouncedTrainingRecovery())return;
 const generation=pageGeneration,current=()=>!pageClosed&&generation===pageGeneration;
 busy=true;lock();
 try{await roomLock(async()=>{
  if(!current())return;const c=await trainingRecoveryContext();if(!current())return;
  const result=await request('/api/train-resolve',{job_id:c.marker.job_id});if(!current())return;
  if(pendingTraining()!==c.raw||result?.job_id!==c.marker.job_id||!['running','interrupted','failed','completed','cancelled','rejected'].includes(result.status))throw Error('训练回执未知');
  if(result.status==='completed'&&result.report&&result.report_job_id!==c.marker.job_id)throw Error('报告归属未知');
  const refreshed=await request('/api/state');if(!current())return;
  requireTrainingRecoveryAllowed(refreshed);
  const progress=await readTrainingProgress();if(!current())return;
  if(pendingTraining()!==c.raw||refreshed?.game_id!==c.fresh.game_id||!validTrainingProgress(progress))throw Error('状态或标识已变化');
  const mode=trainingCapability(c.info);
  // Terminal failure may release protection only with an explicit current-job
  // receipt and independently matching state/progress. Unknown history remains.
  const failedTerminal=trainingFailureTerminal(result,mode)&&progress.job_id===c.marker.job_id&&progress.status==='failed'&&(mode==='v3'||refreshed.training_job_id===c.marker.job_id)&&trainingFailureTerminal(progress,mode);
  const terminal=['completed','cancelled','rejected'].includes(result.status)||failedTerminal;
  trainingResolution={...result,legacy:!!c.marker.legacy};
  if(terminal){localStorage.removeItem(trainLockKey);if(pendingTraining()!==null)throw Error('保护记录未清除');trainingResolution=null}
  state=refreshed;trainingObserved={...progress,game_id:refreshed.game_id};trainingRecoveryBlocked=!!pendingTraining()||trainingNeedsRecovery(progress,mode);
  storageDisplay(c.info,state);render(state);
  el('trainingRecovery').textContent='原任务 '+result.status+'；'+(failedTerminal?'任务已结束':result.recovery==='checkpoint_available'?'检查点可用':result.recovery==='no_checkpoint'?'没有检查点':'检查点状态未知')+((result.reason||result.error)?'；原因：'+String(result.reason||result.error):'');
  if(result.status==='rejected')el('storageStatus').textContent='训练请求被拒绝；最近确认的状态版本：未知。';
 });}catch(e){if(current()){trainingRecoveryBlocked=true;trainingResolution=null;error('训练结果未知，保护记录保留。'+e.message)}}finally{if(current()){busy=false;lock()}}
}
async function resumeTraining(){if(busy||watching||!trainingResolution||trainingResolution.legacy||blockAnnouncedTrainingRecovery())return;const generation=pageGeneration;busy=true;lock();try{await roomLock(async()=>{const c=await trainingRecoveryContext();if(pageClosed||generation!==pageGeneration)throw Error('页面已关闭');if(c.marker.legacy||c.p.job_id!==c.marker.job_id||trainingCapability(c.info)!=='v3'||!['interrupted','failed'].includes(c.p.status)||trainingResolution.job_id!==c.marker.job_id||trainingResolution.status!==c.p.status||c.p.recovery!=='checkpoint_available'||trainingResolution.recovery!=='checkpoint_available'||networkTrainingBlock(c.fresh))throw Error('任务、配置或恢复能力已变化');const r=await request('/api/train-resolve',{job_id:c.marker.job_id});if(pageClosed||generation!==pageGeneration||r?.job_id!==c.marker.job_id||r.status!==c.p.status||r.recovery!=='checkpoint_available'||pendingTraining()!==c.raw)throw Error('原任务状态已变化');trainingResolution=null;await request('/api/train',{job_id:c.marker.job_id})});}catch(e){if(!pageClosed&&generation===pageGeneration)error('继续结果未知，原任务保护记录保留。'+e.message)}finally{if(!pageClosed&&generation===pageGeneration){busy=false;trainingRecoveryBlocked=true;lock();startReconnect()}}}
async function abandonTraining(){if(busy||watching||!trainingResolution||trainingResolution.legacy||blockAnnouncedTrainingRecovery())return;const generation=pageGeneration;busy=true;lock();try{await roomLock(async()=>{const c=await trainingRecoveryContext();if(pageClosed||generation!==pageGeneration)throw Error('页面已关闭');if(c.marker.legacy||c.p.job_id!==c.marker.job_id||trainingCapability(c.info)!=='v3'||c.p.status!=='interrupted'||c.p.recovery!=='no_checkpoint'||trainingResolution.job_id!==c.marker.job_id||trainingResolution.status!=='interrupted'||trainingResolution.recovery!=='no_checkpoint')throw Error('任务身份或检查点状态已变化');const checked=await request('/api/train-resolve',{job_id:c.marker.job_id});if(pageClosed||generation!==pageGeneration||checked?.job_id!==c.marker.job_id||checked.status!=='interrupted'||checked.recovery!=='no_checkpoint'||pendingTraining()!==c.raw)throw Error('原任务状态已变化');const result=await request('/api/train-resolve',{job_id:c.marker.job_id,abandon:true});if(pageClosed||generation!==pageGeneration||result?.job_id!==c.marker.job_id||result.status!=='failed'||result.recovery!=='abandoned'||pendingTraining()!==c.raw)throw Error('结束结果未知');const refreshed=await request('/api/state');if(pageClosed||generation!==pageGeneration||pendingTraining()!==c.raw||refreshed?.game_id!==c.fresh.game_id)throw Error('状态或标识已变化');requireTrainingRecoveryAllowed(refreshed);localStorage.removeItem(trainLockKey);if(pendingTraining()!==null)throw Error('保护记录未清除');trainingResolution=null;trainingRecoveryBlocked=false;state=refreshed;storageDisplay(c.info,state);render(state);el('trainingRecovery').textContent='未完成任务已结束；没有保存训练局。'});}catch(e){if(!pageClosed&&generation===pageGeneration){trainingRecoveryBlocked=true;trainingResolution=null;error('结束结果未知，保护记录保留。'+e.message)}}finally{if(!pageClosed&&generation===pageGeneration){busy=false;lock()}}}
function stopInitial(){if(initialTimer!==null){clearInterval(initialTimer);initialTimer=null}}
function reconnectPage(){
 clearLegacyPresentation();const generation=++pageGeneration;busy=true;lock();el('status').textContent='正在查询训练状态 · 当前进度未知';let inFlight=false;
 const update=async()=>{if(inFlight||pageClosed||generation!==pageGeneration)return;inFlight=true;
  try{const r=await timedFetch('/api/state',{cache:'no-store'});if(pageClosed||generation!==pageGeneration)return;if(!r.ok)throw Error('state unavailable');const data=await timedJson(r);if(pageClosed||generation!==pageGeneration)return;state=data;render(data);stopInitial();error('');busy=false;if(pendingOperation())await recoverOperation();if(pageClosed||generation!==pageGeneration)return;startReconnect()}
  catch(_){if(!pageClosed&&generation===pageGeneration)el('status').textContent='页面连接暂不可用 · 当前进度未知，正在重试'}finally{inFlight=false}
 };
 stopInitial();initialTimer=setInterval(update,1000);update();
}

globalThis.addEventListener?.('storage',e=>{if(e.key===operationKey){lock();if(pendingOperation())recoverOperation()}if(e.key===planLockKey){syncPlanLock();if(state)render(state);lock()}if(e.key===manualResetNoticeKey){clearLegacyPresentation();clearManualSnapshot('其他页面尝试重新开始，旧快照已清除；可重新加载快照。')}if(e.key===raceLockKey){if(state)render(state);lock()}if(e.key===skillLockKey||e.key===singleSkillKey||e.key===legacySkillEpochKey){if(state)render(state);lock();if(e.key===singleSkillKey)recoverSingleSkill()}if(e.key===trainLockKey){lock();if(pendingTraining()&&!reconnectActive&&!pageClosed)startReconnect()}});

globalThis.addEventListener?.('storage',e=>{if(e.key===evolutionKey){if(state)render(state);lock()}});
if(globalThis.window?.addEventListener){
 window.addEventListener('blur',manualFocusLost);
 window.addEventListener('focus',()=>{if(!pageClosed)recheckManualFocus()});
 window.addEventListener('pagehide',()=>{clearLegacyPresentation();manualFocusLost();pageClosed=true;pageGeneration++;stopInitial();stopReconnect()});
 window.addEventListener('pageshow',e=>{if(e.persisted&&pageClosed){pageClosed=false;reconnectPage();recheckManualFocus()}});
}
reconnectPage();
