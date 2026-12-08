// Practice previews, training progress, and reports.
function reportAttribution(data){if(!data?.report)return '';const current=typeof trainingObserved!=='undefined'&&trainingObserved&&typeof data.game_id==='string'&&trainingObserved.game_id===data.game_id?trainingObserved.job_id:data.training_job_id;if(typeof current!=='string'||!current||typeof data.report_job_id!=='string'||!data.report_job_id)return '报告归属未知，不能确认属于最近一次训练。';return data.report_job_id===current?'显示的是最近一次训练的报告。':'显示的是先前训练的报告和记录，不属于最近一次训练。'}

function progressText(p){const labels={setup:'准备',evaluate_before:'训练前评估',evaluate_random:'随机策略评估',evaluate_simple:'简单策略评估',episode:'练习中',model_update:'更新模型',evaluate_after:'训练后评估'};if(!p||p.status!=='running')return '正在等待训练进度 · 当前局数和阶段未知';const phase=labels[p.phase]||'未知阶段';const current=Number.isSafeInteger(p.episode)&&p.episode>0?String(p.episode):'未知';const total=Number.isSafeInteger(p.episodes)&&p.episodes>0?String(p.episodes):'未知';const elapsed=typeof p.elapsed_seconds==='number'&&Number.isFinite(p.elapsed_seconds)&&p.elapsed_seconds>=0?Math.floor(p.elapsed_seconds)+' 秒':'未知';return `训练阶段：${phase} · 当前局 ${current} / ${total} · 已用 ${elapsed}`}
async function train(){if(busy||watching||planUncertain||pendingTraining()||pendingRace()||raceIsActive())return;const blocked=networkTrainingBlock(state);if(blocked){error(blocked);return}const episodes=Number(el('episodes').value),event_policy=el('eventPolicy').value;if(!Number.isInteger(episodes)||episodes<1||episodes>200){error('练习局数须为1到200。');return}if(!event_policy){error('请先选择事件选择方式。');return}const generation=pageGeneration;let active=true,polling=false;const update=async()=>{if(!active||polling)return;polling=true;try{const response=await timedFetch('/api/train-progress',{cache:'no-store'});if(!response.ok)throw Error('进度不可用');const data=await timedJson(response);if(active)el('status').textContent=progressText(data)}catch(_){if(active)el('status').textContent='训练进度暂不可用 · 当前局数、阶段和耗时未知'}finally{polling=false}};const pending=post('/api/train',{episodes,event_policy},'正在等待训练进度 · 当前局数和阶段未知');update();const timer=setInterval(update,1000);const hide=()=>{active=false;clearInterval(timer)};globalThis.window?.addEventListener?.('pagehide',hide,{once:true});try{await pending}finally{hide();globalThis.window?.removeEventListener?.('pagehide',hide);if(!pageClosed&&generation===pageGeneration)startReconnect()}}

function trainingCards(g,i){const out=[];if(Array.isArray(g.cards)){const cards=g.cards.filter(c=>c?.position===i);out.push(cards.length?cards.map(c=>`${escapeRaw(currentSupportCard(g,c).name)}（${esc(c.type===5?'友人':Number.isInteger(c.type)&&c.type>=0&&c.type<5?names[c.type]:'类型未知')} · 羁绊${esc(c.bond_now??'未知')}${c.shiny===true?' · 彩虹':''}${c.hint_mark===true?' · 提示':''}）`).join('、'):'无支援卡在场')}else out.push('在场支援卡：未知');if(Array.isArray(g.guests)){const guests=g.guests.filter(x=>x.position===i);out.push(guests.length?'嘉宾：'+guests.map(x=>esc(Number.isInteger(x.type)&&x.type>=0&&x.type<5?names[x.type]:'类型未知')).join('、'):'无嘉宾在场')}else out.push('在场嘉宾：未知');return out.join(' · ')}

// The preview is authoritative; absent fields may also come from legacy games.
function trainingConditionText(preview){
 if(!preview || typeof preview!=='object' || !Object.prototype.hasOwnProperty.call(preview,'laziness'))return '懒散拒训：未提供（不适用或旧模式未知）';
 const rule=preview.laziness;
 if(!rule || typeof rule!=='object' || Array.isArray(rule))return '懒散拒训：未知（预览字段无效）';
 const p=rule.refusal_probability;
 if(rule.status==='unknown'&&p===null)return '懒散拒训概率：未知；训练数值为未拒训时的预览';
 if(rule.status!=='practice_assumption'||typeof p!=='number'||!Number.isFinite(p)||p<0||p>1)return '懒散拒训概率：未知；预览适用性未知';
 return `懒散拒训概率：${Number((p*100).toPrecision(12))}%（练习假设，台服未知）；训练数值为未拒训时的预览`;
}
function trainingFailureText(p){const rate=p?.fail;return typeof rate==='number'&&Number.isFinite(rate)&&rate>=0&&rate<=100?`训练失败率 ${rate}%`:'训练失败率：未知'}

function clinicTarget(data){
 const c=configurationCapability(data);
 if(!c?.selected.clinic_enabled||!Array.isArray(data?.game?.conditions)||typeof data.game_id!=='string'||!data.game_id||!Number.isSafeInteger(data.state_revision)||data.state_revision<0)return null;
 const available=lazinessKeys.filter(k=>c.clinic_preview[k].available===true);
 if(!available.length||available.some(k=>!data.game.conditions.includes(k))||available.some(k=>c.clinic_preview[k].success_probability!==c.clinic_preview[available[0]].success_probability))return null;
 return available[0];
}
function clinicRequestBody(data,target){
 if(typeof target!=='string'||clinicTarget(data)!==target)return null;
 return {target,expected_game_id:data.game_id,expected_state_revision:data.state_revision};
}
function clinicSnapshot(data){
 if(!data?.game||typeof data.game!=='object'||Array.isArray(data.game)||!data?.configuration?.clinic_preview)return null;
 try{return JSON.stringify({game_id:data.game_id,state_revision:data.state_revision,game:data.game,clinic_preview:data.configuration.clinic_preview})}catch(_){return null}
}
async function visitClinic(target,expected){
 if(!expected||clinicSnapshot(state)!==expected){error('医疗状态版本已变化，请刷新后重试。');return}
 const body=clinicRequestBody(state,target);if(!body){error('医疗目标或当前状态不可核验。');return}await post('/api/clinic',body)
}
function renderClinicPreview(data){
 const node=el('clinicInfo');if(!node)return;node.textContent='医疗预览（练习近似，台服未知）：';
 const target=clinicTarget(data),line=document.createElement('div');
 if(!target){line.textContent='懒散：医疗目标不可核验或预览存在矛盾，暂不可治疗。';const button=document.createElement('button');button.textContent='治疗 懒散';button.disabled=true;line.appendChild(button)}
 else{const p=data.configuration.clinic_preview[target];line.textContent='懒散：可用；成功概率：'+(p.success_probability*100)+'%';const button=document.createElement('button');button.textContent='治疗 懒散';const expected=clinicSnapshot(data);if(expected===null){button.disabled=true;line.textContent='懒散：医疗状态快照不可核验，暂不可治疗。'}else button.onclick=()=>visitClinic(target,expected);line.appendChild(button)}
 node.appendChild(line);
}

function supportCardEffectText(value, maximum=Infinity){
 return Number.isFinite(value)&&value>=0&&value<=maximum?String(value):'未知';
}

function friendCardEffectsHTML(card){
 return '<br>事件回复'+supportCardEffectText(card.event_heal)+' · 事件效果'+supportCardEffectText(card.event_effect)
  +' · 在场失败率下降'+supportCardEffectText(card.fail_drop,100)+' · 在场体力消耗下降'+supportCardEffectText(card.cost_drop,100)
  +'<br>练习规则：符合触发条件的友人卡参与成功的普通训练或完成结算的岛屿训练时，同训的非友人支援卡在下次分配位置时获得擅长率计算加成 +60。';
}

function renderTrainingPreviews(g) {
 if(typeof state!=='undefined'&&typeof configurationCapability==='function')renderClinicPreview(state);
 const positionsPending=g.positions_available===false;
 const pendingMessage=positionsPending?'请先处理事件，支援卡位置与训练预览将在处理后显示。':'';
 el('previewPending').textContent=pendingMessage;el('cardsPending').textContent=pendingMessage||(!Array.isArray(g.cards)?'支援卡数据未知。':'');
 el('actions').innerHTML=(positionsPending?[]:g.previews).map((p,i)=>{const hints=projectTrainingCardHints(g,i,p.hint_names),marked=Array.isArray(p.hint_names)&&p.hint_names.length>0;return `<button class="training" onclick="post('/api/action',{action:${i}})" ${!g.legal.includes(i)||busy||watching?'disabled':''}><b>${names[i]}${marked?' ！':''}</b><span class="gain">${gainText(p.gains)} · 技能点 +${p.skill}</span><span class="minor">体力 ${p.hp>=0?'+':''}${p.hp} · ${trainingFailureText(p)} · 开拓点 +${p.pioneer}${marked||hints.status!=='known'?' · 提示来源：'+hints.names.map(escapeRaw).join('、'):''}</span><span class="minor" style="display:block">${trainingCards(g,i)}</span><span class="minor" style="display:block">${trainingConditionText(p)}</span></button>${hints.status==='known'?'':trainingCardHintDetails(p.hint_names)}`}).join('')
  + [5,6,7,8].filter(i=>i<7||(g.legal.includes(i)&&(i!==7||g.goal||g.ura_stage))).map(i=>`<button class="${i>=7?'special wide':''}" onclick="post('/api/action',{action:${i}})" ${!g.legal.includes(i)||busy||watching?'disabled':''}>${actions[i]}${i===7?((g.goal||g.ura_stage)?' · 必须参加（练习第1名）':' · 可选练习赛（练习第1名）'):i===8?' · 消耗1张券':''}</button>`).join('')
  + (g.friend_unlocked&&g.outing_stage<5?`<button onclick="post('/api/friend-outing')" ${!g.legal.includes(6)||g.camp_training!==false||busy||watching?'disabled':''}>塔可外出第${g.outing_stage+1}次</button>`:'');
 el('islandInfo').textContent=positionsPending?'请先处理事件，岛屿训练预览将在处理后显示。':g.done?'练习已结束。':g.final_shop?'等待完成终局技能购买。':g.ura_stage?'URA阶段不能使用岛屿训练券；进入时失效 '+(g.ura_expired_tickets??'未知')+' 张。':g.island?'岛屿训练预计：'+gainText(g.island.gains)+' · 技能点 +'+g.island.skill+' · 开拓点 +'+g.island.pioneer+' · 训练失败率：未提供 · '+trainingConditionText(g.island):'岛屿训练券 '+g.ticket+' 张；本回合不可用或尚未获得。';
 el('cards').innerHTML=(positionsPending||!Array.isArray(g.cards)?[]:g.cards).map(c=>{const card=currentSupportCard(g,c);if(!c||typeof c!=='object'||Array.isArray(c))return '<div class="card">支援卡名称未收录 · 卡标题未收录'+supportCardRawDetails(c)+'</div>';return `<div class="card"><div class="row"><span class="name">${escapeRaw(card.name)}${c.hint_mark?' ！':''}</span>${c.shiny?'<span class="rainbow">彩虹</span>':''}</div><div class="sub">［${escapeRaw(card.title)}］</div><div class="row sub"><span>${c.rarity} Lv${c.level} · ${c.type===5?'友人':names[c.type]}</span><span>${c.position<0?'本回合不在场':c.position===5?'海之家':names[c.position]} · 羁绊${c.bond_now}</span></div><div class="bar"><span style="width:${c.bond_now}%"></span></div><details><summary>当前卡片练习值</summary><p class="sub">部分字段为近似或来源未核实，不能据此认定台服真值。</p><div class="detail">友情${c.friendship} · 训练${c.training} · 干劲${c.motivation} · 初始羁绊${c.bond} · 擅长${c.specialty}<br>训练基础加成：${c.bonus.map((n,i)=>n?(i===5?'技能点':names[i])+'+'+n:'').filter(Boolean).join('、')||'无'}<br>比赛${c.race} · 粉丝${c.fans} · 提示等级${c.hint_lv} · 提示率${c.hint_rate}<br>初始属性：${gainText(c.initial)}${c.wisdom_heal?'<br>智力彩虹回复+5（不再乘固有）':''}${c.type===5?friendCardEffectsHTML(c):''}</div></details>${supportCardRawDetails(c)}</div>`}).join('');
}

function reportNumber(v){return typeof v==='number'&&Number.isFinite(v)?String(v):'未知'}
function reportCount(v){return Number.isSafeInteger(v)&&v>=0?String(v):'未知'}
function reportStatusText(data){
 const owner=data?.report_job_id;
 const observed=typeof trainingObserved!=='undefined'&&trainingObserved&&typeof data?.game_id==='string'&&data.game_id&&trainingObserved.game_id===data.game_id?trainingObserved:null;
 const current=observed?.job_id??data?.training_job_id;
 if(typeof owner!=='string'||!owner)return '报告归属未知，完成状态未核对。';
 if(typeof current==='string'&&current&&current!==owner)return '先前报告，完成状态未核对。';
 if(observed?.job_id!==owner||!['completed','failed'].includes(observed.status))return '报告完成状态未核对。';
 if(data.report.status!==undefined&&data.report.status!==observed.status)return '报告与任务状态不一致，完成状态未核对。';
 return observed.status==='completed'?'报告状态：已完成。':'报告所属任务：已失败；旧模型保留。';
}
function reportHistoryHTML(history){
 if(!Array.isArray(history)||history.length===0||history.length>200||!Array.from(history).every(v=>typeof v==='number'&&Number.isFinite(v)))return '<p id="historyStatus" class="sub">逐局分数历史：未知（缺失或数据无效）。</p>';
 const scale=Math.max(1,...history.map(Math.abs));
 const points=history.map((value,i)=>[history.length===1?300:i*600/(history.length-1),45-40*(value/scale)]);
 const plotted=points.map(([x,y])=>`${x.toFixed(2)},${y.toFixed(2)}`).join(' ');
 const dot=points.length===1?`<circle cx="${points[0][0].toFixed(2)}" cy="${points[0][1].toFixed(2)}" r="3" fill="#27765b"/>`:'';
 return `<h3>训练逐局分数历史</h3><svg id="chart" viewBox="0 0 600 90" role="img" aria-label="训练逐局部分练习分"><polyline points="${plotted}" fill="none" stroke="#27765b" stroke-width="2"/>${dot}</svg><p id="historyStatus" class="sub">服务端记录的逐局部分练习分；不等同台服评分或真实收益。</p><details><summary>查看逐局分数</summary><ol id="historyScores">${history.map((value,i)=>`<li>第 ${i+1} 局：${esc(String(value))}</li>`).join('')}</ol></details>`;
}
function reportPairedText(paired){
 const labels={known_partial_score_improved:'已知部分练习分提升',known_partial_score_declined:'未提升（已知部分练习分下降）',no_known_partial_score_change:'未提升（已知部分练习分无变化）'};
 const valid=paired&&typeof paired==='object'&&!Array.isArray(paired)&&typeof paired.conclusion==='string'&&Object.prototype.hasOwnProperty.call(labels,paired.conclusion)&&typeof paired.mean_after_minus_before==='number'&&Number.isFinite(paired.mean_after_minus_before);
 return '留出样本配对结论：'+(valid?labels[paired.conclusion]+'；服务端平均差值 '+String(paired.mean_after_minus_before):'未知（结论或差值缺失、无效）')+'。仅为留出样本的部分练习分，不代表统计显著性、完整评分或真实收益。';
}
function renderTrainingReport(data) {
 const r=data?.report;
 if(!r||typeof r!=='object'||Array.isArray(r)){el('report').innerHTML='<p class="muted">还没有训练报告。</p>';renderTraceList(null,data?.report_job_id);return}
 const ev=r.evaluation, seeds=ev?.seed_sets?.evaluation_game, policies=ev?.seed_sets?.evaluation_policy;
 const validSeeds=Array.isArray(seeds)&&seeds.length>0&&seeds.every(Number.isSafeInteger)&&new Set(seeds).size===seeds.length&&Array.isArray(policies)&&policies.length===seeds.length&&policies.every(Number.isSafeInteger)&&new Set(policies).size===policies.length&&!seeds.some(x=>policies.includes(x));
 const groups=[['random','乱点'],['simple','简单规则'],['before','训练前'],['after','训练后']];
 const cards=groups.map(([key,label])=>{const v=r[key]&&typeof r[key]==='object'?r[key]:{}, d=v.score_distribution&&typeof v.score_distribution==='object'?v.score_distribution:{};const samples=Array.isArray(v.samples)?v.samples:null;const failure=samples&&samples.every(x=>x&&typeof x.failed==='boolean')?samples.filter(x=>x.failed).length:null;const unknown=samples&&samples.every(x=>Array.isArray(x?.score_coverage?.unknown))?samples.filter(x=>x.score_coverage.unknown.length>0).length:null;return `<div class="score"><span>${esc(label)}</span><strong>${esc(reportNumber(v.mean))}</strong><span class="sub">完成 ${esc(reportCount(v.practice_finished))}/${esc(reportCount(v.episodes))} · 目标达标 ${esc(reportCount(v.goals_passed))}/${esc(reportCount(v.episodes))}<br>分布 最小 ${esc(reportNumber(d.min))} / 中位 ${esc(reportNumber(d.median))} / 最大 ${esc(reportNumber(d.max))}<br>失败局 ${esc(reportCount(failure))} · 含未知技能评分局 ${esc(reportCount(unknown))}<br>模型版本：${esc(v.model&&typeof v.model==='object'?JSON.stringify(v.model):'未知')}</span></div>`}).join('');
 const trace=r.trace_recording==='not_recorded'?'紧凑报告：逐局轨迹未记录。':r.trace_recording==='recorded'?'报告标明已记录逐局轨迹。':'逐局轨迹记录状态未知。';
 const status=reportStatusText(data);
 const note=typeof r.note==='string'?r.note:'未知';
 el('report').innerHTML=`<p><b id="reportStatus">${esc(status)}</b> ${esc(trace)}</p><p id="pairedConclusion" class="sub">${esc(reportPairedText(ev?.paired))}</p>${r.failure?'<p>失败详情：'+esc(traceValue(r.failure))+'</p>':''}<div class="scores">${cards}</div><p class="sub">训练局 ${esc(reportCount(r.episodes))} · 耗时 ${esc(reportNumber(r.seconds))} 秒 · 种子 ${esc(reportNumber(r.seed))} · 相性 ${esc(reportNumber(r.affinity))}。留出种子数：${validSeeds?esc(seeds.length):'未知'}；环境种子：${validSeeds?esc(seeds.join('、')):'未知'}；策略种子：${validSeeds?esc(policies.join('、')):'未知'}。比赛按第1名计算；评分、赛事和结局奖励仅为练习估计。</p>${reportHistoryHTML(r.history)}<details><summary>训练说明</summary><p class="sub">${esc(note)}</p></details>`;
 const attribution=reportAttribution(data);if(attribution)el('report').innerHTML+='<p class="sub">'+esc(attribution)+'</p>';
 renderTraceList(r,data.report_job_id);
}
