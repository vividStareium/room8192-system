// The terminal read is independent of training actions, the shop and the room journal.
let cupRead=null;

function cupLine(parent,tag,text){
 const node=document.createElement(tag);node.textContent=text;parent.append(node);return node;
}
function cupDetails(parent,title){
 const details=document.createElement('details');cupLine(details,'summary',title);parent.append(details);return details;
}
function cupTime(value){return value.toFixed(2)+' 秒'}

function validCupTimes(t){
 const finite=n=>Number.isFinite(n)&&n>0;
 const p=t.preset;
 if(t.schema!=='six-card-japan-cup-timing/v2'||t.engine?.physics_profile!=='tokyo-2400-senko-phase2-first-quarter/1'||
    p?.preset_id!=='japan-cup-balanced-gates-v2'||
    p.player_id!=='chrono-genesis'||p.race_instance_id!==101901||p.race_id!==1019||p.course_id!==10606||
    p.race_number!==11||p.race_type!==9||p.field_size!==18||p.track!=='东京'||p.distance_m!==2400||p.surface!=='草'||
    p.direction!=='左'||p.season!=='秋'||p.time_of_day!=='白天'||p.weather!=='晴'||p.going!=='良'||
    p.style!=='先行'||p.motivation!=='普通'||!Array.isArray(p.opponents)||p.opponents.length!==17)return false;
 if(t.objective!=='-mean_raw_seconds'||!Array.isArray(t.samples)||t.samples.length!==36||!finite(t.mean_raw_seconds)||
    !finite(t.mean_scaled_seconds)||t.score!==-t.mean_raw_seconds)return false;
 if(!['raw','scaled'].every(clock=>['p10','median','p90'].every(stat=>finite(t[stat+'_'+clock+'_seconds']))))return false;
 const frames=[1,1,2,2,3,3,4,4,5,5,6,6,7,7,7,8,8,8],gates=[new Set(),new Set()];
 const player=t.samples[0]?.player_id;
 if(player!=='chrono-genesis')return false;
 for(const s of t.samples){
  if(!s||s.player_id!==player||!Number.isInteger(s.player_index)||s.player_index<0||s.player_index>=18||
     !Number.isInteger(s.seed)||s.seed<240001||s.seed>240036||!Number.isInteger(s.gate_number)||
     s.gate_number<1||s.gate_number>18||s.horse_number!==s.gate_number||s.frame_number!==frames[s.horse_number-1]||
     !Array.isArray(s.quarter_windows)||!finite(s.raw_seconds)||!finite(s.finish_time_scaled)||
     !Number.isInteger(s.rank)||s.rank<1||s.rank>18)return false;
  gates[Math.floor((s.seed-240001)/18)].add(s.gate_number);
 }
 const seeds=new Set(t.samples.map(s=>s.seed));
 const mean=prop=>t.samples.reduce((sum,s)=>sum+s[prop],0)/36;
 return seeds.size===36&&gates.every(block=>block.size===18)&&
  Math.abs(t.mean_raw_seconds-mean('raw_seconds'))<1e-6&&Math.abs(t.mean_scaled_seconds-mean('finish_time_scaled'))<1e-6;
}

const cupFinishedLog='练习房结算完成；比赛和粉丝为练习假设或估计，未知项保留。';

function cupFinishedProduct(game){
 return game?.done===true&&game.failed===false&&!game.final_shop&&!game.planning&&!game.turn_in_progress&&
  !game.event&&Array.isArray(game.log)&&game.log.includes(cupFinishedLog)&&Array.isArray(game.skills);
}
function cupSettlementReceipt(data,timing,unavailable){
 const learned=data.game.skills;
 const coverage=timing?.skill_coverage;
 const candidate=coverage?.rows;
 const aligned=Array.isArray(candidate)&&candidate.length===learned.length&&
  candidate.every((row,i)=>row?.name===learned[i]&&typeof row.status==='string'&&row.status&&typeof row.reason==='string');
 const source=aligned?candidate:learned.map(name=>({name,status:'unknown_evidence',reason:unavailable}));
 const raceCount=Array.isArray(timing?.samples)?timing.samples.length:0;
 const submittedIds=new Set((timing?.export?.native_input?.skills||[]).map(row=>row.id));
 const accepted=new Set(['global','partial','approximate']);
 const excluded=new Set(['global','not_applicable','replaced','duplicate']);
 const byStatus=Object.create(null),backlog=Object.create(null);
 const counts=(table,id,submitted)=>{
  const value=submitted?table?.[id]:null;
  return Number.isInteger(value)&&value>=0&&value<=raceCount?value:null;
 };
 const rows=source.map((row,index)=>{
  const submitted=aligned&&accepted.has(row.status)&&submittedIds.has(row.id);
  byStatus[row.status]=(byStatus[row.status]||0)+1;
  if(!excluded.has(row.status))(backlog[row.status]??=[]).push(index);
  return {...row,id:row.id??null,level:row.level??null,kind:row.kind??null,source:row.source??null,
   submitted,activation_races:counts(coverage?.activation_races_by_id,row.id,submitted),
   span_races:counts(coverage?.span_races_by_id,row.id,submitted)};
 });
 const receipt={schema:'jc-settlement-skill-coverage/v1',game_id:data.game_id,state_revision:data.state_revision,
  evidence_status:aligned?'recorded':'unavailable',race_count:raceCount,rows,backlog,
  provenance:{native_input_sha256:timing?.export?.native_input_sha256??null,catalog:coverage?.catalog??null},
  summary:{learned:rows.length,submitted:submittedIds.size,statuses:byStatus,
   missing_activation_rows:rows.filter(row=>row.submitted&&row.activation_races===null).length,
   missing_span_rows:rows.filter(row=>row.submitted&&row.span_races===null).length,
   backlog_rows:Object.values(backlog).reduce((total,indices)=>total+indices.length,0)}};
 if(!aligned)receipt.diagnostics={expected_learned:[...learned],candidate_rows:Array.isArray(candidate)?candidate:null};
 return receipt;
}

function cupDownload(parent,timing,audit){
 const label=timing?.status==='ok'?'导出成品与计时结果（JSON）':'导出结算技能覆盖（JSON）';
 const button=cupLine(parent,'button',label);button.type='button';button.id='cupExport';
 button.onclick=()=>{
  const payload=timing?{...timing,settlement_skill_coverage:audit}:{settlement_skill_coverage:audit};
  const json=JSON.stringify(payload,null,2);
  if(token&&json.includes(token)){el('japanCupStatus').textContent='导出内容包含房间令牌，已停止下载。';return}
  const url=URL.createObjectURL(new Blob([json],{type:'application/json;charset=utf-8'}));
  const a=document.createElement('a');a.href=url;a.download=timing?.export?'japan-cup-finished.json':'practice-finished-skill-coverage.json';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
 };
}
function cupCoverage(parent,t,audit){
 const rows=audit.rows;
 const counts=t.skill_coverage?.counts;
 if(counts)cupLine(parent,'p','成品记录 '+counts.learned+' 项已学技能，提交模拟 '+counts.submitted+' 项（近似支持 '+counts.approximate+' 项、部分支持 '+counts.partial+' 项）。');
 const details=cupDetails(parent,'成品数据与技能覆盖');
 cupLine(details,'p','已学 '+audit.summary.learned+' 项 · 需复核 '+audit.summary.backlog_rows+' 项。');
 const stats=t.export?.display_stats;
 if(stats)cupLine(details,'p',['速度','持久力','力量','意志力','智力'].map((s,i)=>
  s+' '+(stats[['speed','stamina','power','guts','wisdom'][i]]??'未知')).join(' · '));
 const apt=t.export?.aptitudes;
 if(apt)cupLine(details,'p','本场适性 · 草地 '+(apt['草地']??'未知')+' · 中距离 '+(apt['中距离']??'未知')+
  ' · 前列 '+(apt['前列']??'未知')+' · 固有 Lv'+(t.export.unique_level??'未知'));
 if(!Array.isArray(rows)){cupLine(details,'p','技能覆盖明细不可用。');return}
 cupLine(details,'p','逐项记录 '+rows.length+' 项。成功映射的技能仍须满足发动条件。');
 const list=document.createElement('ul');details.append(list);
 const statuses={global:'已映射至 Global 技能',approximate:'近似支持',partial:'部分支持',not_applicable:'固定赛况不适用',
  replaced:'已由进化技能替代',duplicate:'重复项',unknown_id:'ID 未确定',identity_conflict:'技能身份有冲突',
  missing_engine_data:'模拟器缺少数据',unsupported_effect:'不支持该效果',unsupported_condition:'不支持该条件',
  unknown_evidence:'覆盖待核'};
 for(const row of rows){
  const name=row.name||row.display_name||row.skill_name||'名称待核';
  const traces=Number.isInteger(row.activation_races)?'玩家发动 '+row.activation_races+'/'+audit.race_count+' 场':'';
  const spans=Number.isInteger(row.span_races)?'有持续区间 '+row.span_races+'/'+audit.race_count+' 场':'';
  const conditions=(row.per_draw_conditions||[]).map(k=>({post_number:'枠号',horse_number:'马号',gate_number:'闸位'}[k]||k));
  cupLine(list,'li',[name,statuses[row.status]||row.status,row.id!=null?'ID '+row.id:'',row.level!=null?'Lv'+row.level:'',
    conditions.length?'按当场'+conditions.join('、')+'判定':'',traces,spans,
    row.original_id!=null?'原技能 ID '+row.original_id:'',row.superseded_by!=null?'被 ID '+row.superseded_by+' 取代':'',
    row.reason].filter(Boolean).join(' · '));
 }
}
function validCupTimingVersion(t,version){
 if(version==='legacy')return !t.engine?.descriptor_sha256;
 const engine=t.engine,data=engine?.data_sha256;
 const digest=value=>typeof value==='string'&&/^[0-9a-f]{64}$/.test(value);
 return typeof version==='string'&&version==='candidate:'+engine?.descriptor_sha256&&
  digest(engine?.descriptor_sha256)&&typeof engine.native_profile==='string'&&engine.native_profile.length>0&&
  digest(engine.candidate_manifest_sha256)&&digest(engine.native_sha256)&&digest(engine.database_sha256)&&
  data?.['master_sim.db']===engine.database_sha256&&digest(data?.['alpha_selected.json'])&&
  t.export?.native_input&&typeof t.export.native_input==='object'&&!Object.hasOwn(t.export.native_input,'rival');
}

function drawCupResult(parent,t,audit){
 const metrics=document.createElement('div');metrics.className='scores cup-clocks';parent.append(metrics);
 for(const [clock,label] of [['raw','个人平均原始过线用时 · 主成绩'],['scaled','个人模拟结算表平均用时']]){
  const box=document.createElement('div');box.className=clock==='raw'?'score after':'score';metrics.append(box);
  cupLine(box,'span',label);
  cupLine(box,'strong',cupTime(t['mean_'+clock+'_seconds'])).id='cupMean'+clock;
  cupLine(box,'small','中位 '+cupTime(t['median_'+clock+'_seconds'])+' · 10%–90% 分位 '+
   cupTime(t['p10_'+clock+'_seconds'])+'–'+cupTime(t['p90_'+clock+'_seconds']));
 }
 cupLine(parent,'p','玩家与固定 17 名合成参考对手同场。每组 18 场独立洗牌，两组共 36 场，1–18 号闸各跑两次，包括 5、7、8、9 号闸。各成品共用同一闸位表和比赛种子。');
 const clocks=cupDetails(parent,'计时口径与模拟边界');
 cupLine(clocks,'p','主成绩取玩家穿过终点的原始物理秒，越短越好。目标值为其平均数的负值（'+t.score.toFixed(2)+'）。');
 const coef=t.engine?.finish_time_coef;
 cupLine(clocks,'p','结算表时钟先按时间系数'+(Number.isFinite(coef)?' '+Number(coef.toFixed(4)):'')+'换算。若冠军换算用时超出赛道参考范围，模拟器会对全场用时作相同平移；这一步不改变原始过线秒。两栏都取玩家自己的时间。');
 cupLine(clocks,'p','场次 11 · 实例 101901 · 赛事 1019 · 赛道 10606'+
  ' · 练习赛类型 '+t.preset.race_type+'。对手是固定合成阵容，结果反映本地社区模型；台服实测精度尚未建立。');
 for(const note of t.limitations||[])if(typeof note==='string')cupLine(clocks,'p',note);
 if(t.engine?.native_sha256&&t.preset?.gate_schedule_sha256)
  cupLine(clocks,'p','本次使用的计时程序 '+t.engine.native_sha256.slice(0,12)+' · 闸位表 '+t.preset.gate_schedule_sha256.slice(0,12)+'。完整哈希随成品一起导出。');
 if(t.engine?.descriptor_sha256){
  const engine=t.engine,data=engine.data_sha256;
  cupLine(clocks,'p','已核验新版数据 · '+engine.native_profile+' · 描述符 '+engine.descriptor_sha256.slice(0,12)+
   ' · 清单 '+engine.candidate_manifest_sha256.slice(0,12)+' · 主库 '+data['master_sim.db'].slice(0,12)+
   ' · 技能补录 '+data['alpha_selected.json'].slice(0,12)+'。');
  if(t.timing_is_estimate===true)cupLine(clocks,'p','本局有近似、部分或缺项，详细依据见技能覆盖。');
 }
 const field=cupDetails(parent,'查看固定合成对手');
 cupLine(field,'p','下列五维按速度、持久力、力量、意志力、智力排列。各场玩家插入所抽闸位，参考对手保持相对顺序。');
 const list=document.createElement('ul');field.append(list);
 for(const runner of t.preset.opponents){
  const tier={standard:'标准档',strong:'强化档',high:'高配档'}[runner.tier]||runner.tier;
  const style={1:'逃',2:'先行',3:'差行',4:'追込'}[runner.style]||runner.style;
  cupLine(list,'li',[runner.name||runner.reference_id||'合成对手',tier,style,runner.stats?.join(' / ')].filter(Boolean).join(' · '));
 }
 cupCoverage(parent,t,audit);
 const samples=cupDetails(parent,'36 场个人马号、枠号、闸位与冲线记录');samples.className='cup-samples';
 cupLine(samples,'p','种子 240001–240036。马号为当场参赛编号，枠号为分组编号，闸位为起跑位置。闸位抽签与赛内随机过程分开。');
 const table=document.createElement('table');samples.append(table);
 const head=table.createTHead().insertRow();
 for(const s of ['种子','马号','枠号','闸位','个人名次','原始过线','模拟结算表'])cupLine(head,'th',s);
 const body=table.createTBody();
 for(const s of t.samples){
  const tr=body.insertRow();
  for(const x of [s.seed,s.horse_number,s.frame_number,s.gate_number,s.rank,cupTime(s.raw_seconds),cupTime(s.finish_time_scaled)])cupLine(tr,'td',x);
 }
 cupDownload(parent,t,audit);
}
function renderJapanCup(data,retryAfter=null){
 const panel=el('japanCup');if(!panel)return;
 const g=data?.game;
 const timingEligible=!!(g&&data.pool_user_room===true&&data.configuration?.schema==='practice-config.user-island.v1');
 const finished=cupFinishedProduct(g);
 const visible=finished||(timingEligible&&g.final_shop);
 panel.classList.toggle('hidden',!visible);
 const status=el('japanCupStatus'),result=el('japanCupResult');
 if(!visible){if(cupRead){cupRead=null;result.replaceChildren()}return}
 el('japanCupTitle').textContent=timingEligible?'日本杯 · 成品赛道成绩':'成品技能覆盖';
 status.previousElementSibling.classList.toggle('hidden',!timingEligible);
 if(data.state_revision<advisorSeenRevision){
  cupRead=null;result.replaceChildren();status.textContent='练习局已更新，请刷新后查看当前成品。';return;
 }
 if(!finished){
  cupRead=null;result.replaceChildren();
  status.textContent='确认终局技能购买并结束练习后，使用最终已学技能计算用时。';return;
 }
 if(typeof data.game_id!=='string'||!Number.isSafeInteger(data.state_revision))return;
 const timingVersion=data.japan_cup_timing_version??'legacy';
 const key=(timingEligible?'japan-cup-balanced-gates-v2/phase2-first-quarter-1/':'settlement/')+
  timingVersion+'/'+data.game_id+'/'+data.state_revision;
 if(cupRead?.key===key)return;
 const record={key};cupRead=record;
 const drawUnavailable=(reason,timing=null)=>{
  const audit=cupSettlementReceipt(data,timing,reason);
  result.replaceChildren();
  cupCoverage(result,timing||{},audit);
  cupDownload(result,timing,audit);
 };
 if(!timingEligible){
  status.textContent='成品已结算 · 当前练习房没有日本杯计时回执。';
  drawUnavailable('当前练习房没有逐项计时覆盖；保留已学技能，覆盖和触发待核。');return;
 }
 status.textContent='正在核对成品并读取 36 次本地比赛用时…';
 drawUnavailable('本局逐项计时覆盖尚待回执。');
 const identity={game_id:data.game_id,state_revision:data.state_revision};
 if(Number.isInteger(retryAfter))identity.retry_after=retryAfter;
 const current=()=>cupRead===record&&state?.game_id===identity.game_id&&state?.state_revision===identity.state_revision&&
  (state?.japan_cup_timing_version??'legacy')===timingVersion;
 fetch('/api/japan-cup-finish',{cache:'no-store',signal:AbortSignal.timeout(180000),headers:{'X-Room-Token':token,'X-Advisor-Snapshot':JSON.stringify(identity)}})
 .then(async response=>{
  const reply=await response.json();if(!current())return;
  if(!response.ok)throw Error(reply.error||'无法读取成品计时。');
  if(reply.game_id!==identity.game_id||reply.state_revision!==identity.state_revision||
     (reply.timing_version??'legacy')!==timingVersion)throw Error('计时回执与当前成品或版本不一致。');
  const t=reply.timing;
  if(t?.status==='unavailable'){
   status.textContent='成绩暂不可用 · '+(t.reason||t.error_code||'原因未知');
   drawUnavailable(t.reason||'已学技能的逐项计时覆盖不可用。',t);
   if(reply.can_retry&&Number.isInteger(reply.attempt)){
    const retry=cupLine(result,'button','核对本地组件后重试');retry.type='button';
    retry.onclick=()=>{if(current()){cupRead=null;renderJapanCup(state,reply.attempt)}};
   }
   return;
  }
  if(t?.status!=='ok'||!validCupTimes(t)||!validCupTimingVersion(t,timingVersion))
   throw Error('计时回执不完整，或时钟及数据版本不一致，无法报告成绩。');
  status.textContent='成品已结算 · 36 次个人冲线。'+(state.six_card_advisor?'V1/V2/V3 的原目标为已知育成评价':'自选牌组的已知育成评价')+
   (Number.isFinite(state.game.score)?'，本局 '+state.game.score+' 分。':'。');
  result.replaceChildren();
  drawCupResult(result,t,cupSettlementReceipt(data,t,'计时报告缺少同序的技能覆盖明细。'));
 }).catch(e=>{
  if(!current())return;
  status.textContent='成绩暂不可用 · '+(e.name==='TimeoutError'?'读取超时。':e.message);
  drawUnavailable('计时回执未通过核对；保留已学技能。');
  const retry=cupLine(result,'button','重新读取本局回执');retry.type='button';
  retry.onclick=()=>{if(current()){cupRead=null;renderJapanCup(state)}};
 });
}
