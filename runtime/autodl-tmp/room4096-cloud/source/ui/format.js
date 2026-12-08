// Shared display labels, translation, escaping, and value formatting.
const names=['速度','持久力','力量','意志力','智力'];
const actions=[...names,'休息','外出','比赛','岛屿训练'];
const facilityNames=names.map(x=>x+'设施').concat('海之家');
const uraLabels={training_preliminary:'URA预赛前训练',preliminary:'URA预赛',training_semifinal:'URA半决赛前训练',semifinal:'URA半决赛',training_final:'URA决赛前训练',final:'URA决赛'};

function rankSource(source){return ({user_first_assumption:'练习默认第1名',manual:'手动提供',caller_reported:'调用方提供',two_runner_simulation:'历史练习记录'})[source]||'未知'}
function sampleFans(value){return value && typeof value==='object' && typeof value.sample_estimate==='number' && Number.isFinite(value.sample_estimate) ? String(value.sample_estimate) : '未知'}

const translations={"それでも過去に学べることはありそうだよ":"即使如此，似乎也能从过去学到东西","【続報】レーストーク禁止チャレンジ！":"【后续报道】禁止谈论比赛挑战！","『徒然、歴史語り』~偉大な先達編~":"《闲谈历史》～伟大的先辈篇～","譲れない想いがあったからこそ、だな":"正因为有无法让步的心愿吧","クロノがしっかり者だからこそ、だな":"正因为创世很可靠吧","『いろいろ動物レース』面白かったな":"《各种动物比赛》很有趣啊","自分なりに作ればいいんじゃない？":"按照自己的方式创作不就好了？","ペンネーム使ってるくらいだもんな":"毕竟连笔名都用上了","クロノはレース場が大好きなんだな":"创世真的很喜欢赛场啊","他のレース場も案内してあげたいな":"还想带你看看其他赛场","俺にとって君はレース史の先生だな":"对我来说，你就是比赛历史的老师","お願いします、返してください！":"拜托了，请还给我！","重いけど鍛えられそうなシューズ":"虽然重但能锻炼的鞋","買うまでのワクワクも楽しいよな":"买到之前的期待也很快乐","きっと素晴らしい記事になるぞ！":"一定能写成很棒的报道！","レビューって半分賭けじゃん？":"评价有一半像在碰运气吧？","まずは1本タイムを計ってみる":"先计时跑一次","いつもと違う場所でジョギング":"换个地方慢跑","軽くて速く走れそうなシューズ":"轻便、看起来能跑得快的鞋","今日買いに行く時間作ろうか？":"今天抽时间去买吗？","褒めたりないくらいだけど……":"怎么夸都不够……","みんなとの神社、楽しかった？":"和大家一起去神社开心吗？","まるでカメラ同好会みたいだな":"简直像摄影同好会","他にどこか寄りたい場所ある？":"还有别的地方想去吗？","ウサギとカメの動くボールペン":"兔子和乌龟会动的圆珠笔","お揃いではなく記念撮影をする":"不买同款，拍张纪念照","ああ、一生懸命調べてみるよ！":"好，我会努力调查！","スマホって時間泥棒じゃん？":"手机是时间小偷吧？","楚々たるも、ときどき熱烈に":"温婉有礼，偶尔热烈","質のよいシューズがいいかも":"也许选双好鞋比较好","トレーニング教本がよさそう":"训练教材似乎不错","さすがに食べすぎじゃない？":"这是不是吃得太多了？","【号外】衝撃の事実発覚！":"【号外】惊人事实曝光！","【特報】衝撃の事実発覚！":"【特报】惊人事实曝光！","走らない日だけつけるとか":"只在不跑步的日子使用","1人で走りたかったんだな":"原来是想一个人跑啊","超越憧憬（憧れを越えて）":"超越憧憬","飞跃的预感（飛躍の予感）":"飞跃的预感","燃やせ！エクササイズ！":"燃烧吧！运动！","そして歴史を創る一瞬を":"以及创造历史的瞬间","おいでよ、東京レース場":"欢迎来到东京赛场","本番に備えるだけだな！":"只要为正式比赛做好准备了！","その時は服も白くしよう":"到时候衣服也换成白色吧","色が変わるの楽しみだな":"期待颜色改变啊","その写真、見てみたいな":"真想看看那张照片","……疲れちゃったかな？":"……是不是累了？","夏合宿（2年目）終了":"第二年夏季合宿结束","夏合宿（3年目）終了":"第三年夏季合宿结束","情けは人のためならず":"善待他人终有回报","クロ⇛シロクロニクル":"黑⇛白编年史","ファインダーを覗いて":"透过取景器","弧線のプロフェッサー":"弧线专家","すごく力強かったぞ！":"非常有力量！","オシャレな缶のお菓子":"精美铁盒装的点心","2人で行くこの花道":"两人同行的花道","すげー娘はすげーし":"厉害的马娘就是厉害","素敵な♪ライブ日和":"美妙的♪演出日","素敵な♪レース日和":"美妙的♪比赛日","ライター×ライター":"作家×作家","踏んだり蹴ったり？":"祸不单行？","無理しないようにな":"别太勉强自己","夏合宿（2年目）":"第二年夏季合宿","距離感とかあるし":"毕竟要把握距离感","素敵な♪練習日和":"美妙的♪训练日","教えてやろうか？":"要我教你吗？","助けてやろうか？":"需要我帮忙吗？","ときめきシューズ":"心动的鞋子","思い出クローバー":"回忆的三叶草","てのひらに歴史を":"掌中的历史","私の本命だけ……":"只有我最看好的……","パスファインダー":"开拓者","中距離コーナー◯":"中距离弯道○","長距離コーナー◯":"長距離彎道○","位置取り押し上げ":"前驅取位","ポジションセンス":"取位天賦","中距離コーナー◎":"中距离弯道◎","別の活用法を探す":"寻找别的使用方法","体力が付きそうだ":"看来能锻炼体力","焦らなくていいよ":"不用着急","長距離コーナー◎":"长距离弯道◎","長距離コーナー○":"长距离弯道○","しとやかな足取り":"优雅的步伐","中距離コーナー○":"中距离弯道○","輝き追いかけて":"追逐光辉","自分アゲてーし":"想让自己兴奋起来","問題児たちの王":"问题儿童之王","ダンスレッスン":"舞蹈课","あの鉛筆が……":"那支铅笔……","スタミナキープ":"保持体力","スピードスター":"速度之星","ラッキーセブン":"幸运七","巧みなステップ":"巧妙步伐","よーし乗った！":"好，我接受挑战！","東京レース場◯":"东京赛场○","大井レース場◯":"大井赛场○","川崎レース場◯":"川崎赛场○","コーナー巧者◯":"弯道灵巧○","コーナー回復◯":"彎道回復○","イグニッション":"點火","コーナー巧者○":"弯道灵巧○","先行コーナー○":"前列弯道○","先行コーナー◎":"前列弯道◎","いつかの標的":"曾经的目标","生徒会役員！":"学生会成员！","歴史を食せ！":"品尝历史！","お大事に！":"要保重！","無茶は厳禁！":"不要勉强！","夜ふかし気味":"有点熬夜","大いなる一歩":"伟大的一步","ハヤテ一文字":"一字疾风","活路を拓く！":"开辟道路！","テンポアップ":"加快节奏","垂れウマ回避":"避开力竭赛马娘","抜け出し準備":"准备突围","先行ためらい":"使前列遲疑","差しのコツ◯":"居中的訣竅○","差し切り体勢":"居中超前姿勢","切り替え上手":"擅長切換","手伝おうか？":"需要帮忙吗？","自力で頑張る":"靠自己努力","教えてもらう":"请她教我","懇願はしない":"不恳求","最終コーナー":"最后弯道","ラストの直線":"最后直线","Uma娘ラボ":"Uma娘实验室","ペースアップ":"加速步调","揺るがぬ信念":"坚定的信念","新年の抱負":"新年抱负","戦場の心得":"战场心得","あぁ、友情":"啊，友情","あぁ、故郷":"啊，故乡","選択肢なし":"无选项","練習上手◯":"练习上手○","逸る足取り":"急切的步伐","夏ウマ娘◯":"夏赛马娘○","秋ウマ娘◯":"秋赛马娘○","逃げ直線◯":"領頭直線○","別腹タンク":"第二體力條","外差し準備":"準備外側超前","尻尾上がり":"豎起尾巴","会心の一歩":"自信的一步","飛躍の予感":"飞跃的预感","春ウマ娘○":"春赛马娘○","春ウマ娘◎":"春赛马娘◎","秋ウマ娘○":"秋赛马娘○","秋ウマ娘◎":"秋赛马娘◎","池の覇者":"池塘的霸主","选择なし":"无选项","太り気味":"容易发胖","好転一息":"好转一息","左回り◯":"逆时针○","右回り◯":"順時針○","右回り○":"顺时针○","右回り◎":"顺时针◎","まき直し":"重整态势","水と油":"水与油","名指導":"名指导","切れ者":"聪明伶俐","かく乱":"扰乱","先駆け":"先鋒","急ぎ足":"疾行","初詣":"新年参拜","孤狼":"孤狼","・":"·"};
const displayNames={'scenario_ending':'无人岛结局','tucker_ending':'塔可结局','final_evaluation':'最后一次评价大成功','all_evaluations':'五次评价均大成功','reference':'参考结果','partial':'部分已知','conflict':'来源有分歧','unknown':'未知','ineligible':'不符合条件','already_settled':'已结算','source_selected':'已选择来源','approximate':'近似估计','known':'已知','sample_estimate':'样本估计','Ending eligibility and community condition remain unverified; candidates are mutually exclusive.':'结局资格及社区条件未核实，候选奖励互斥。','Community conditional reference, not an observed event; source conditions differ and eligibility is unverified.':'社区条件仅供参考，来源条件有差异，结局资格未经核实。'};
const displayText=x=>{let s=String(x);if(Object.hasOwn(displayNames,s))return displayNames[s];s=s.replace(/先行直線[○◯◎]|先行直线[○◯◎]|前列直線[○◯◎]|前列直线[○◯◎]/g,m=>'前列直线'+(m.endsWith('◎')?'◎':'○'));for(const [from,to] of Object.entries(translations))s=s.split(from).join(to);return s};
const escapeRaw=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const esc=x=>displayText(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const statusNames={known:'已知',partial:'部分已知',conflict:'来源有分歧',source_selected:'已选择来源',unknown:'未知',approximate:'近似估计',sample_estimate:'样本估计',reference:'参考结果',ineligible:'不符合条件',already_settled:'已结算',qualification_unknown:'前序资格未知，奖励未发放',known_pass:'前序比赛已按练习规则通过',qualified_assumption:'按练习规则假定通过',not_qualified:'未获得资格',pending:'待处理',passed:'达标',failed:'未达标'};
const statusText=x=>Object.hasOwn(statusNames,x)?statusNames[x]:'状态待确认';
displayNames.reporter_ending='记者结局';
statusNames.community_reference_practice='练习社区参考';
statusNames.reference_estimate='参考估计';
const endingName=x=>Object.hasOwn({scenario_ending:1,tucker_ending:1,reporter_ending:1},x)?displayNames[x]:'结局待确认';
function endingLine(r){
 const recognized=Object.hasOwn(statusNames,r.status)&&Object.hasOwn({scenario_ending:1,tucker_ending:1,reporter_ending:1},r.event);
 const award=recognized?(r.applied===true?'已按参考发放':r.applied===false?'未结算 / 未发放':'是否发放未知'):'是否发放未知';
 const reporter=r.event==='reporter_ending';
 // The bounded race projection and row formatter use these for unavailable values.
 const unknownSources=['','未知','[非 JSON 值]','[非 JSON 数值]','[缺失或非数据属性]','[深度超限或循环，已省略]'];
 const hasSources=reporter&&Array.isArray(r.sources)&&r.sources.length>0&&
  r.sources.every(s=>typeof s==='string'&&!unknownSources.includes(s.trim()));
 const source=reporter?(hasSources?' · 来源见原文':' · 来源 未知')+' · 争议 '+(r.boundary_40==='community_disputed'?'40边界有争议':'未知')+' · 台服适用未知':'';
 return `<div>${esc(endingName(r.event))} · 状态 ${esc(statusText(r.status))} · 规则 ${esc(endingRuleText(r.rule))} · ${award} · ${esc(endingNote(r.note))}${source}</div>`+(hasSources?traceRaw('记者结局来源原文',r.sources):'');
}
const endingRuleText=x=>Object.hasOwn({final_evaluation:1,all_evaluations:1},x)?displayNames[x]:'未选择或规则待确认';
const endingNote=x=>Object.hasOwn(displayNames,x)?displayNames[x]:typeof x==='string'&&/[\u3400-\u9fff]/.test(x)?x:'结局资格及奖励条件尚待确认。';
const qualificationText=r=>r.ura_prior_qualification!==undefined?'前序资格：'+statusText(r.ura_prior_qualification)+'；本场资格：'+statusText(r.ura_qualification):'粉丝门槛：'+(r.fan_qualification===true?'估计达标':r.fan_qualification===false?'估计未达标':'未知')+'；其他出赛资格未知';

function gainText(gains){return gains.map((n,i)=>n?names[i]+' +'+n:'').filter(Boolean).join(' · ')||'五项属性不变'}

function percentText(value){if(typeof value!=='number'||!Number.isFinite(value))return '';const shown=Math.round(value*1000)/10;return '约'+shown+'%'}

function traceValue(value){if(value===undefined||value===null)return '未知';return typeof value==='object'?JSON.stringify(value):String(value)}
function traceObj(v){return v&&typeof v==='object'&&!Array.isArray(v)?v:{}}
function traceText(v){return v===null||v===undefined?'未知':typeof v==='object'?'（详见展开数据）':String(v)}
function traceRaw(label,value){return `<details><summary>${esc(label)}</summary><pre data-exact-raw style="white-space:pre-wrap;overflow-wrap:anywhere">${escapeRaw(value===undefined?'未知':JSON.stringify(value,null,2)??'未知')}</pre></details>`}

// Fixed source keys; display only.
const conditionLabels={'なまけ癖':'懒散','懒散':'懒散','懶散':'懒散','太り気味':'容易发胖','夜ふかし気味':'有点熬夜','切れ者':'聪明伶俐','練習上手◯':'练习上手○','練習上手◎':'练习上手◎','練習下手':'练习下手','練習ベタ':'练习下手','练习下手':'练习下手','幸运体质':'幸运体质','幸運体質':'幸运体质','幸運體質':'幸运体质'};
const lazinessKeys=['なまけ癖','懒散','懶散'];
const conditionName=x=>typeof x==='string'&&Object.hasOwn(conditionLabels,x)?conditionLabels[x]:'状态未知';
function skillSourceProjection(name){return typeof projectSkillName==='function'?projectSkillName('skill_source_key',{namespace:'skill_prices_canonical_alias',source_key:name},name):{status:'unknown',display:'名称未收录'}}
const hintName=name=>skillSourceProjection(name).display;
// Learned/score names may carry an explicit current evolution candidate.
// Never recover an ID from a name or from the evolution rule catalog.
function learnedSkillProjection(name,g){
 const unknown={status:'unknown',display:'名称未收录'},matches=[];
 const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
 const ev=g?.evolution;
 if(Array.isArray(ev?.candidates))for(const row of ev.candidates)if(object(row)&&row.target_name===name)matches.push({row,valid:ev.version===1&&ev.history_status==='known'});
 // The fixed scorer's unique owner is separate from ordinary and numeric IDs.
 if(name==='Weaving History'){
  const score=g?.score_breakdown,unique=score?.unique,ordinary=score?.ordinary;
  const fields=['name','learned','stars','initial_level','level_delta','level','value','status'];
  if(!object(unique)||Object.keys(unique).length!==fields.length||!fields.every(key=>Object.hasOwn(unique,key)))return unknown;
  const {learned,stars,initial_level,level_delta,level,value,status}=unique;
  if(unique.name!==name||stars!==5||initial_level!==3||!Number.isSafeInteger(level_delta)||
     level_delta<0||g.unique_level_delta!==level_delta||level!==Math.min(6,initial_level+level_delta))return unknown;
  if(!Array.isArray(g.skills)||!Array.from(g.skills).every(skill=>typeof skill==='string'&&skill.length>0))return unknown;
  const occurrences=g.skills.filter(skill=>skill===name).length;
  if(learned===true){
   if(occurrences!==1||status!=='community_estimate'||!Number.isSafeInteger(value)||value<=0)return unknown;
  }else if(learned!==false||occurrences!==0||status!=='not_learned'||value!==null)return unknown;

  // Other sources claiming this spelling make the learned/score context ambiguous.
  if(!Array.isArray(ev?.candidates)||!Array.from(ev.candidates).every(row=>
     object(row)&&typeof row.target_name==='string'&&row.target_name.trim())||matches.length)return unknown;
  if(!object(ordinary)||[ordinary.counted,ordinary.details,ordinary.missing_aptitudes,ordinary.chain_conflicts]
      .some(rows=>!object(rows)||Object.hasOwn(rows,name))||
     !Array.isArray(ordinary.unknown_skills)||ordinary.unknown_skills.includes(name)||
     Object.values(ordinary.details).some(row=>[row?.members,row?.raw_members]
         .some(members=>Array.isArray(members)&&members.includes(name))))return unknown;
  if(!Number.isSafeInteger(ordinary.known_subtotal)||!Number.isSafeInteger(score.known_skill)||
     score.known_skill-ordinary.known_subtotal!==(value??0)||typeof projectSkillName!=='function')return unknown;
  return projectSkillName('skill_content',{namespace:'content_unified_skill_id',skill_id:'weaving-history'},name);
 }
 if(!matches.length)return skillSourceProjection(name);
 if(matches.length!==1||!matches[0].valid||!Array.isArray(g?.skills)||!g.skills.includes(name))return unknown;
 const row=matches[0].row,id=x=>typeof x==='string'&&/^[0-9]+$/.test(x);
 if(!id(row.original_id)||!id(row.target_id)||row.original_id===row.target_id||typeof row.original_name!=='string'||!row.original_name.trim()||typeof name!=='string'||!name.trim()||!['character','scenario'].includes(row.kind)||Object.hasOwn(row,'source_name')&&row.source_name!==name)return unknown;
 if(typeof projectNumericSkillName!=='function'||projectNumericSkillName(row.original_id,row.original_name).status!=='known')return unknown;
 return projectNumericSkillName(row.target_id,name);
}
const skillNameHTML=(name,g)=>'<span class="skill-name">'+escapeRaw(learnedSkillProjection(name,g).display)+'</span>';
function unknownSkillRawDetails(values,label='未收录技能原文',g){
 const raw=(Array.isArray(values)?values:[]).filter(name=>typeof name==='string'&&learnedSkillProjection(name,g).status!=='known');
 return raw.length?'<details><summary>'+escapeRaw(label)+'</summary><span data-exact-raw>'+raw.map(escapeRaw).join('、')+'</span></details>':'';
}
function conditionDisplayList(values){const seen=new Set();return (Array.isArray(values)?values:[]).filter(x=>{const key=lazinessKeys.includes(x)?'laziness':x;if(seen.has(key))return false;seen.add(key);return true}).map(conditionName)}

// Local UI diagnostic namespace. Exact source literals only, never business IDs
// or fragments found inside an arbitrary server diagnostic.
const errorDisplayLexicon=Object.freeze({namespace:'practice-ui-error-literal/v1',knownEnglish:Object.freeze({
 'Operation pending; query before writing.':'操作待核对；请先查询结果，再进行写入。',
 'Operation pending':'操作待核对。',
 'Durable business route is not ready':'持久操作接口尚未就绪。',
 'Operation failed; terminal result verified.':'操作失败；终态结果已核验。',
 'Current state unavailable':'当前状态不可用。',
 'state unavailable':'当前状态不可用。',
 'State revision changed':'状态版本已变化。',
 'Room identity unavailable':'房间身份不可用。',
 'Room identity changed':'房间身份已变化。',
 'Room identity changed before submission':'提交前房间身份已变化。',
 'Durable operation capability or room identity unavailable':'持久操作能力或房间身份不可用。',
 'Durable operation capability unavailable':'持久操作能力不可用。',
 'Invalid pending operation':'待核对操作记录无效。',
 'Unsupported operation number':'操作数值格式不受支持。',
 'Unsupported operation body':'操作内容格式不受支持。',
 'Operation digest unavailable':'操作摘要不可用。',
 'Operation state malformed':'操作状态格式无效。',
 'Sensitive operation body cannot be saved':'操作内容含敏感字段，无法保存。',
 'Plan body invalid':'设施计划内容无效。',
 'Race body invalid':'比赛操作内容无效。',
 'Purchase body invalid':'技能购买内容无效。',
 'Evolution body invalid':'进化操作内容无效。',
 'Business identity invalid':'业务操作身份无效。',
 'Evolution receipt unknown':'进化回执未知。',
 'Evolution state unknown':'进化状态未知。',
 'Purchase receipt unknown':'技能购买回执未知。',
 'Clinic result revision unknown':'医疗结果版本未知。',
 'Operation status or identity unknown':'操作状态或身份未知。',
 'Business route validator not ready':'业务操作校验接口尚未就绪。',
 'Error state could not be verified':'失败结果的状态无法核验。',
 'Operation state could not be verified':'操作状态无法核验。',
 'Pending operation changed':'待核对操作记录已变化。',
 'Pending operation could not be cleared':'待核对操作记录无法清除。',
 'Unsupported operation route':'操作接口不受支持。',
 'Non-JSON number':'诊断数据包含非有限数值。',
 'Non-JSON value':'诊断数据包含不支持的值。',
 'Non-JSON object':'诊断数据对象格式不支持。',
 'Sparse array':'诊断数据数组含缺项。',
 'Sparse or extended array':'诊断数据数组含缺项或额外字段。',
 'Operation identity or revision unknown':'操作身份或版本未知。',
 'Operation ID unavailable':'操作标识不可用。',
 'Pending operation save failed; not sent':'待核对操作记录保存失败；未发送。',
 'Scoped operation requires typed result':'该操作需要明确类型的结果。',
 'readback mismatch':'保存内容回读不一致。'
})});
// Exact existing caller prefixes keep their pending/unknown protection meaning.
const errorDisplayPrefixes=Object.freeze([
 '普通操作结果未知，保护保留，不会重发；刷新页面再次查询。',
 '普通操作结果未知；保护保留，刷新页面查询。',
 '技能购买结果未知，保护记录保留。','技能购买结果待核对。',
 '进化结果未知，不会重发。','进化结果待核对，不会重发。',
 '设施提交结果待核对，不会重发。',
 '继续结果未知，原任务保护记录保留。','结束结果未知，保护记录保留。',
 '操作结果未知；不会自动重发，请刷新并核对。 ',
 '状态已变化；已尝试刷新，请重新核对。 ',
 '设施计划未提交：'
]);
function projectErrorDisplay(message){
 const unknown='错误说明未收录；原始诊断见详情。';
 if(typeof message!=='string'){
  // Do not call arbitrary toString/toJSON/getters on a diagnostic object.
  const type=typeof message,raw=['number','boolean','bigint','symbol'].includes(type)?String(message):message===null?'空值':type==='undefined'?'未提供':type==='function'?'非字符串诊断（函数）':'非字符串诊断（对象）';
  return {display:'错误信息格式未知；请展开原始诊断核对。',raw};
 }
 const known=errorDisplayLexicon.knownEnglish;
 if(Object.hasOwn(known,message))return {display:known[message],raw:null};
 const prefix=errorDisplayPrefixes.find(value=>message.startsWith(value));
 const remainder=prefix?message.slice(prefix.length):message;
 if(prefix&&Object.hasOwn(known,remainder))return {display:prefix+known[remainder],raw:null};
 // Preserve Chinese prose and the existing ID abbreviation. Unknown foreign
 // text, mixed diagnostics, markup and controls remain exact only in details.
 const chinese=text=>/[\u3400-\u9fff]/.test(text)&&!/[A-Za-z\u3040-\u30ff<>\u0000-\u001f\u007f]/.test(text.replace(/\bID\b/g,''));
 if(chinese(message))return {display:message,raw:null};
 return {display:(prefix||'')+unknown,raw:message};
}
