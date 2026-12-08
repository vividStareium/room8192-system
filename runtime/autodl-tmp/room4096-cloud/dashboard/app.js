(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const placeholder = "—";
  const integerFormat = new Intl.NumberFormat("zh-CN");
  const timeFormat = new Intl.DateTimeFormat("zh-CN", {
    hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
  });
  const runStates = new Map([
    ["running", ["运行中", "live"]], ["active", ["运行中", "live"]],
    ["starting", ["启动中", "live"]], ["resuming", ["恢复中", "live"]],
    ["ready", ["就绪", "neutral"]], ["idle", ["空闲", "neutral"]],
    ["paused", ["已暂停", "warning"]], ["pausing", ["等待本轮结束", "warning"]],
    ["pause_requested", ["等待本轮结束", "warning"]],
    ["skill_paused", ["技能维护暂停", "warning"]],
    ["stopped", ["已停止", "neutral"]], ["completed", ["已完成", "neutral"]],
    ["failed", ["训练失败", "error"]], ["error", ["训练异常", "error"]],
    ["low_disk", ["磁盘空间不足", "warning"]], ["seed_range_exhausted", ["Seed 已用尽", "warning"]],
  ]);
  const phases = [
    { id: "sampling", label: "对局采样", keys: ["sampling", "cpu_sampling", "cpu_sample", "sample", "collect", "collecting", "cpu采样"] },
    { id: "update", label: "PPO 更新", keys: ["update", "updating", "gpu_update", "gpu_updating", "ppo_update", "training_finalize", "gpu更新"] },
    { id: "evaluate", label: "整理成绩", keys: ["evaluate", "evaluating", "evaluation", "eval", "head_to_head", "head_to_head_eval", "holdout", "同场评估"] },
    { id: "save", label: "保存", keys: ["save", "saving", "checkpoint", "checkpointing", "commit", "committing", "保存"] },
  ];

  const timingRows = [
    { id: "preflight", label: "预检" },
    { id: "initial_checkpoint", label: "初始检查点", detail: true },
    { id: "freeze_write", label: "写入冻结配置", detail: true },
    { id: "rollout", label: "Rollout 采样" },
    { id: "rollout_worker_simulation", label: "环境推进（Worker 累计）", detail: true },
    { id: "rollout_worker_features", label: "候选特征（Worker 累计）", detail: true },
    { id: "rollout_worker_inference", label: "策略前向（Worker 累计）", detail: true },
    { id: "rollout_worker_terminal", label: "终局计时（Worker 累计）", detail: true },
    { id: "rollout_worker_encode", label: "轨迹去重、编码与压缩（Worker 累计）", detail: true },
    { id: "rollout_tail_wait", label: "最后三局完成跨度（墙钟）", detail: true },
    { id: "rollout_archive", label: "主进程归档（墙钟）", detail: true },
    { id: "trajectory_prepare", label: "轨迹准备" },
    { id: "ppo_prepare", label: "PPO 准备" },
    { id: "old_cpu64", label: "旧策略 CPU64 回放" },
    { id: "old_cpu64_pack", label: "回放分块拼接", detail: true },
    { id: "old_cpu64_forward", label: "回放模型前向", detail: true },
    { id: "old_cpu64_check", label: "回放校验与汇总", detail: true },
    { id: "device_setup", label: "设备设置" },
    { id: "parameter_upload", label: "参数上传" },
    { id: "dml_optimize", label: "DML 优化" },
    { id: "pack_upload", label: "小批次打包与上传", detail: true, optimizer: true },
    { id: "forward_loss", label: "前向与损失", detail: true, optimizer: true },
    { id: "backward", label: "反向传播", detail: true, optimizer: true },
    { id: "device_sync", label: "设备同步", detail: true, optimizer: true },
    { id: "adam", label: "Adam 更新", detail: true, optimizer: true },
    { id: "readback_export", label: "读回与导出" },
    { id: "ppo_total", label: "PPO 合计", total: true },
    { id: "checkpoint_diagnostics", label: "检查点与诊断小计" },
    { id: "checkpoint", label: "检查点", detail: true },
    { id: "checkpoint_serialize", label: "检查点序列化与封存", detail: true },
    { id: "checkpoint_verify", label: "检查点校验", detail: true },
    { id: "diagnostics", label: "诊断", detail: true },
    { id: "batch_receipt", label: "写入批次回执", detail: true },
    { id: "final_checkpoint_validation", label: "最终检查点校验", detail: true },
    { id: "final_checkpoint_publication", label: "最终检查点发布", detail: true },
    { id: "skill_maintenance", label: "技能维护" },
    { id: "round_total", label: "全轮合计（至提交）", total: true },
    { id: "training_wall", label: "训练小计（旧回执）", detail: true },
    { id: "orchestrator_wall", label: "编排耗时（旧回执，至提交准备）", detail: true },
  ];

  const profileMessages = new Map([
    ["pending", "Room trial 将连续训练。"],
    ["active", "训练配置已核验。"],
    ["unavailable", "Room trial 配置暂不可用。"],
  ]);

  const pauseButton = $("pause");
  const resumeButton = $("resume");
  const workersInput = $("resume-workers");
  const episodesInput = $("resume-episodes");
  const blasThreadsInput = $("resume-blas-threads");
  const gpuOptionBatchInput = $("resume-gpu-option-batch");
  const ppoBatchSizeInput = $("resume-ppo-batch-size");
  const ppoEpochsInput = $("resume-ppo-epochs");
  const resumeInputs = [workersInput, episodesInput, blasThreadsInput, gpuOptionBatchInput, ppoBatchSizeInput, ppoEpochsInput];
  const editedInputs = new Set();
  const statsPanel = $("round-stats");
  const timingViewButton = $("phase-timings-view");
  let token = validToken(document.querySelector('meta[name="training-token"]')?.content);
  let snapshot = null;
  let connected = false;
  let statusRequest = null;
  let actionInProgress = false;
  let lastLog = null;
  let lastPhaseTimings = null;
  let showCommittedTimings = false;
  let completedStatsRound = null;
  let statsRequest = null;

  function validToken(value) {
    return typeof value === "string" && value.trim() && value !== "__TRAINING_TOKEN__" ? value : "";
  }

  function text(value) {
    return typeof value === "string" && value.trim() ? value : "";
  }

  function key(value) {
    return text(value).trim().toLowerCase().replace(/[\s-]+/g, "_");
  }

  function isCount(value) {
    return Number.isSafeInteger(value) && value >= 0;
  }

  function count(value) {
    return isCount(value) ? integerFormat.format(value) : placeholder;
  }

  function seconds(value, digits = 3) {
    return Number.isFinite(value) ? value.toFixed(digits) : placeholder;
  }

  function put(id, value) {
    const element = $(id);
    if (element.textContent !== value) element.textContent = value;
  }

  function showMessage(id, message) {
    put(id, message);
    $(id).hidden = !message;
  }

  function statusLabel() {
    const current = text(snapshot?.status);
    const [label, tone] = runStates.get(key(current)) ?? [current || "状态未知", "neutral"];
    if (!connected) return ["连接中断", "error"];
    if (snapshot.pause_requested === true && tone === "live") return ["等待本轮结束", "warning"];
    return [label, tone];
  }

  function renderHeader() {
    const [label, tone] = statusLabel();
    $("run-pill").dataset.tone = tone;
    put("run-status", label);
  }

  function renderProgress(data, plan) {
    const phase = key(data.phase);
    const status = key(data.status);
    const activePhase = status === "running" && phase === "trained" ? "evaluate" : phase;
    const index = phases.findIndex((stage) => stage.keys.includes(activePhase));
    const completedRound = (status === "paused" || status === "idle") && phase === status
      && isCount(data.round) && data.round > 0 && data.round === data.rounds_completed;
    phases.forEach((stage, i) => {
      const element = $("phase-" + stage.id);
      element.dataset.state = completedRound || i < index ? "done" : "waiting";
      if (!completedRound && i === index) element.setAttribute("aria-current", "step");
      else element.removeAttribute("aria-current");
    });
    const otherPhases = new Map([
      ["planned", "准备中"], ["training", "训练中"], ["trained", "更新已完成"],
      ["paused", "已暂停"], ["idle", "空闲"], ["ready", "就绪"],
      ["skill_maintenance", "技能维护"],
    ]);
    put("phase-label", phases[index]?.label ?? otherPhases.get(phase) ?? (text(data.phase) || placeholder));
    put("round", count(data.round));
    put("rounds-completed", count(data.rounds_completed));
    put("next-seed", count(data.next_seed));

    const live = data.live_timing;
    const liveRound = status === "running" && isCount(data.round) && isCount(data.rounds_completed)
      && data.round > data.rounds_completed;
    const elapsed = liveRound && live?.round === data.round ? live.elapsed_seconds : null;
    const wholeSeconds = recordedDuration(elapsed) ? Math.floor(elapsed) : null;
    const durationStat = $("duration-stat");
    if (isCount(wholeSeconds)) {
      durationStat?.setAttribute("title", "自本轮训练尝试开始");
      put("duration-label", "本轮已运行");
      put("duration", count(Math.floor(wholeSeconds / 60)) + " 分 " + String(wholeSeconds % 60).padStart(2, "0") + " 秒");
    } else {
      durationStat?.removeAttribute("title");
      const durations = [
        ["本轮耗时", data.round_elapsed_seconds],
        ["运行耗时", data.elapsed_seconds ?? data.duration_seconds],
        ["最近训练耗时", data.report?.training?.wall_seconds],
      ];
      const [label, duration] = durations.find(([, value]) => recordedDuration(value)) ?? ["本轮耗时", null];
      const preparing = liveRound && Object.hasOwn(data, "live_timing");
      put("duration-label", preparing ? "本轮耗时" : label);
      put("duration", preparing ? (data.phase === "training_finalize" ? "正在收尾" : "准备中")
        : duration === null ? placeholder : seconds(duration, 1) + " 秒");
    }

    const { sampled, total } = data;
    const measurable = isCount(sampled) && isCount(total) && total > 0 && sampled <= total;
    const progress = $("sample-progress");
    progress.hidden = !measurable;
    if (measurable) {
      progress.max = total;
      progress.value = sampled;
    }
    put("sample-count", isCount(sampled) || isCount(total) ? count(sampled) + " / " + count(total) : placeholder);

    put("workers", count(plan.workers));
    put("episodes", count(plan.episodes));
    put("ppo-batch-size", count(data.ppo_batch_size));
    put("ppo-epochs", count(data.ppo_epochs));
    const device = plan.device;
    put("device", text(device) || text(device?.effective) || text(device?.requested) || text(device?.backend) || placeholder);
  }

  // Derived offline from the committed report after checking state.report.sha256:
  // 78b3186deb21d820f0f107042c77eac7c1465ac8c6d39dc860ffc5f08c09faa7. The status API exposes the aggregate pins below.
  const committedRoundFallback = {
    round: 6,
    schema: "jc-auto-training-round/v1",
    objective: "minimize_mean_raw_seconds_on_complete_36_race_panel",
    roles: {
      baseline: { mean: 118.930502626631, expected: 118.71222869886292 },
      current: { mean: 119.15226009156969, expected: 118.82211108671294 },
      best: { mean: 118.69927559958565, expected: 118.31978771752783 },
      previous: { mean: 118.89865562650893, expected: 118.64301363958252 },
    },
    matchPins: {
      schema: "jc-auto-head-to-head-summary/v1",
      group_sha256: "63a9617419f023d8357a3514590a1839dc33b19750e8adbc130bbb4c592f0673",
      profile_sha256: "172efb36e6ac54238d69c0f6681f6ab93cf252ebd39a1b62cd6d25d80b29da82",
      rival_target_id: "fixed-rival:43e536f456bfb0377b3fdcc5fe4619e7153207acd35f9f76f39fc81bbed22733",
      finished: 4,
      sample_count: 144,
      player_mean_raw_seconds: 119.1443222893609,
      rival_mean_raw_seconds: 114.7216329574585,
      mean_gap_seconds: 4.422689331902398,
    },
    match: {
      player_expected_best_of_three_raw_seconds: 118.87579599354004,
      rival_expected_best_of_three_raw_seconds: 114.68458900849025,
      expected_best_of_three_gap_seconds: 4.191206985049789,
      scored_careers: 4,
    },
  };

  function matchesCommittedPanel(data, match) {
    const pinned = committedRoundFallback;
    const report = data.report;
    return report?.round === pinned.round && data.rounds_completed === pinned.round
      && report.schema === pinned.schema && report.objective === pinned.objective
      && Object.entries(pinned.roles).every(([role, { mean }]) => report[role]?.summary?.mean_raw_seconds === mean)
      && Object.entries(pinned.matchPins).every(([key, value]) =>
        report.current?.head_to_head?.[key] === value && match?.[key] === value);
  }

  let preferredMatch = null;

  function applyPreferredMatch(point) {
    preferredMatch = point;
    put("trained-time", seconds(point.trained));
    put("reference-time", seconds(point.reference));
    const gap = Number((point.trained - point.reference).toFixed(3));
    put("match-gap", (gap > 0 ? "+" : "") + seconds(gap));
    $("match-gap").dataset.tone = gap < 0 ? "faster" : gap > 0 ? "slower" : "";
    const source = point.source === "training_match" ? "更新前采样 · 训练同场"
      : point.source === "holdout_exam" ? "旧四场考卷同场" : "同场";
    showMessage("match-careers", "第 " + count(point.round) + " 轮 · " + source + " · 优选 " + count(point.selected) + "/" + count(point.eligible));
    $("match-record").hidden = !point.result;
    put("wins", count(point.result?.wins));
    put("losses", count(point.result?.losses));
    put("ties", count(point.result?.ties));
    put("match-samples", point.result ? "优选同场实测 · " + count(point.result.total) + " 场"
      : "第 " + count(point.round) + " 轮缺少逐场胜平负");
  }

  function renderMetrics(data) {
    const report = data.report;
    const latest = data.latest_preferred && racePoint(data.latest_preferred);
    if (latest) {
      if (latest.result || !preferredMatch?.result || preferredMatch.round !== latest.round ||
          preferredMatch.source !== latest.source || preferredMatch.selected !== latest.selected ||
          preferredMatch.eligible !== latest.eligible || Math.abs(preferredMatch.trained - latest.trained) > 1e-10 ||
          Math.abs(preferredMatch.reference - latest.reference) > 1e-10) preferredMatch = latest;
    } else if (preferredMatch && preferredMatch.round !== data.rounds_completed) preferredMatch = null;
    if (!preferredMatch) {
      const match = data.head_to_head ?? report?.current?.head_to_head ?? report?.head_to_head;
      const fallback = matchesCommittedPanel(data, match) ? committedRoundFallback : null;
      const matchMetric = (key, isValid = Number.isFinite) =>
        isValid(match?.[key]) ? match[key] : fallback?.match[key];
      put("trained-time", seconds(matchMetric("player_expected_best_of_three_raw_seconds")));
      put("reference-time", seconds(matchMetric("rival_expected_best_of_three_raw_seconds")));
      const gap = matchMetric("expected_best_of_three_gap_seconds");
      const roundedGap = Number.isFinite(gap) ? Number(gap.toFixed(3)) : null;
      put("match-gap", (roundedGap > 0 ? "+" : "") + seconds(roundedGap));
      $("match-gap").dataset.tone = roundedGap < 0 ? "faster" : roundedGap > 0 ? "slower" : "";
      const careers = matchMetric("scored_careers", isCount);
      showMessage("match-careers", isCount(careers) ? "计分育成 " + count(careers) + " 局" : "");
      $("match-record").hidden = ![match?.wins, match?.losses, match?.ties].some(isCount);
      put("wins", count(match?.wins));
      put("losses", count(match?.losses));
      put("ties", count(match?.ties));
      const races = match?.sample_count ?? match?.total_races;
      put("match-samples", "单场实测战绩" + (isCount(races) ? " · " + count(races) + " 场" : ""));
    } else {
      applyPreferredMatch(preferredMatch);
    }

    const match = data.head_to_head ?? report?.current?.head_to_head ?? report?.head_to_head;
    const fallback = matchesCommittedPanel(data, match) ? committedRoundFallback : null;
    for (const role of Object.keys(committedRoundFallback.roles)) {
      const expected = report?.[role]?.summary?.expected_best_of_three_raw_seconds;
      const value = Number.isFinite(expected) ? expected : fallback?.roles[role].expected;
      put(role + "-time", seconds(value));
    }
  }

  function recordedDuration(value) {
    return Number.isFinite(value) && value >= 0;
  }

  function legacyPhaseTimings(report) {
    const training = report?.training;
    const { wall_seconds: wall, collect_seconds: collect, ppo_seconds: ppo } = training ?? {};
    const legacy = new Map([
      ["rollout", collect], ["ppo_total", ppo], ["training_wall", wall],
      ["orchestrator_wall", report?.orchestrator_wall_seconds],
    ]);
    if (Array.isArray(report?.group_time)) {
      for (const entry of report.group_time) {
        const group = key(entry?.group);
        if (entry?.cached === true || !recordedDuration(entry?.wall_seconds)) continue;
        if (group === "skill_maintenance" && entry.wall_seconds > 0) {
          legacy.set(group, entry.wall_seconds);
        } else if (group === "train" && !recordedDuration(wall)) {
          legacy.set("training_wall", entry.wall_seconds);
        }
      }
    }
    return legacy;
  }

  function phaseTimingView(data) {
    const { report, live_timing: live, committed_timing: committed } = data;
    const completed = [data.rounds_completed, report?.round, committed?.round].find(isCount) ?? 0;
    const current = [data.round, live?.round].find(isCount) ?? completed;
    const hasTimingFeed = Object.hasOwn(data, "live_timing") || Object.hasOwn(data, "committed_timing");
    const liveRound = hasTimingFeed && current > completed;
    const showLive = liveRound && (!showCommittedTimings || !completed);
    const round = showLive ? current : completed;
    const payload = showLive ? live : committed;
    const legacy = !showLive && completed > 0 && (report?.round ?? completed) === completed
      ? legacyPhaseTimings(report) : new Map();
    const measured = payload?.round === round ? payload.phase_seconds : null;
    const values = new Map([
      ...[...legacy].filter(([, value]) => recordedDuration(value)),
      ...timingRows.flatMap(({ id }) => recordedDuration(measured?.[id]) ? [[id, measured[id]]] : []),
    ]);
    if (values.get("skill_maintenance") === 0) values.delete("skill_maintenance");
    if (!showLive && data.resident_timing) {
      values.delete("orchestrator_wall");
      values.delete("round_total");
    }
    if (values.has("round_total")) values.delete("orchestrator_wall");
    if (values.has("checkpoint") && values.has("diagnostics")) {
      const subtotal = values.get("checkpoint") + values.get("diagnostics");
      if (recordedDuration(subtotal)) values.set("checkpoint_diagnostics", subtotal);
    }
    return { round, current, completed, liveRound, showLive, values };
  }

  function renderPhaseTimings(data) {
    const window = data.timing_window;
    showMessage("timing-window", window
      ? `第 ${window.first}–${window.last} 轮 · 实际平均 ${seconds(window.wall_mean, 1)} 秒/轮（${window.includes_commit === false ? "普通轮训练，不含保存和提交" : "含保存和提交"}） · 采样 ${seconds(window.rollout_mean, 1)} 秒/轮 · PPO ${seconds(window.ppo_mean, 1)} 秒/轮`
      : "");
    const { round, current, completed, liveRound, showLive, values } = phaseTimingView(data);
    if (!liveRound) showCommittedTimings = false;
    if (timingViewButton) {
      timingViewButton.hidden = !liveRound || !completed;
      put("phase-timings-view", showLive
        ? "查看上一完成轮次 · 第 " + count(completed) + " 轮"
        : "返回当前轮次 · 第 " + count(current) + " 轮");
    }
    const roundLabel = showLive ? "当前" : "最近完成";
    showMessage("phase-timings-round", round > 0 ? roundLabel + " · 第 " + count(round) + " 轮" : "");

    const rows = timingRows
      .filter(({ id, optimizer }) => values.has(id) && (!optimizer || values.has("dml_optimize")))
      .map((row) => ({ ...row, duration: values.get(row.id) }));

    $("phase-timings").hidden = !rows.length;
    $("phase-timings-empty").hidden = !!rows.length;
    const signature = JSON.stringify(rows.map(({ id, duration }) => [id, duration]));
    if (signature === lastPhaseTimings) return;
    $("phase-timings").replaceChildren(...rows.map(renderTimingRow));
    lastPhaseTimings = signature;
  }

  function renderTimingRow({ id, label, duration, detail, total }) {
    const row = document.createElement("div");
    row.dataset.phase = id;
    row.className = total ? "timing-total" : detail ? "timing-detail" : "timing-stage";
    const term = document.createElement("dt");
    term.textContent = label;
    const actual = document.createElement("dd");
    actual.className = "phase-actual";
    actual.textContent = seconds(duration, 2) + " 秒";
    row.append(term, actual);
    return row;
  }

  function renderRoundStats(cohorts) {
    for (const group of ["train"]) {
      const cohort = cohorts?.[group];
      const skill = cohort?.skill_score;
      const selection = cohort?.selection;
      const selected = selection?.selected_count;
      const eligible = selection?.eligible_count;
      const hasSelection = isCount(selected) && isCount(eligible) && selected <= eligible;
      const hasSelectedHorses = hasSelection && selected > 0;
      const prefix = "stats-" + group + "-";
      showMessage(prefix + "selection", hasSelection
        ? "入选 / 合格 " + count(selected) + " / " + count(eligible)
        : (cohort ? "暂无优选统计" : ""));
      const legacySuffix = cohort && !hasSelection ? "（原组）" : "";
      put(prefix + "count", isCount(cohort?.selected_attribute_count)
        ? "入选五维样本 " + count(cohort.selected_attribute_count) + " / " + count(selected)
        : "可用五维" + legacySuffix + " " + count(cohort?.count));
      for (const metric of ["speed", "stamina", "power", "guts", "wisdom"]) {
        put(prefix + metric, hasSelectedHorses ? seconds(cohort?.averages?.[metric], 1) : placeholder);
      }
      put(prefix + "skill", hasSelectedHorses ? seconds(skill?.mean, 1) : placeholder);
      const notes = [];
      if (isCount(skill?.selected_count)) notes.push("入选计分样本 " + count(skill.selected_count));
      else if (isCount(skill?.count)) notes.push("计分样本" + legacySuffix + " " + count(skill.count));
      if (isCount(skill?.selected_partial_count)) notes.push("入选部分计分 " + count(skill.selected_partial_count));
      else if (isCount(skill?.partial_count)) notes.push("部分计分" + legacySuffix + " " + count(skill.partial_count));
      showMessage(prefix + "skill-count", notes.join(" · "));
      renderSkillPurchases(group, cohort, selected);
      renderCardSelections(group, cohort, selected);
    }
  }

  function renderCountList(statusId, listId, payload, selected, { emptyLabel, fallbackLabel, noItemsLabel }) {
    const status = $(statusId);
    const list = $(listId);
    if (!status || !list) return;
    list.replaceChildren();
    const observed = payload?.observed_count;
    if (!isCount(observed) || !Array.isArray(payload?.items) || !isCount(selected)) {
      status.textContent = fallbackLabel;
      return;
    }

    const items = payload.items.filter((item) => text(item?.name) && isCount(item?.count));
    const complete = observed === selected && items.length === payload.items.length;
    const prefix = isCount(payload?.source_round) ? "最近已提交第 " + count(payload.source_round) + " 轮 · " : "";
    const coverage = prefix + (complete ? "已核验 " + count(observed) + " / " + count(selected) + " 匹配样本"
      : "部分数据 " + count(observed) + " / " + count(selected) + " 匹配样本");
    if (items.length) {
      for (const item of items) {
        const row = document.createElement("li");
        const name = document.createElement("span");
        const total = document.createElement("span");
        name.textContent = item.name;
        total.textContent = "× " + count(item.count);
        row.append(name, total);
        list.append(row);
      }
      status.textContent = coverage + (complete ? "" : " · 清单可能不完整");
    } else if (complete && observed === 0) {
      status.textContent = selected === 0 ? "本组没有入选样本" : emptyLabel;
    } else if (complete) {
      status.textContent = emptyLabel;
    } else {
      status.textContent = coverage + " · " + noItemsLabel;
    }
  }

  function renderSkillPurchases(group, cohort, selected) {
    const suffix = group === "train" ? "train" : "evaluation";
    renderCountList("skill-purchases-" + suffix + "-status", "skill-purchases-" + suffix + "-list",
      cohort?.skill_purchases, selected, {
        emptyLabel: "已核验：没有技能购买",
        fallbackLabel: "暂无购买记录证据",
        noItemsLabel: "暂无已确认技能项",
      });
  }

  let lastCardCounts = new Map();
  let cardPool = null;
  let cardPoolByKey = new Map();
  let cardPoolRequest = null;
  let lastCardSelections = null;

  function cardProfileKey(card) {
    if (!text(card?.card_id) || !Number.isInteger(card?.level) || card.level <= 0) return null;
    return card.card_id + "@" + card.level;
  }

  function renderCardSelections(group, cohort, selected) {
    const suffix = group === "train" ? "train" : "evaluation";
    const payload = cohort?.card_selections;
    const items = Array.isArray(payload?.items) ? payload.items.map((item) => {
      const card = cardPoolByKey.get(cardProfileKey(item));
      return card ? { ...item, name: poolLabel(card) } : item;
    }) : null;
    if (group === "train") {
      lastCardSelections = { group, cohort, selected };
      lastCardCounts = new Map((items ?? [])
        .filter((item) => cardProfileKey(item) && isCount(item.count))
        .map((item) => [cardProfileKey(item), item.count]));
      renderCardPool();
    }
    renderCountList("card-selections-" + suffix + "-status", "card-selections-" + suffix + "-list",
      items ? { ...payload, items } : payload, selected, {
        emptyLabel: "已核验：没有支援卡选择记录",
        fallbackLabel: "暂无支援卡选择记录",
        noItemsLabel: "暂无已确认支援卡项",
      });
  }

  function poolLabel(card) {
    return card.name + (card.type_label ? " [" + card.type_label + "]" : "") + " Lv" + card.level;
  }

  function renderCardPool() {
    const holder = $("card-pool-groups");
    if (!holder) return;
    if (!cardPool || !Array.isArray(cardPool.cards)) {
      holder.replaceChildren();
      return;
    }
    const sections = [
      ["active", "可选（参与训练）"],
      ["archived", "已归档（暂不参与训练）"],
      ["disabled", "已停用"],
    ];
    const nodes = [];
    for (const [state, title] of sections) {
      const cards = cardPool.cards.filter((card) => card.status === state);
      if (!cards.length) continue;
      const box = document.createElement("section");
      box.className = "pool-group";
      const heading = document.createElement("h4");
      heading.textContent = title + " · " + cards.length + " 张";
      const list = document.createElement("ul");
      for (const card of cards) {
        const row = document.createElement("li");
        row.dataset.status = state;
        const name = document.createElement("span");
        name.textContent = poolLabel(card);
        if (card.locked) {
          const lock = document.createElement("span");
          lock.className = "pool-lock";
          lock.textContent = "固定";
          name.append(lock);
        }
        const used = lastCardCounts.get(cardProfileKey(card));
        const total = document.createElement("span");
        total.className = "pool-count";
        total.dataset.used = isCount(used) && used > 0 ? "true" : "false";
        total.textContent = state === "active" ? "× " + count(used ?? 0) : "—";
        row.append(name, total);
        list.append(row);
      }
      box.append(heading, list);
      nodes.push(box);
    }
    holder.replaceChildren(...nodes);
    put("card-pool-status", "共登记 " + count(cardPool.total) + " 个卡档，其中可选 " + count(cardPool.active_count) + " 张");
  }

  async function refreshCardPool() {
    if (cardPoolRequest) return;
    cardPoolRequest = (async () => {
      try {
        const { response, data } = await readJson("/api/card-pool", AbortSignal.timeout(8000));
        if (!response.ok || !Array.isArray(data?.cards)) throw new Error("HTTP " + response.status);
        cardPool = data;
        cardPoolByKey = new Map(data.cards.map((card) => [cardProfileKey(card), card]));
        if (lastCardSelections) {
          const { group, cohort, selected } = lastCardSelections;
          renderCardSelections(group, cohort, selected);
        } else {
          renderCardPool();
        }
      } catch (error) {
        put("card-pool-status", "卡池读取失败 · " + (error.name === "TimeoutError" ? "请求超时" : error.message));
      } finally {
        cardPoolRequest = null;
      }
    })();
  }

  function drawRoundLabels(chart, rows, xFor, y) {
    const last = rows[rows.length - 1].round;
    const spacing = Math.max(48, 11 * String(last).length + 16);
    let previousX = -Infinity;
    for (const { round } of rows) {
      const x = xFor(round);
      if (round !== last && (x - previousX < spacing || xFor(last) - x < spacing)) continue;
      const label = svgEl("text", { x, y, "text-anchor": "middle" });
      label.textContent = String(round);
      chart.append(label);
      previousX = x;
    }
  }

  function roundStatsMessage(message, tone = "") {
    $("stats-status").dataset.tone = tone;
    put("stats-status", message);
  }

  function hasPreferredPayload(data) {
    return Array.isArray(data?.race_history) &&
      isCount(data.cohorts?.train?.selection?.selected_count);
  }

  function svgEl(name, attributes) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, String(value));
    return element;
  }

  function clearRaceChart(message, tone = "") {
    clearOutcomeChart(message, tone);
    preferredMatch = null;
    if (snapshot) renderMetrics(snapshot);
    $("race-chart")?.removeAttribute("aria-label");
    $("race-chart")?.replaceChildren();
    $("race-chart-details").hidden = true;
    $("race-chart-points")?.replaceChildren();
    const status = $("race-chart-status");
    if (!status) return;
    status.dataset.tone = tone;
    put("race-chart-status", message);
  }

  function clearOutcomeChart(message, tone = "") {
    $("outcomes-chart").replaceChildren();
    $("outcomes-points").replaceChildren();
    $("outcomes-frame").hidden = true;
    $("outcomes-legend").hidden = true;
    $("outcomes-details").hidden = true;
    $("outcomes-status").dataset.tone = tone;
    put("outcomes-status", message);
  }

  function validOutcomes(row) {
    const { source, selected_count: selected, eligible_count: eligible, outcomes } = row;
    if (!["training_match", "holdout_exam"].includes(source) ||
        !isCount(selected) || selected < 1 || !isCount(eligible) || selected > eligible ||
        !Number.isSafeInteger(selected * 36)) return null;
    if (!outcomes || typeof outcomes !== "object" || Array.isArray(outcomes)) return null;
    const { wins, ties, losses, sample_count: total } = outcomes;
    if (![wins, ties, losses, total].every(isCount) || total === 0 ||
        !Number.isSafeInteger(wins + ties + losses) || wins + ties + losses !== total || total !== selected * 36) return null;
    return { wins, ties, losses, total };
  }

  function renderOutcomeChart(history) {
    const rows = [];
    const seen = new Set();
    for (const row of Array.isArray(history) ? history : []) {
      if (!isCount(row?.round) || row.round < 1 || seen.has(row.round)) continue;
      seen.add(row.round);
      rows.push({ round: row.round, source: row.source, result: validOutcomes(row),
        provisional: row.provisional === true, reports: row.report_sha256s });
    }
    rows.sort((a, b) => a.round - b.round);
    const valid = rows.filter(row => row.result);
    if (!valid.length) {
      clearOutcomeChart("暂无有效的优选同场胜平负数据。");
      return;
    }
    const chart = $("outcomes-chart"), list = $("outcomes-points");
    chart.replaceChildren(); list.replaceChildren();
    $("outcomes-frame").hidden = false;
    $("outcomes-legend").hidden = false;
    $("outcomes-details").hidden = false;
    const left = 48, right = 378, top = 18, bottom = 185;
    const first = rows[0].round, last = rows[rows.length - 1].round;
    const xFor = round => first === last ? (left + right) / 2 : left + (round - first) / (last - first) * (right - left);
    const yFor = percent => bottom - percent / 100 * (bottom - top);
    for (const tick of [0, 25, 50, 75, 100]) {
      const y = yFor(tick);
      chart.append(svgEl("line", { x1: left, x2: right, y1: y, y2: y, stroke: "#263640" }));
      const label = svgEl("text", { x: left - 8, y: y + 4, "text-anchor": "end" });
      label.textContent = tick + "%"; chart.append(label);
    }
    drawRoundLabels(chart, rows, xFor, 210);
    for (const [key, color, dash, name] of [["wins", "#76e0be", "", "胜"], ["ties", "#e5c473", "7 4", "平"], ["losses", "#ed8f98", "2 4", "负"]]) {
      let segment = [];
      const flush = () => {
        if (segment.length > 1) chart.append(svgEl("polyline", { points: segment.join(" "), fill: "none", stroke: color, "stroke-width": "2.4", "stroke-dasharray": dash, "stroke-linecap": "round", "stroke-linejoin": "round" }));
        segment = [];
      };
      let previous = null, previousSource = null;
      for (const row of rows) {
        if (!row.result) { flush(); previous = null; continue; }
        if (previous !== null && (row.round !== previous + 1 || row.source !== previousSource)) flush();
        const percent = row.result[key] / row.result.total * 100;
        const x = xFor(row.round), y = yFor(percent);
        segment.push(x.toFixed(2) + "," + y.toFixed(2));
        const dot = svgEl("circle", { cx: x.toFixed(2), cy: y.toFixed(2), r: "3.6", fill: color });
        const title = svgEl("title", {});
        title.textContent = "第 " + row.round + " 轮 · " + name + " " + row.result[key] + "/" + row.result.total + "（" + percent.toFixed(1) + "%）";
        dot.append(title); chart.append(dot); previous = row.round; previousSource = row.source;
      }
      flush();
    }
    for (const row of rows) {
      const item = document.createElement("li");
      const source = row.source === "holdout_exam" ? "旧四场考卷" : row.source === "training_match" ? "更新前采样同场" : "同场";
      const result = row.result;
      item.textContent = result
        ? "第 " + row.round + " 轮 · " + source + " · " + result.total + " 场 · " + [["胜", result.wins], ["平", result.ties], ["负", result.losses]].map(([label, value]) => label + " " + value + "（" + (value / result.total * 100).toFixed(1) + "%）").join(" · ")
        : "第 " + row.round + " 轮 · " + source + " · 暂无有效胜平负数据";
      if (row.provisional) item.append(" · 尚未保存模型");
      if (Array.isArray(row.reports)) item.append(" · 报告 SHA-256 " + row.reports.join(" / "));
      list.append(item);
    }
    const gaps = [];
    let next = first;
    for (const row of valid) {
      if (row.round > next) gaps.push(next === row.round - 1 ? String(next) : next + "–" + (row.round - 1));
      next = row.round + 1;
    }
    if (next <= last) gaps.push(next === last ? String(next) : next + "–" + last);
    $("outcomes-status").dataset.tone = "";
    put("outcomes-status", "已绘制 " + valid.length + " 轮 · 纵轴为各轮有效场次百分比" +
      (gaps.length ? " · 第 " + gaps.join("、") + " 轮缺少逐场胜平负，已断线" : ""));
  }

  function racePoint(row) {
    const round = row?.round;
    const trained = row?.trained_seconds;
    const reference = row?.reference_seconds;
    const selected = row?.selected_count;
    const eligible = row?.eligible_count;
    if (!isCount(round) || round < 1 || !Number.isFinite(trained) || !Number.isFinite(reference) ||
        trained <= 0 || reference <= 0 || !isCount(selected) || !isCount(eligible) ||
        selected < 1 || selected > eligible) return null;
    const source = row.source === "training_match" || row.source === "holdout_exam" ? row.source : "same_race";
    return { round, trained, reference, selected, eligible, source, result: validOutcomes(row) };
  }

  function renderRaceChart(history) {
    const chart = $("race-chart");
    const list = $("race-chart-points");
    if (!chart || !list) return;
    chart.replaceChildren();
    list.replaceChildren();
    const points = [];
    const seen = new Set();
    let skipped = 0;
    for (const row of Array.isArray(history) ? history : []) {
      const point = racePoint(row);
      if (!point || seen.has(point.round)) {
        skipped += 1;
        continue;
      }
      seen.add(point.round);
      points.push(point);
    }
    points.sort((left, right) => left.round - right.round);
    if (!points.length) {
      clearRaceChart(skipped ? "优选同场记录无效，未绘制。" : "暂无已核验的优选同场时间", skipped ? "error" : "");
      return;
    }
    const width = 720, height = 280, left = 62, right = 27, top = 18, bottom = 36;
    const plotWidth = width - left - right, plotHeight = height - top - bottom;
    const values = points.flatMap((point) => [point.trained, point.reference]);
    if (!values.every(Number.isFinite)) {
      clearRaceChart("优选同场时间不是有限数值，未绘制。", "error");
      return;
    }
    const low = Math.min(...values), high = Math.max(...values);
    const span = Math.max(high - low, 0.2);
    const min = low - span * 0.08, max = high + span * 0.08;
    const first = points[0].round, last = points[points.length - 1].round;
    const xFor = (round) => first === last ? left + plotWidth / 2 : left + (round - first) / (last - first) * plotWidth;
    const yFor = (value) => top + (value - min) / (max - min) * plotHeight;
    const finite = (value) => Number.isFinite(value);
    chart.append(svgEl("rect", { x: left, y: top, width: plotWidth, height: plotHeight, fill: "none", stroke: "#263640" }));
    for (let tick = 0; tick < 4; tick += 1) {
      const value = min + (max - min) * tick / 3;
      const y = yFor(value);
      if (!finite(y)) {
        clearRaceChart("折线坐标无效，未绘制。", "error");
        return;
      }
      chart.append(svgEl("line", { x1: left, x2: left + plotWidth, y1: y, y2: y, stroke: "#263640" }));
      const label = svgEl("text", { x: left - 8, y: y + 4, "text-anchor": "end" });
      label.textContent = value.toFixed(2);
      chart.append(label);
    }
    const faster = svgEl("text", { x: 8, y: 14 });
    faster.textContent = "短";
    const slower = svgEl("text", { x: 8, y: top + plotHeight });
    slower.textContent = "长";
    chart.append(faster, slower);
    drawRoundLabels(chart, points, xFor, height - 12);
    for (const [key, color, name] of [["reference", "#95abdb", "参考马"], ["trained", "#76e0be", "培育马"]]) {
      let coordinates = [], previous = null;
      const flush = () => {
        if (coordinates.length > 1) chart.append(svgEl("polyline", {
          points: coordinates.join(" "), fill: "none", stroke: color, "stroke-width": "2.4",
          "stroke-linejoin": "round", "stroke-linecap": "round",
        }));
        coordinates = [];
      };
      for (const point of points) {
        if (previous && (point.round !== previous.round + 1 || point.source !== previous.source)) flush();
        const x = xFor(point.round), y = yFor(point[key]);
        if (!finite(x) || !finite(y)) {
          clearRaceChart("折线坐标无效，未绘制。", "error");
          return;
        }
        coordinates.push(`${x.toFixed(2)},${y.toFixed(2)}`);
        previous = point;
      }
      flush();
      for (const point of points) {
        const dot = svgEl("circle", {
          cx: xFor(point.round).toFixed(2), cy: yFor(point[key]).toFixed(2), r: "3.6", fill: color,
        });
        const title = svgEl("title", {});
        title.textContent = `第 ${point.round} 轮${name} ${point[key].toFixed(3)} 秒`;
        dot.append(title);
        chart.append(dot);
      }
    }
    for (const point of points) {
      const item = document.createElement("li");
      const source = point.source === "training_match" ? "更新前采样 · 训练同场" : point.source === "holdout_exam" ? "旧四场考卷" : "同场";
      item.textContent = `第 ${point.round} 轮 · ${source} · 培育 ${point.trained.toFixed(3)} 秒 · 参考 ${point.reference.toFixed(3)} 秒 · 入选 ${point.selected}/${point.eligible}`;
      list.append(item);
    }
    $("race-chart-details").hidden = false;
    const latest = points[points.length - 1];
    const exam = points.filter((point) => point.source === "holdout_exam").length;
    const sameRace = points.filter((point) => point.source === "training_match").length;
    let note = `纵轴越靠上用时越短 · 已绘制 ${points.length} 个轮次`;
    if (exam && !sameRace) note += " · 这些轮次使用旧四场考卷";
    else if (exam) note += ` · ${exam} 轮来自旧四场考卷`;
    if (skipped) note += ` · 跳过 ${skipped} 条无效记录`;
    const provisional = Array.isArray(history) ? history.filter((point) => point?.provisional === true).length : 0;
    if (provisional) note += ` · ${provisional} 轮尚未保存模型`;
    note += ` · 最近第 ${latest.round} 轮 培育 ${latest.trained.toFixed(3)} 秒 / 参考 ${latest.reference.toFixed(3)} 秒`;
    $("race-chart-status").dataset.tone = "";
    put("race-chart-status", note);
    if (latest.round === completedStatsRound) {
      applyPreferredMatch(latest);
    }
  }

  async function readJson(url, signal) {
    const response = await fetch(url, { cache: "no-store", mode: "same-origin", credentials: "same-origin", signal });
    return { response, data: await response.json().catch(() => null) };
  }

  async function readRoundStats(request) {
    let succeeded = false;
    const signal = AbortSignal.any([request.controller.signal, AbortSignal.timeout(20000)]);
    try {
      const { response, data } = await readJson("/api/stats", signal);
      if (statsRequest !== request) return;

      const detail = text(data?.error);
      const showHistory = () => {
        renderRaceChart(data.race_history);
        renderOutcomeChart(data.race_history);
        if (data.chart_error) {
          for (const id of ["race-chart-status", "outcomes-status"]) {
            $(id).dataset.tone = "error";
            $(id).textContent += " · " + data.chart_error;
          }
        }
      };
      if (response?.ok && data?.status === "loading") {
        request.loading = true;
        if (!request.previewShown && data.race_history?.length) showHistory();
        if (data.round === request.round && hasPreferredPayload(data)) {
          if (!request.previewShown) {
            renderRoundStats(data.cohorts);
            if (!data.race_history.length) showHistory();
          }
          request.previewShown = true;
          roundStatsMessage("已读取第 " + count(data.round) + " 轮 · 正在补齐历史统计…");
        } else {
          roundStatsMessage("正在汇总统计，完成后自动显示…");
        }
        return;
      }
      if (response?.ok && data?.status === "pending") {
        roundStatsMessage("统计尚未就绪" + (detail ? " · " + detail : ""));
        if (data.race_history?.length || data.chart_error) showHistory();
        else clearRaceChart("统计尚未就绪");
        return;
      }
      if (data?.status === "unavailable") {
        renderRoundStats(null);
        roundStatsMessage("暂无可用统计" + (detail ? " · " + detail : ""));
        if (response?.ok && (data.race_history?.length || data.chart_error)) showHistory();
        else clearRaceChart("暂无可用统计", detail ? "error" : "");
        return;
      }
      if (!response?.ok || !["ok", "partial"].includes(data?.status)) {
        throw new Error(detail || (response?.ok ? "统计格式无效" : "HTTP " + (response?.status ?? "不可用")));
      }
      if (!isCount(data.round) || (request.round !== null && data.round !== request.round)) {
        renderRoundStats(null);
        if (data.race_history?.length) showHistory();
        roundStatsMessage("正在同步最新已完成轮次…");
        return;
      }
      if (data.provisional && data.cohort_round !== data.round) {
        renderRoundStats(null);
        showHistory();
        roundStatsMessage("第 " + count(data.round) + " 轮缺少优选马匹统计");
        return;
      }
      if (!hasPreferredPayload(data)) throw new Error("优选统计缺少入选标记");
      renderRoundStats(data.cohorts);
      showHistory();
      if (data.status === "partial") {
        roundStatsMessage("第 " + count(data.round) + " 轮部分统计不可用" + (detail ? " · " + detail : ""), "error");
      } else {
        roundStatsMessage("第 " + count(data.round) + " 轮优选马匹" + (data.provisional ? " · 尚未保存模型" : ""));
      }
      succeeded = data.status === "ok";
    } catch (error) {
      if (statsRequest !== request) return;
      const detail = error.name === "TimeoutError" ? "请求超时" : error.message;
      roundStatsMessage("统计读取失败 · " + detail, "error");
      clearRaceChart("折线读取失败 · " + detail, "error");
    } finally {
      if (statsRequest === request) {
        request.inFlight = false;
        request.retryAt = succeeded ? Infinity : Date.now() + 1500;
        if (!request.loading) $("stats-table").removeAttribute("aria-busy");
      }
    }
  }

  function refreshRoundStats(force = false) {
    if (!statsPanel.open) return;
    const sameRound = statsRequest?.round === completedStatsRound;
    const residentCompleted = snapshot?.resident_completed;
    const sameProgress = sameRound && statsRequest.residentCompleted === residentCompleted;
    if (sameProgress && (statsRequest.inFlight || (!force && Date.now() < statsRequest.retryAt))) return;
    statsRequest?.controller.abort();
    const previewShown = sameRound && !force && statsRequest.previewShown;
    statsRequest = { round: completedStatsRound, residentCompleted,
      controller: new AbortController(), inFlight: true, previewShown };
    if (!sameRound) {
      renderRoundStats(null);
      clearRaceChart("正在读取统计…");
      roundStatsMessage("正在读取统计…");
    }
    $("stats-table").setAttribute("aria-busy", "true");
    void readRoundStats(statsRequest);
  }

  function renderLog(lines) {
    const content = Array.isArray(lines) ? lines.filter((line) => typeof line === "string").slice(-60).join("\n") : "";
    if (content === lastLog) return;
    const log = $("tail-log");
    const follow = lastLog === null || log.scrollHeight - log.clientHeight - log.scrollTop < 24;
    log.textContent = content || "暂无日志";
    if (follow) log.scrollTop = log.scrollHeight;
    lastLog = content;
  }

  function renderControls() {
    const status = key(snapshot?.status);
    const waitingForPause = status === "running" && snapshot?.pause_requested === true;
    const available = connected && !!token && !actionInProgress;
    const profile = snapshot?.performance_profile;
    const canContinue = profile?.status === "active"
      || (profile?.status === "pending" && profile.continuous === true);
    const allowResume = available && snapshot?.controls?.resume === true && canContinue;
    pauseButton.disabled = !available || waitingForPause || snapshot?.controls?.pause !== true;
    resumeButton.disabled = !allowResume;
    $("resume-fields").hidden = !snapshot;
    for (const input of resumeInputs) {
      input.disabled = !allowResume || snapshot?.controls?.resume_settings !== true;
    }
    const recovering = status === "failed" && snapshot?.controls?.resume === true;
    const pendingRound = isCount(snapshot?.round) && isCount(snapshot?.rounds_completed)
      && snapshot.round > snapshot.rounds_completed ? snapshot.round : null;
    put("resume-label", recovering
      ? pendingRound !== null ? "恢复已保存的第 " + count(pendingRound) + " 轮" : "恢复已保存的训练进度"
      : "开始 / 继续训练");
    put("pause-label", status === "paused" ? "已暂停"
      : waitingForPause ? "等待本轮结束后暂停"
      : status === "failed" || status === "error" ? "训练已停止" : "本轮结束后暂停");
    const reason = text(snapshot?.control_reason).trim();
    const profileDetail = text(snapshot?.performance_profile?.detail).trim();
    const detailShown = !$("performance-profile-status").hidden && reason === profileDetail;
    showMessage("control-reason", connected && (snapshot?.controls?.resume !== true || !canContinue) && reason && !detailShown
      ? "暂无法继续 · " + reason : "");
  }

  function renderStatus(data) {
    snapshot = data;
    token = validToken(data.token) || token;
    const plan = {
      workers: data.workers ?? data.training_plan?.workers ?? data.report?.training_plan?.workers,
      episodes: data.episodes_per_batch ?? data.training_plan?.episodes_per_batch ?? data.report?.training_plan?.episodes_per_batch,
      device: data.update_device ?? data.training_plan?.update_device ?? data.report?.update_device,
    };
    const width = data.policy_width;
    if (Number.isInteger(width)) put("policy-width", width + " 维");
    const profile = data.performance_profile;
    const profileMessage = profile?.status === "pending" && profile.continuous !== true
      ? "等待看板确认Room连续 trial 配置。" : (profileMessages.get(profile?.status) ?? (data.controls?.resume === true ? "等待看板确认Room训练配置。" : ""));
    const profileDetail = text(profile?.detail);
    showMessage("performance-profile-status", profileMessage
      ? profileMessage + (profileDetail ? " " + profileDetail : "")
      : "");
    for (const [input, value] of [
      [workersInput, plan.workers],
      [episodesInput, plan.episodes],
      [blasThreadsInput, data.update_blas_threads],
      [gpuOptionBatchInput, data.gpu_option_batch],
      [ppoBatchSizeInput, data.ppo_batch_size],
      [ppoEpochsInput, data.ppo_epochs],
    ]) {
      if (!editedInputs.has(input) && document.activeElement !== input && isCount(value)) input.value = String(value);
    }
    renderHeader();
    renderProgress(data, plan);
    renderMetrics(data);
    renderPhaseTimings(data);
    renderLog(data.log_lines);
    renderControls();
    const error = text(data.last_error);
    showMessage("training-error", error ? "训练异常 · " + error : "");
    completedStatsRound = isCount(data.resident_completed) ? data.resident_completed
      : isCount(data.rounds_completed) ? data.rounds_completed : null;
    refreshRoundStats();
  }

  async function readStatus() {
    try {
      const response = await fetch("/api/status", {
        cache: "no-store",
        mode: "same-origin",
        credentials: "same-origin",
        signal: AbortSignal.timeout(6000),
      });
      if (!response.ok) throw new Error("HTTP " + response.status);
      const data = await response.json();
      if (data === null || typeof data !== "object" || Array.isArray(data)) throw new Error("状态格式无效");
      connected = true;
      renderStatus(data);
      put("last-sync", "更新 " + timeFormat.format(new Date()));
      showMessage("connection-error", "");
    } catch (error) {
      connected = false;
      renderHeader();
      renderControls();
      const prefix = snapshot ? "状态更新失败，以下为上次读取的数据" : "无法读取训练状态";
      const detail = error.name === "TimeoutError" ? "请求超时" : error.message;
      showMessage("connection-error", prefix + " · " + detail);
    }
  }

  function refreshStatus() {
    if (!statusRequest) {
      statusRequest = readStatus().finally(() => { statusRequest = null; });
    }
    return statusRequest;
  }

  function feedback(message, tone) {
    $("control-feedback").dataset.tone = tone;
    put("control-feedback", message);
  }

  async function sendAction(payload) {
    const resume = payload.command === "resume";
    if (actionInProgress || (resume ? resumeButton.disabled : pauseButton.disabled)) return;
    actionInProgress = true;
    renderControls();
    feedback("正在提交请求…", "");
    try {
      const response = await fetch("/api/action", {
        method: "POST",
        mode: "same-origin",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json", "X-Training-Token": token },
        body: JSON.stringify(payload),
        signal: AbortSignal.timeout(10000),
      });
      const body = await response.json().catch(() => null);
      if (response.status === 403 && body?.error === "Same-origin request and training token required") {
        feedback("操作未获确认。如果看板已重启，请重新加载整个页面以获取新令牌。", "error");
      } else if (!response.ok || body?.ok === false || body?.success === false) {
        feedback(text(body?.message) || text(body?.error) || "操作未获确认（HTTP " + response.status + "）", "error");
      } else {
        if (resume) editedInputs.clear();
        feedback(resume && snapshot?.performance_profile ? "已提交开始 / 继续训练请求" : resume ? "已提交恢复请求" : "已提交本轮结束后暂停的请求", "ok");
      }
    } catch {
      feedback("未收到操作回执，请查看最新训练状态。", "error");
    } finally {
      if (statusRequest) await statusRequest;
      await refreshStatus();
      actionInProgress = false;
      renderControls();
    }
  }

  pauseButton.addEventListener("click", () => {
    if (!pauseButton.disabled && window.confirm("确认在当前轮次结束后暂停训练？")) {
      void sendAction({ command: "pause" });
    }
  });

  for (const input of resumeInputs) {
    input.addEventListener("input", () => {
      editedInputs.add(input);
      workersInput.setCustomValidity("");
    });
  }

  $("resume-form").addEventListener("submit", (event) => {
    event.preventDefault();
    if (resumeButton.disabled) return;
    if (snapshot?.controls?.resume_settings !== true) {
      void sendAction({ command: "resume" });
      return;
    }
    if (!$("resume-form").reportValidity()) return;
    const workers = workersInput.valueAsNumber;
    const episodes = episodesInput.valueAsNumber;
    if (workers > episodes) {
      workersInput.setCustomValidity("Workers 不能超过每批 Episodes。");
      workersInput.reportValidity();
      return;
    }
    const payload = { command: "resume" };
    for (const [field, input] of Object.entries({
      workers: workersInput, episodes_per_batch: episodesInput, update_blas_threads: blasThreadsInput,
      gpu_option_batch: gpuOptionBatchInput, ppo_batch_size: ppoBatchSizeInput, ppo_epochs: ppoEpochsInput,
    })) {
      if (editedInputs.has(input)) payload[field] = input.valueAsNumber;
    }
    void sendAction(payload);
  });

  timingViewButton?.addEventListener("click", () => {
    if (!snapshot || timingViewButton.hidden) return;
    showCommittedTimings = !showCommittedTimings;
    renderPhaseTimings(snapshot);
  });

  statsPanel.addEventListener("toggle", () => refreshRoundStats(true));
  $("card-pool-panel")?.addEventListener("toggle", () => { if ($("card-pool-panel").open) void refreshCardPool(); });
  void refreshCardPool();
  $("refresh").addEventListener("click", () => { void refreshStatus().then(() => refreshRoundStats(true)); });
  void refreshStatus();
  window.setInterval(() => {
    void refreshStatus().then(() => {
      if (snapshot && !connected) refreshRoundStats();
    });
  }, 2000);
})();

