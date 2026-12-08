"""Frozen, paired 36-race Japan Cup evaluation for the offline training loop.

Build one panel from a finetune freeze, evaluate the starting checkpoint once,
then evaluate each candidate on that panel. Pass the previous report's current
and best evaluations into round_report. Panels and evaluations round-trip as JSON.
"""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import fmean, median

from practice_room.japan_cup import timing


DEFAULT_SEEDS = (2128001, 2128002)
GROUPS = ('FIXED', 'OPEN')
STATUSES = ('ok', 'truncated', 'eliminated')
DEFAULT_OBJECTIVE = 'minimize_mean_raw_seconds_on_complete_36_race_panel'
BEST_OF_THREE_OBJECTIVE = 'jc_best_of_three_careers_v1'
_BEST_OF_THREE_FAILURE_RAW_SECONDS = 136.0  # Legacy reward: 116 - (-20).
RELEASE_KEYS = ('descriptor_sha256', 'native_sha256', 'candidate_manifest_sha256',
                'native_profile', 'data_sha256')


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def _digest(value):
    return sha256(_json_bytes(value)).hexdigest()


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _mean(values):
    values = list(values)
    return fmean(values) if values else None


def _freeze_context(frozen):
    release = frozen.get('training_release')
    if not release or release.get('no_rival') is not True:
        raise ValueError('Evaluation requires an explicit frozen no-rival native release')
    keys = ('snapshot', 'new_card', 'spaces_sha256', 'sources', 'architecture')
    return {**{key: frozen[key] for key in keys}, 'training_release': release}


def _new_card(frozen):
    card = frozen['new_card']
    return tuple(card) if card is not None else None


def build_state_panel(frozen, state):
    config = state['config']
    if 'holdout_jobs_sha256' not in config:
        return build_panel(frozen, config['holdout_seeds'])
    jobs = state['panel']['jobs']
    if _digest(jobs) != config['holdout_jobs_sha256']:
        raise ValueError('Saved holdout jobs differ from the configured fingerprint')
    fixed = {job['seed']: job['deck'] for job in jobs if job['group'] == 'FIXED'}
    panel = build_panel(frozen, config['holdout_seeds'], fixed_decks=fixed)
    if panel['jobs'] != jobs:
        raise ValueError('Saved jobs differ from configured holdout seeds, groups or slot order')
    return panel


def build_panel(frozen, seeds=DEFAULT_SEEDS, *, fixed_decks=None):
    """Freeze one fixed and one open-deck job per reserved evaluation seed."""
    seeds = tuple(seeds)
    if (not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(seeds) != len(set(seeds))):
        raise ValueError('Evaluation requires distinct uint32 opening seeds')
    context = _freeze_context(frozen)
    import finetune_jc_ppo256 as fine

    snapshot = fine.restore_snapshot(context['snapshot'])
    current, _ = fine.spaces(snapshot, _new_card(context))
    jobs = []
    for seed in seeds:
        if fixed_decks is None:
            fixed = fine.assigned_deck(current, seed=seed)
        else:
            if seed not in fixed_decks:
                raise ValueError(f'Missing configured FIXED deck for seed {seed}')
            fixed, _ = fine.train.choose_deck('fixed', None, current, None, None,
                                              fixed_deck=fixed_decks[seed])
        for group in GROUPS:
            job = dict(seed=seed, group=group, policy_seed=fine.train.policy_seed_for(seed))
            if group == 'FIXED':
                job['deck'] = [list(card) for card in fixed]
            jobs.append(job)
    return dict(schema='jc-auto-evaluation-panel/v1', jobs=jobs,
                race_seeds=list(timing.SEEDS), gates_sha256=timing.GATE_SHA,
                policy_mode=fine.train.POLICY_MODE, action_selection='sample',
                release={key: context['training_release'][key] for key in RELEASE_KEYS},
                freeze_sha256=_digest(context))


def _episode_metrics(row):
    terminal = row['terminal']
    status = terminal['status']
    if status not in STATUSES:
        raise ValueError(f'Unexpected terminal status: {status!r}')
    seconds = terminal.get('mean_raw_seconds')
    if status == 'ok' and (not _number(seconds) or seconds <= 0):
        raise ValueError('Finished episode has no valid raw Japan Cup time')
    if status != 'ok' and (seconds is not None or terminal.get('samples')):
        raise ValueError('Unfinished episode contains timing results')

    evidence = terminal.get('cultivation_score_evidence') or {}
    subtotal = terminal.get('cultivation_score') if status == 'ok' else None
    if not _number(subtotal) or evidence.get('status') == 'unavailable':
        score_status, subtotal = ('unavailable' if status == 'ok' else 'unfinished'), None
    else:
        score_status = 'complete' if terminal.get('score_unknown') is False else 'partial'
    return dict(status=status, reason=terminal.get('reason'), turn=terminal.get('turn'),
                mean_raw_seconds=seconds,
                native_input_sha256=terminal.get('native_input_sha256'),
                cultivation_score=subtotal if score_status == 'complete' else None,
                known_cultivation_subtotal=subtotal, score_status=score_status)


def _summary(episodes):
    reasons = Counter((e['status'], e['reason']) for e in episodes if e['status'] != 'ok')
    status_counts = Counter(e['status'] for e in episodes)
    score_counts = Counter(e['score_status'] for e in episodes)
    observed_seconds = _mean(e['mean_raw_seconds'] for e in episodes if e['mean_raw_seconds'] is not None)
    observed_score = _mean(e['cultivation_score'] for e in episodes if e['cultivation_score'] is not None)
    complete_panel = status_counts['ok'] == len(episodes) > 0
    return dict(episodes=len(episodes), finished=status_counts['ok'],
                truncated=status_counts['truncated'], eliminated=status_counts['eliminated'],
                failure_reasons=[dict(status=status, reason=reason, count=count)
                                 for (status, reason), count in reasons.items()],
                mean_raw_seconds=observed_seconds, mean_cultivation_score=observed_score,
                observed_mean_raw_seconds=observed_seconds, observed_mean_cultivation_score=observed_score,
                complete_panel=complete_panel,
                complete_panel_mean_raw_seconds=observed_seconds if complete_panel else None,
                complete_panel_mean_cultivation_score=observed_score
                if complete_panel and score_counts['complete'] == len(episodes) else None,
                mean_known_cultivation_subtotal=_mean(e['known_cultivation_subtotal'] for e in episodes
                                                      if e['known_cultivation_subtotal'] is not None),
                score_counts={status: score_counts[status] for status in
                              ('complete', 'partial', 'unavailable', 'unfinished')})


def _panel_summaries(episodes):
    return dict(summary=_summary(episodes), groups={
        group: _summary([e for e in episodes if e['group'] == group]) for group in GROUPS})


def with_best_of_three_metrics(evaluation):
    """Copy an evaluation and score the best of three independent career draws.

    Each saved successful time is the mean of that career's 36 races. Known
    failures supply a 136-second sample. A panel needs at least one success
    to compete for best, even though an all-failure panel has a score.
    """
    samples = []
    counts = dict.fromkeys(STATUSES, 0)
    for episode in evaluation['episodes']:
        status = episode.get('status')
        if status not in STATUSES:
            raise ValueError(f'Unexpected career status for best-of-three: {status!r}')
        seconds = episode.get('mean_raw_seconds')
        if status == 'ok':
            if not _number(seconds) or seconds <= 0:
                raise ValueError('Finished career has no valid raw Japan Cup time')
        elif seconds is not None:
            raise ValueError('Unfinished career contains a raw Japan Cup time')
        else:
            seconds = _BEST_OF_THREE_FAILURE_RAW_SECONDS
        samples.append(seconds)
        counts[status] += 1

    samples.sort()
    size = len(samples)
    # A sample at sorted index i is the minimum when the smallest of the
    # three drawn indices is i. This also counts draws of equal-valued samples.
    expected_seconds = fsum(
        seconds * ((remaining ** 3 - (remaining - 1) ** 3) / size ** 3)
        for remaining, seconds in enumerate(reversed(samples), start=1)
    ) if samples else None

    enriched = deepcopy(evaluation)
    summary = enriched.setdefault('summary', {})
    summary['expected_best_of_three_raw_seconds'] = expected_seconds
    summary['best_of_three'] = dict(
        objective=BEST_OF_THREE_OBJECTIVE, draws=3, with_replacement=True,
        races_per_career=len(timing.SEEDS), failure_raw_seconds=_BEST_OF_THREE_FAILURE_RAW_SECONDS,
        status_counts=counts, eligible=counts['ok'] > 0,
    )
    return enriched


def summarize_rollouts(rows):
    """Compact training collection metrics from the actual episode receipts."""
    groups = {}
    for row in rows:
        groups.setdefault(row['job']['group'], []).append(row)
    return {
        group: dict(**_summary([_episode_metrics(row) for row in subset]),
                    mean_reward=_mean(row['terminal_reward'] for row in subset),
                    native_samples=sum(len(row['terminal']['samples']) for row in subset),
                    decisions=dict(sum((Counter(row['decision_counts']) for row in subset), Counter())),
                    player_seconds=sum(row['player_seconds'] for row in subset))
        for group, subset in groups.items()
    }


def _timing_receipt(terminal, panel):
    if terminal.get('release') != panel['release']:
        raise ValueError('Evaluation timing used a different native release')
    samples = terminal['samples']
    if (len(samples) != 36 or [sample['seed'] for sample in samples] != panel['race_seeds']
            or terminal['gates_sha256'] != panel['gates_sha256']
            or _digest([sample['gate'] for sample in samples]) != panel['gates_sha256']):
        raise ValueError('Evaluation timing did not use the frozen 36-race seed/gate panel')
    raw = [sample['raw_seconds'] for sample in samples]
    if (any(not _number(seconds) or seconds <= 0 for seconds in raw)
            or not isclose(fmean(raw), terminal['mean_raw_seconds'], rel_tol=0, abs_tol=1e-8)):
        raise ValueError('Evaluation mean differs from the 36 raw race times')
    opponents = terminal.get('opponents_sha256')
    if not opponents:
        raise ValueError('Evaluation timing receipt lacks opponent identity')
    return opponents


_HEAD_TO_HEAD_IDENTITY = ('horse_label', 'profile_sha256', 'opponents_sha256', 'rival_gates_sha256',
                          'rival_target_id', 'group_sha256')


def _verified_head_to_head(row, panel):
    terminal = row['terminal']
    receipt = row.get('head_to_head')
    if terminal['status'] != 'ok':
        if receipt is not None:
            raise ValueError('Unfinished career contains a head-to-head receipt')
        return None
    if (type(receipt) is not dict or receipt.get('schema') != 'jc-auto-reference-head-to-head/v1'
            or receipt.get('status') != 'ok' or receipt.get('outcome_basis') != 'raw_finish_seconds'
            or not terminal.get('native_input_sha256')
            or receipt.get('player_input_sha256') != terminal['native_input_sha256']
            or receipt.get('gates_sha256') != panel['gates_sha256']
            or any(receipt.get(key) != value for key, value in panel['release'].items())
            or any(not receipt.get(key) for key in _HEAD_TO_HEAD_IDENTITY)):
        raise ValueError('Finished career lacks a matching head-to-head receipt')
    samples = receipt['samples']
    if (len(samples) != 36 or receipt['sample_count'] != 36
            or receipt['group_sha256'] != _digest(receipt['group'])):
        raise ValueError('Head-to-head receipt requires the verified 36-race group')
    for match, solo in zip(samples, terminal['samples'], strict=True):
        player, rival = match['player'], match['rival']
        if (match['seed'] != solo['seed'] or player['gate'] != solo['gate']
                or rival['gate'] != (solo['gate'] + 8) % 18 + 1
                or any(not _number(horse['raw_seconds']) or horse['raw_seconds'] <= 0
                       or type(horse['rank']) is not int or not 1 <= horse['rank'] <= 18
                       for horse in (player, rival)) or player['rank'] == rival['rank']):
            raise ValueError('Head-to-head race seed, gates, raw clocks or ranks differ from the verified domain')
        gap = player['raw_seconds'] - rival['raw_seconds']
        outcome = 'tie' if gap == 0 else 'win' if gap < 0 else 'loss'
        if (gap != match['gap_seconds'] or outcome != match['outcome']
                or abs(gap) > 1e-4 and (player['rank'] < rival['rank']) != (gap < 0)):
            raise ValueError('Head-to-head gap, outcome or native rank is inconsistent')
    if _digest([sample['rival']['gate'] for sample in samples]) != receipt['rival_gates_sha256']:
        raise ValueError('Head-to-head reference gate digest differs')
    return receipt


def _head_to_head_summary(episodes):
    receipts = [e['head_to_head'] for e in episodes if e['head_to_head'] is not None]
    identities = {tuple(receipt[key] for key in _HEAD_TO_HEAD_IDENTITY) for receipt in receipts}
    if len(identities) > 1:
        raise ValueError('Head-to-head receipts used different reference horses or heat panels')
    samples = [sample for receipt in receipts for sample in receipt['samples']]
    counts = Counter(sample['outcome'] for sample in samples)
    identity = dict(zip(_HEAD_TO_HEAD_IDENTITY, next(iter(identities)), strict=True)) if identities else (
        dict.fromkeys(_HEAD_TO_HEAD_IDENTITY))
    return dict(schema='jc-auto-head-to-head-summary/v1', status='ok' if samples else 'no_finishes',
                episodes=len(episodes), finished=len(receipts), sample_count=len(samples), total_races=len(samples),
                player_mean_raw_seconds=_mean(sample['player']['raw_seconds'] for sample in samples),
                rival_mean_raw_seconds=_mean(sample['rival']['raw_seconds'] for sample in samples),
                mean_gap_seconds=_mean(sample['gap_seconds'] for sample in samples),
                wins=counts['win'], losses=counts['loss'], ties=counts['tie'], outcome_basis='raw_finish_seconds',
                tie_rule='exact_raw_seconds_equal_native_ranks_retained', **identity)


def evaluation_from_rows(panel, rows, *, checkpoint_sha256, checkpoint=None, manifest=None, head_to_head=False):
    """Reuse contemporaneous collect receipts, including the same career's score."""
    if (panel.get('schema') != 'jc-auto-evaluation-panel/v1' or not panel['jobs']
            or panel['race_seeds'] != list(timing.SEEDS) or panel['gates_sha256'] != timing.GATE_SHA):
        raise ValueError('Expected a frozen Japan Cup evaluation panel')
    if not checkpoint_sha256 or (manifest is not None and
                                 manifest['checkpoint_sha256'] != checkpoint_sha256):
        raise ValueError('Evaluation checkpoint differs from the collection manifest')
    head_to_head = head_to_head or (manifest is not None and manifest.get('head_to_head') is True)
    episodes = []
    opponent_hashes = set()
    for job, row in zip(panel['jobs'], rows, strict=True):
        opening = row['opening']
        mode = 'open' if job['group'] == 'OPEN' else 'fixed'
        if (_digest(row['job']) != _digest(job) or row['checkpoint_sha256'] != checkpoint_sha256
                or row['seed'] != job['seed'] or opening['seed'] != job['seed']
                or row['policy_seed'] != job['policy_seed'] or row['deck_mode'] != mode
                or row['action_selection'] != panel['action_selection']
                or row['policy_mode'] != panel['policy_mode']
                or _digest(row['deck']) != _digest(opening['deck'])
                or (mode == 'fixed' and _digest(row['deck']) != _digest(job['deck']))):
            raise ValueError('Evaluation row violates the frozen job or checkpoint')
        metrics = _episode_metrics(row)
        if metrics['status'] == 'ok':
            opponent_hashes.add(_timing_receipt(row['terminal'], panel))
        if head_to_head:
            metrics['head_to_head'] = _verified_head_to_head(row, panel)
        episodes.append(dict(seed=job['seed'], group=job['group'], policy_seed=job['policy_seed'],
                             deck=json.loads(_json_bytes(row['deck'])), opening_sha256=_digest(opening),
                             **metrics))
    if len(opponent_hashes) > 1:
        raise ValueError('Evaluation used more than one fixed opponent field')
    evaluation = dict(schema='jc-auto-checkpoint-evaluation/v1', panel_sha256=_digest(panel),
                      checkpoint=str(checkpoint) if checkpoint is not None else None,
                      checkpoint_sha256=checkpoint_sha256, opponents_sha256=next(iter(opponent_hashes), None),
                      collection=manifest, episodes=episodes, **_panel_summaries(episodes))
    if head_to_head:
        evaluation['head_to_head'] = _head_to_head_summary(episodes)
        evaluation['head_to_head']['groups'] = {
            group: _head_to_head_summary([episode for episode in episodes if episode['group'] == group])
            for group in GROUPS}
    return evaluation


def evaluate_checkpoint(checkpoint, panel, frozen, output, *, workers=1, expected_sha256=None,
                        head_to_head=False):
    """Use finetune's spawned CPU collector in a new, caller-owned output directory."""
    release = _freeze_context(frozen)['training_release']
    if panel['release'] != {key: release[key] for key in RELEASE_KEYS}:
        raise ValueError('Native release changed after building the panel')
    if type(workers) is not int or not 1 <= workers <= 61:
        raise ValueError('Expected 1..61 collection workers')
    import finetune_jc_ppo256 as fine

    checkpoint = Path(checkpoint).resolve(strict=True)
    checksum = fine.checkpoint_sha(checkpoint)
    if expected_sha256 is not None and checksum != expected_sha256:
        raise ValueError('Evaluation checkpoint SHA-256 differs from the requested checkpoint')
    output = Path(output)
    output.mkdir()
    worker_freeze = dict(frozen, new_card=_new_card(frozen))
    opts = {'head_to_head': True} if head_to_head else {}
    rows, manifest = fine.collect(panel['jobs'], checkpoint, worker_freeze, workers, output, **opts)
    return evaluation_from_rows(panel, rows, checkpoint_sha256=checksum,
                                checkpoint=checkpoint, manifest=manifest, **opts)


def _difference(current, reference):
    return current - reference if current is not None and reference is not None else None


def _pair_stats(pairs):
    times = [p['seconds_delta'] for p in pairs if p['seconds_delta'] is not None]
    scores = [p['cultivation_score_delta'] for p in pairs if p['cultivation_score_delta'] is not None]
    return dict(pairs=len(pairs), both_finished=len(times), score_pairs=len(scores),
                current_only_finished=sum(p['current_status'] == 'ok' and p['reference_status'] != 'ok'
                                          for p in pairs),
                reference_only_finished=sum(p['reference_status'] == 'ok' and p['current_status'] != 'ok'
                                            for p in pairs),
                faster=sum(delta < 0 for delta in times), tied=sum(delta == 0 for delta in times),
                slower=sum(delta > 0 for delta in times), mean_seconds_delta=_mean(times),
                median_seconds_delta=median(times) if times else None,
                mean_cultivation_score_delta=_mean(scores))


def _compare(current, reference):
    if current['panel_sha256'] != reference['panel_sha256']:
        raise ValueError('Cannot compare different evaluation panels')
    hashes = {e['opponents_sha256'] for e in (current, reference)} - {None}
    if len(hashes) > 1:
        raise ValueError('Cannot compare different fixed opponent fields')
    pairs = []
    identity = ('seed', 'group', 'policy_seed')
    for new, old in zip(current['episodes'], reference['episodes'], strict=True):
        if any(new[key] != old[key] for key in identity):
            raise ValueError('Paired evaluation jobs differ')
        same_opening = new['opening_sha256'] == old['opening_sha256']
        if new['group'] == 'FIXED' and not same_opening:
            raise ValueError('Fixed evaluation openings differ')
        pairs.append(dict(**{key: new[key] for key in identity}, same_opening=same_opening,
                          current_status=new['status'], reference_status=old['status'],
                          current_reason=new['reason'], reference_reason=old['reason'],
                          seconds_delta=_difference(new['mean_raw_seconds'], old['mean_raw_seconds']),
                          cultivation_score_delta=_difference(new['cultivation_score'], old['cultivation_score'])))
    return dict(reference_checkpoint_sha256=reference['checkpoint_sha256'], pairs=pairs,
                summary=_pair_stats(pairs), groups={
                    group: _pair_stats([p for p in pairs if p['group'] == group]) for group in GROUPS})


def _complete(evaluation):
    summary = evaluation['summary']
    return summary['finished'] == summary['episodes'] > 0


def _best_of_three_eligible(evaluation):
    return evaluation['summary']['best_of_three']['eligible']


def _with_explicit_summaries(evaluation):
    if 'complete_panel' in evaluation['summary']:
        return evaluation
    return dict(evaluation, **_panel_summaries(evaluation['episodes']))


def _update_metrics(receipt):
    rollout = receipt.get('rollout') or {}
    ppo = receipt.get('ppo')
    return dict(batch=receipt.get('batch'), checkpoint_sha256=receipt.get('checkpoint_sha256'),
                collect_seconds=rollout.get('wall_seconds'), ppo_seconds=receipt.get('update_seconds'),
                collection=dict(episodes=len(rollout['episodes']) if 'episodes' in rollout else None,
                                workers=rollout.get('workers'), manifest_sha256=rollout.get('manifest_sha256'),
                                groups=receipt.get('groups')),
                ppo={key: value for key, value in ppo.items() if key not in ('deck_openings', 'fork_overrides')}
                if ppo is not None else None)


def round_report(baseline, current, previous=None, best=None, *, round_number,
                 training_wall_seconds, updates=(), objective=DEFAULT_OBJECTIVE):
    """Build a JSON-ready round report. Delta signs are current minus reference.

    The default ranks complete panels by mean raw time. BEST_OF_THREE_OBJECTIVE
    ranks panels with at least one finished career by expected best-of-three time.
    Ties retain the incumbent. The training wall clock excludes frozen evaluation.
    Updates accept finetune batch receipts, whose groups can use summarize_rollouts.
    """
    if type(round_number) is not int or round_number < 1:
        raise ValueError('Expected a positive training round number')
    if not _number(training_wall_seconds) or training_wall_seconds < 0:
        raise ValueError('Expected a measured nonnegative training wall time')
    if objective not in (DEFAULT_OBJECTIVE, BEST_OF_THREE_OBJECTIVE):
        raise ValueError(f'Unknown round report objective: {objective!r}')
    if previous is None:
        previous = baseline
    best_of_three = objective == BEST_OF_THREE_OBJECTIVE
    if not best_of_three and best is not None and not _complete(best):
        raise ValueError('A carried best evaluation must have completed its panel')
    prior_best = best if best is not None else baseline
    baseline, current, previous, prior_best = (
        _with_explicit_summaries(evaluation) for evaluation in (baseline, current, previous, prior_best))
    eligible = _complete
    score_key = 'mean_raw_seconds'
    if best_of_three:
        baseline, current, previous, prior_best = (
            with_best_of_three_metrics(evaluation)
            for evaluation in (baseline, current, previous, prior_best))
        eligible = _best_of_three_eligible
        score_key = 'expected_best_of_three_raw_seconds'
        if best is not None and not eligible(prior_best):
            raise ValueError('A carried best evaluation must have at least one finished career')
    pairs = dict(baseline=_compare(current, baseline), previous=_compare(current, previous),
                 prior_best=_compare(current, prior_best))
    field_hashes = {e['opponents_sha256'] for e in (current, baseline, previous, prior_best)} - {None}
    if len(field_hashes) > 1:
        raise ValueError('Round references used different fixed opponent fields')
    selected = prior_best if eligible(prior_best) else None
    if eligible(current) and (selected is None or
                              current['summary'][score_key] < selected['summary'][score_key]):
        selected = current
    pairs['best'] = (None if selected is None else
                     pairs['prior_best'] if selected is prior_best else _compare(current, current))
    if best_of_three:
        for role, reference in (('baseline', baseline), ('previous', previous),
                                ('prior_best', prior_best), ('best', selected)):
            if reference is not None:
                pairs[role]['summary']['expected_best_of_three_raw_seconds_delta'] = _difference(
                    current['summary'][score_key], reference['summary'][score_key])
    batches = [_update_metrics(update) for update in updates]
    totals = {}
    for key in ('collect_seconds', 'ppo_seconds'):
        parts = [batch[key] for batch in batches]
        totals[key] = sum(parts) if parts and all(_number(part) and part >= 0 for part in parts) else None
    return dict(schema='jc-auto-training-round/v1', round=round_number,
                objective=objective,
                baseline=baseline, best=selected, current=current, previous=previous,
                training=dict(wall_seconds=training_wall_seconds, **totals, batches=batches),
                comparisons=pairs)
