"""Verify the optional, digest-bound JP scenario artifact used by the native process."""
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import struct

PATH_ENV = 'UMA_JP_SCALING_TABLES'
SHA_ENV = 'UMA_JP_SCALING_TABLES_SHA256'


def selection(environ=None):
    env = os.environ if environ is None else environ
    path, digest = env.get(PATH_ENV), env.get(SHA_ENV)
    if path is None and digest is None:
        return None
    if not path or not digest or len(digest) != 64 or any(c not in '0123456789abcdefABCDEF' for c in digest):
        raise ValueError('JP scaling requires a path and its SHA-256')
    return str(Path(path).resolve(strict=True)), digest.lower()


@lru_cache(maxsize=4)
def load(selected):
    if selected is None:
        return None
    path, digest = selected
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError('JP scaling artifact digest mismatch')
    return json.loads(raw)


def identity(selected, artifact):
    if artifact is not None:
        return dict(source_sha256=artifact['source_sha256'].lower(), artifact_sha256=selected[1])


def expected(base, horse, artifact, hashes, wiki_rule=None):
    row = dict(base)
    table = row['jp_table']
    rows = artifact['tables'].get(table.removeprefix('Skill.')) if artifact and table else None
    entries = horse.get('scenario_data_array', ())
    value = next((e['value'] for e in entries if e['type'] == row['scenario_data_kind']), None)
    if wiki_rule and wiki_rule.get('counter_field'):
        value = horse.get(wiki_rule['counter_field'])
    count = 0 if value is None else value
    if rows is not None:
        factor = next((struct.unpack('!f', struct.pack('!I', r['multiply_bits']))[0]
                       for r in rows if count < r['level_threshold']), 1.0)
        row.update(status='jp_table_applied', local_execution='jp_pinned_scenario_table',
                   jp_source_sha256=hashes['source_sha256'], jp_artifact_sha256=hashes['artifact_sha256'])
    elif wiki_rule is not None and count >= 0:
        factor = next((m for lower, m in reversed(wiki_rule['tiers']) if count >= lower), 1.0)
        row.update(status='wiki_table_applied', local_execution='biligame_wiki_skill_scaling',
                   wiki_source=wiki_rule['source_url'])
        if wiki_rule.get('revision') is not None:
            row['wiki_revision'] = wiki_rule['revision']
        if wiki_rule.get('counter_field'):
            row['counter_field'] = wiki_rule['counter_field']
            if value is None:
                count = None
                factor = 1.0
    else:
        return row
    row.update(scenario_data_value=count, scenario_data_present=value is not None,
               applied_usage_multiplier=struct.unpack('!f', struct.pack('!f', factor))[0])
    return row
