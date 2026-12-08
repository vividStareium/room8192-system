"""One saved-record display observation under the existing Room owner lock.

The journal's existing byte decoder inspects its original serialized header and
one complete record; it authenticates no seal here. No current game, queue,
restore, rule execution or business publication participates in this query.
"""
import json
from pathlib import Path

from practice_journal import _strict_json_bytes
from practice_room.application.errors import RequestFieldsError
from .history import project_history_record


ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'practice-history-zh/v1'


class HistoryRequestError(RequestFieldsError):
    """Only invalid client history fields/index; never journal/projection errors."""


def _index(value):
    if type(value) is not int or value < 0:
        raise HistoryRequestError('历史记录索引须为非负整数。')
    return value


def validate_history_request(body):
    if type(body) is not dict or set(body) != {'record_index'}:
        raise HistoryRequestError('历史查询只接受 record_index。')
    return _index(body['record_index'])


def history_record_presentation(journal, *, game_id, record_index):
    """Caller holds Room.lock; return six fields without exporting all records."""
    index = _index(record_index)
    if type(game_id) is not str or not game_id:
        raise ValueError('invalid history observation identity')
    header_bytes, records = journal.export_parts()
    if index >= len(records):
        raise HistoryRequestError('历史记录索引超出已保存范围。')
    # Reuse existing byte-format inspection, not restore or seal authentication.
    # The tuple contains immutable byte references; only this item is decoded.
    header = _strict_json_bytes(header_bytes)
    record = _strict_json_bytes(records[index])
    if (type(header) is not dict or header.get('game_id') != game_id
            or type(record) is not dict):
        raise ValueError('saved history observation identity mismatch')
    lexicon = json.loads((ROOT / 'practice_room/presentation/zh_cn.json').read_bytes())
    projection = project_history_record(record, header=header, lexicon=lexicon)
    return dict(schema=SCHEMA, game_id=game_id, record_index=index,
                record_count=len(records), raw_record=record, projection=projection)
