"""Shared preparation and recording for a candidate game under the room lock."""

import copy
import json

from practice_journal import snapshot_practice


def validate_response(response):
    """Check the same JSON and UTF-8 constraints used by the HTTP adapter."""
    json.dumps(response, ensure_ascii=False, allow_nan=False).encode('utf-8')


class CandidateTransaction:
    """Capture the baseline; callers own guards, receipts and final publication.

    Prepare the candidate, its after snapshot and encodable response before
    appending the successful record. A failed record uses the baseline twice.
    The journal retains responsibility for record validation and capacity.
    """

    def __init__(self, game, game_id, revision, journal):
        self._game = game
        self._game_id = game_id
        self._journal = journal
        self.revision = revision + 1
        self.before = self.snapshot(game)

    def fork(self):
        return copy.deepcopy(self._game)

    def snapshot(self, game):
        return snapshot_practice(game, game_id=self._game_id)

    def response(self, state_view, candidate):
        response = state_view(game=candidate)
        response['state_revision'] = self.revision
        return response

    def append_success(self, action, after, result):
        self._journal.append(action=action, before=self.before, after=after,
                             status='succeeded', result=result)

    def append_failure(self, action, error):
        self._journal.append(action=action, before=self.before, after=self.before,
                             status='failed', error=error, result={'rolled_back': True})
