"""Application errors carried by the existing practice room API."""


class RequestFieldsError(ValueError):
    """A request contained fields outside its public route contract."""


class TrainingBusy(Exception):
    pass


class RaceInputError(ValueError):
    """Fixed public validation error for race request identities."""


class RaceResponseEncodingError(Exception):
    """A race candidate was rejected before publication due to response encoding."""

    def __init__(self, race_action=None):
        self.race_action = race_action


class TraceUnavailable(Exception):
    """The candidate was not committed because its trace could not be saved."""


class EventRequestConflict(Exception):
    pass
