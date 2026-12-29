"""Errors that callers can distinguish without parsing messages."""


class AlignmentInputError(ValueError):
    """Invalid user input. Keep messages suitable for API clients."""


class InvalidAudio(AlignmentInputError):
    pass


class InvalidAudioFormat(InvalidAudio):
    pass


class InvalidLyrics(AlignmentInputError):
    pass


class UnsupportedCharacter(InvalidLyrics):
    pass


class ModelLoadError(RuntimeError):
    """The requested model could not be initialized."""
