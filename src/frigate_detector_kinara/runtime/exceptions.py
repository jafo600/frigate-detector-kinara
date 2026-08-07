"""Exceptions raised by the Kinara runtime."""


class KinaraError(Exception):
    """Base exception for all Kinara runtime errors."""


class KinaraSdkNotAvailableError(KinaraError):
    """Raised when the proprietary Kinara SDK cannot be imported."""


class KinaraConnectionError(KinaraError):
    """Raised when a connection to the Kinara runtime cannot be established."""


class KinaraModelError(KinaraError):
    """Raised when a model cannot be loaded or initialized."""


class KinaraInferenceError(KinaraError):
    """Raised when an inference request fails."""


class KinaraConfigurationError(KinaraError):
    """Raised when the runtime configuration is invalid."""
