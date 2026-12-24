"""Exceptions raised by the package."""


class DvfError(Exception):
    """Base class of every error raised on purpose by the package."""


class DataError(DvfError):
    """The input data do not have the expected content."""


class ConfigError(DvfError):
    """The parameter file is invalid."""


class FitError(DvfError):
    """An estimator could not be fitted."""
