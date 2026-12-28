class DocSearchError(Exception):
    """Base exception for domain errors."""


class IndexNotFoundError(DocSearchError):
    """Raised when an index manifest does not exist."""


class IncompatibleIndexError(DocSearchError):
    """Raised when an index cannot be used with the requested configuration."""


class CorruptIndexError(DocSearchError):
    """Raised when persisted index data fails validation."""


class EmptyQueryError(DocSearchError):
    """Raised when a search query contains no usable text."""
