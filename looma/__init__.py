"""Public Python facade for Looma Studio, backed by the original stitching engine."""
from xiyuan_mvp import __version__

__all__ = ["StitchPipeline", "__version__"]


def __getattr__(name):
    if name == "StitchPipeline":
        from xiyuan_mvp import StitchPipeline
        return StitchPipeline
    raise AttributeError(name)
