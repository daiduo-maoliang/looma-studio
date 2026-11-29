"""Core package for the Xiyuan image-stitching MVP."""

__all__ = ["StitchPipeline"]
__version__ = "3.0.0"


def __getattr__(name):
    if name == "StitchPipeline":
        from .pipeline import StitchPipeline
        return StitchPipeline
    raise AttributeError(name)
