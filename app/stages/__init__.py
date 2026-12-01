"""Analysis stages package."""

from app.stages.base import BaseStage, StageOutput
from app.stages.placeholder import PlaceholderStage
from app.stages.registry import (
    DuplicateStageIdError,
    EmptyRegistryError,
    StageRegistry,
    StageRegistryError,
    get_default_registry,
)
from app.stages.requirements import RequirementsExtractionStage

__all__ = [
    "BaseStage",
    "DuplicateStageIdError",
    "EmptyRegistryError",
    "PlaceholderStage",
    "RequirementsExtractionStage",
    "StageOutput",
    "StageRegistry",
    "StageRegistryError",
    "get_default_registry",
]
