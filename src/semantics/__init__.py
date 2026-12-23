"""
Semantic Task Graph Extraction & Global Skill Library (`src/semantics/`).

Bridges macro symbolic task plans (recipes, repair manuals, preconditions/postconditions)
with micro physically-certified 3D manipulation primitives ("gestemes" / atomic skills)
grounded in Praxis contact-state transitions and Opsis 3D objects.
"""

from src.semantics.skill_library import (
    DEFAULT_SKILL_LIBRARY_PATH,
    build_skill_library_catalog,
    load_skill_library_catalog,
)
from src.semantics.task_graph_extractor import (
    CANONICAL_SKILLS,
    SKILL_CATEGORIES,
    extract_semantic_task_graph,
    segment_physics_events,
)

__all__ = [
    "CANONICAL_SKILLS",
    "SKILL_CATEGORIES",
    "DEFAULT_SKILL_LIBRARY_PATH",
    "extract_semantic_task_graph",
    "segment_physics_events",
    "build_skill_library_catalog",
    "load_skill_library_catalog",
]
