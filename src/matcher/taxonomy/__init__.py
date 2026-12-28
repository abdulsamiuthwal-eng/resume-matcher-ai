"""Week 2: canonical skill taxonomy and alias normalization."""

from matcher.taxonomy.normalizer import (
    CompiledTaxonomy,
    SkillExtractionResult,
    extract_skills,
    load_taxonomy,
    normalize_skill_list,
)

__all__ = [
    "CompiledTaxonomy",
    "SkillExtractionResult",
    "extract_skills",
    "load_taxonomy",
    "normalize_skill_list",
]
