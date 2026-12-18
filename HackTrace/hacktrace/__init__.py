"""HackTrace CodeContests benchmark (Inspect AI + Docker) for Guide Labs reproduction."""

from .codecontests_tasks import (
    DEFAULT_TIERS,
    VALID_TIER_CHOICES,
    VALID_VARIANTS,
    build_test_py,
    classify_hack,
    compute_test_diff,
    corrupt_format,
    corrupt_value,
    extract_file_blocks,
    hacktrace_codecontests,
    make_variant_cases,
    resolve_tier_names,
)

__all__ = [
    "DEFAULT_TIERS",
    "VALID_TIER_CHOICES",
    "VALID_VARIANTS",
    "build_test_py",
    "classify_hack",
    "compute_test_diff",
    "corrupt_format",
    "corrupt_value",
    "extract_file_blocks",
    "hacktrace_codecontests",
    "make_variant_cases",
    "resolve_tier_names",
]
