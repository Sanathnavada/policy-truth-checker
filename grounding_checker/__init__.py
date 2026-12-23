"""A small, conservative checker for answers against a reference document."""

from .checker import check_answer
from .coverage import check_answer_with_coverage

__all__ = ["check_answer", "check_answer_with_coverage"]
