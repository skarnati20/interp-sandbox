"""Lightweight token-budget validation shared by collectors and extraction."""

from typing import Optional


def validate_sequence_limit(max_seq_len: Optional[int]) -> None:
    """Require an unlimited context or a positive integer sequence length."""
    if max_seq_len is not None and (
        isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len <= 0
    ):
        raise ValueError("max_seq_len must be a positive integer or None")


def validate_generation_budget(max_seq_len: Optional[int], max_new_tokens: int) -> None:
    """Validate generation and leave at least one position for the prompt."""
    validate_sequence_limit(max_seq_len)
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    if max_seq_len is not None and max_new_tokens >= max_seq_len:
        raise ValueError("max_new_tokens must be smaller than max_seq_len to leave room for the prompt")
