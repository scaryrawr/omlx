"""Shared block-boundary rules for external and resumable prefill."""

from collections.abc import Sequence


def clamp_prefill_chunk_to_boundary(
    chunk_tokens: int, *, cache_tokens: int, block_size: int
) -> int:
    """Cap a non-empty chunk at the next cache block boundary.

    ``cache_tokens`` includes any reused prefix; ``block_size`` must be
    positive. Callers handle empty input and apply memory guards afterward.
    """
    next_boundary = ((cache_tokens // block_size) + 1) * block_size
    return max(1, min(chunk_tokens, next_boundary - cache_tokens))


def chunk_end_outside_spans(
    spans: Sequence[tuple[int, int]], start: int, end: int
) -> int:
    """Move a chunk end out of a span that one forward must cover.

    A chunk that would cut a later span ends where that span starts; a chunk
    that starts inside a span runs to its end. ``spans`` are half-open token
    ranges in the coordinates of ``start`` and ``end``.
    """
    for span_start, span_end in spans:
        if span_start < end < span_end:
            return span_start if span_start > start else span_end
    return end


def spread_throttled_chunk(
    throttled_tokens: int, span_tokens: int, grid_tokens: int
) -> int:
    """Size even chunks for a throttled span that ends at a stop.

    A ``throttled_tokens`` below the span is on the ``grid_tokens`` grid, as
    the throttle returns it. The result stays on that grid, is at most
    ``throttled_tokens``, and covers the span in as many forwards.
    """
    if throttled_tokens >= span_tokens:
        return throttled_tokens
    span_units = -(-span_tokens // grid_tokens)
    forwards = -(-span_units // (throttled_tokens // grid_tokens))
    return -(-span_units // forwards) * grid_tokens


def should_emit_prefill_boundary(
    *, total_tokens: int, block_size: int, last_emitted_tokens: int
) -> bool:
    """Identify a new, non-empty block boundary with a positive block size.

    Snapshot emission and updates to the last-emitted count belong to callers.
    """
    return (
        total_tokens > 0
        and total_tokens % block_size == 0
        and last_emitted_tokens < total_tokens
    )
