"""
new_sender - Refactored sender module with improved frame caching and error tracking

Key components:
- FrameCache: Cache for unacked frames with timeout detection and smart cleanup
- CachedFrameUnit: Individual cache unit containing frame data and timing info
- FrameAssembler: Assembles frame data from partial inputs
- ErrorTracker: Global error tracking for cumulative packet loss errors
- ErrorFrame: Represents accumulated error at a specific frame
- PendingRefresh: Tracks pending refresh operations with rollback support
- MVSenderV2: Main sender class integrating all components
"""

from .frame_cache import (
    FrameCache,
    CachedFrameUnit,
    FrameAssembler,
    FrameState,
    create_frame_cache_with_assembler,
)

from .error_tracker import (
    ErrorTracker,
    ErrorFrame,
    PendingRefresh,
)

from .sender_v2 import MVSenderV2

__all__ = [
    "FrameCache",
    "CachedFrameUnit",
    "FrameAssembler",
    "FrameState",
    "create_frame_cache_with_assembler",
    "ErrorTracker",
    "ErrorFrame",
    "PendingRefresh",
    "MVSenderV2",
]