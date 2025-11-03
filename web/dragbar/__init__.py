# dragbar/__init__.py
from __future__ import annotations
from pathlib import Path
from typing import Optional, List
import streamlit.components.v1 as components

# Point to the folder that CONTAINS index.html
_frontend = Path(__file__).parent / "frontend"
_dragbar = components.declare_component("dragbar", path=str(_frontend))

def dragbar_row(
    *,
    device: str,
    schedule: List[float],        # 24 numbers (kWh)
    duration: int,                 # contiguous hours (>=1)
    start: int,                    # initial leftmost hour
    pmf_2h: Optional[List[float]] = None,  # 12 probs (2-hour blocks); optional
    row_h: int = 44,               # px
    side_pad: int = 8,             # px, must match app CSS
    gap: int = 0,                  # px, must match app CSS
    key: Optional[str] = None,
    default: Optional[int] = None, # first render value; if None uses start
    show_label: bool = False,      # whether to force-show the 'Actual' label on rerender
    current_day: int = 1,          # day counter for schedule label
    feedback_data: Optional[dict] = None,  # real-time savings calculation data
) -> Optional[int]:
    """
    Render ONE full device row (PMF heatmap + 'Schedule' overlay + draggable 'Actual').
    Returns an int start hour when the user drops the bar; otherwise None on that rerun.
    Visuals match the existing app row so nothing else changes.
    """
    duration = max(1, min(24, int(duration)))
    start    = max(0, min(24 - duration, int(start)))
    if pmf_2h is None:
        pmf_2h = [1/12] * 12
    if default is None:
        default = start

    return _dragbar(
        device=str(device),
        schedule=list(map(float, schedule[:24] + [0.0] * max(0, 24 - len(schedule)))),
        duration=int(duration),
        start=int(start),
        pmf_2h=list(map(float, pmf_2h[:12] + [0.0] * max(0, 12 - len(pmf_2h)))),
        row_h=int(row_h),
        side_pad=int(side_pad),
        gap=int(gap),
        key=key,
        default=default,  # lets Streamlit know the initial value
        show_label=bool(show_label),
        current_day=int(current_day),
        feedback_data=feedback_data or {},
    )
