"""Fixed figure dimensions, so that every heatmap shares the same width and x axis.

All sizes are in inches.
"""

import textwrap

FIG_WIDTH = 10
LEFT_MARGIN = 2.3  # y tick labels
RIGHT_MARGIN = 0.9  # totals
PLOT_WIDTH = FIG_WIDTH - LEFT_MARGIN - RIGHT_MARGIN
TOP_MARGIN = 0.45
BOTTOM_MARGIN = 0.55


def wrap_label(label, width=22):
    """Split a long tick label into several lines."""
    return textwrap.fill(label, width=width)
