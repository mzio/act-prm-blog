"""
Frame rendering and RHAE scoring for ARC-AGI-3

None of these need a game session. Only the PNG and ANSI renderers import the toolkit (for its
palette).
"""

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

HEX_DIGITS = "0123456789abcdef"

# Claude downscales images whose long edge exceeds this many pixels
MAX_IMAGE_EDGE = 1568

# Frame strips: pixels between panels, label band height, font size and colors
STRIP_GAP = 8
STRIP_LABEL_HEIGHT = 44
STRIP_FONT_SIZE = 28
STRIP_BACKGROUND = (255, 255, 255)
STRIP_LABEL_COLOR = (0, 0, 0)
STRIP_EMPTY_PANEL = (200, 200, 200)

# Cap each level's score at 1.15, as the official scorecard does
LEVEL_SCORE_CAP = 1.15


def render_grid(grid: Any, frame_format: str = "hex") -> str:
    """
    Render one 64x64 frame as text.

    Formats:
    - "hex": one hex digit per cell (color 0-15 as 0-f), a row label per line, and a two-line x
      ruler. It takes about a third of the tokens of "list".
    - "list": each row as a Python list of ints, as in the official benchmarking harness. Use it
      for parity.

    Args:
        grid (Any): The frame, a 64x64 array of color indices.
        frame_format (str): "hex" or "list".

    Returns:
        str: The rendered frame.

    Raises:
        ValueError: If `frame_format` is neither "hex" nor "list".
    """
    arr = np.asarray(grid)
    if frame_format == "list":
        return "\n".join(f"  {row}" for row in arr.tolist())
    if frame_format != "hex":
        raise ValueError(f"Unknown frame_format: {frame_format!r} (expected 'hex' or 'list')")

    width = arr.shape[1]
    tens = "".join(str(x // 10) if x % 10 == 0 else " " for x in range(width))
    ones = "".join(str(x % 10) for x in range(width))
    lines = [f"      x {tens}", f"        {ones}"]
    for y, row in enumerate(arr.tolist()):
        lines.append(f"y={y:02d} | {''.join(HEX_DIGITS[int(v)] for v in row)}")
    return "\n".join(lines)


def _frame_to_rgb(grid: Any, scale: int) -> np.ndarray:
    """
    Convert one frame to an RGB array in the official palette.

    We use the palette human players see (`arc_agi.rendering.COLOR_MAP`), and draw each cell as a
    `scale` x `scale` block. Like the toolkit, we render values outside 0-15 black. Unlike the
    toolkit's `frame_to_rgb_array` (a Python loop over pixels), we vectorize the conversion.

    Args:
        grid (Any): The frame, a 64x64 array of color indices.
        scale (int): Pixels per cell.

    Returns:
        np.ndarray: The image, of shape (64 * scale, 64 * scale, 3) and dtype uint8.
    """
    from arc_agi.rendering import COLOR_MAP, hex_to_rgb

    palette = np.zeros((256, 3), dtype=np.uint8)
    for value, hex_color in COLOR_MAP.items():
        palette[value] = hex_to_rgb(hex_color)
    arr = np.asarray(grid).astype(np.intp) & 0xFF
    return palette[arr].repeat(scale, axis=0).repeat(scale, axis=1)


def _png_bytes(rgb: np.ndarray) -> bytes:
    """
    Encode an RGB array as PNG bytes.
    """
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def frame_to_png(grid: Any, scale: int = 8) -> bytes:
    """
    Render one frame as PNG bytes in the official palette.

    Args:
        grid (Any): The frame, a 64x64 array of color indices.
        scale (int): Pixels per cell.

    Returns:
        bytes: The PNG file contents.
    """
    return _png_bytes(_frame_to_rgb(grid, scale))


@dataclass(frozen=True)
class StripLayout:
    """
    Pixel layout of a frame strip: labeled panels side by side, oldest on the left.

    Attributes:
        num_frames (int): Panels in the strip.
        scale (int): Pixels per cell.
        gap (int): Pixels between panels.
        label_height (int): Height of the label band above the panels.
    """

    num_frames: int
    scale: int
    gap: int = STRIP_GAP
    label_height: int = STRIP_LABEL_HEIGHT

    @property
    def panel_size(self) -> int:
        """
        Return the width and height of one panel, in pixels.
        """
        return 64 * self.scale

    @property
    def width(self) -> int:
        """
        Return the width of the strip, in pixels.
        """
        return self.num_frames * self.panel_size + (self.num_frames - 1) * self.gap

    @property
    def height(self) -> int:
        """
        Return the height of the strip, in pixels.
        """
        return self.label_height + self.panel_size

    def get_panel_origin(self, index: int) -> tuple[int, int]:
        """
        Return the top-left pixel (x, y) of a panel's grid, counting panels from 0 on the left.
        """
        return index * (self.panel_size + self.gap), self.label_height


def strip_scale(num_frames: int, max_scale: int = 8, max_width: int = MAX_IMAGE_EDGE) -> int:
    """
    Choose the largest scale, up to `max_scale`, that keeps a strip within `max_width` pixels.

    Claude downscales images whose long edge exceeds 1568 pixels. That blurs the cell grid. We
    instead shrink the cells ourselves, to a whole number of pixels each.

    Args:
        num_frames (int): Panels in the strip.
        max_scale (int): Largest scale to use, in pixels per cell.
        max_width (int): Widest strip to allow, in pixels.

    Returns:
        int: Pixels per cell, at least 1.
    """
    usable = max_width - (num_frames - 1) * STRIP_GAP
    return max(1, min(max_scale, usable // (64 * num_frames)))


def strip_labels(num_frames: int) -> list[str]:
    """
    Label the panels of a strip, oldest first: "Frame t-2", "Frame t-1", "Frame t (current)".
    """
    return [f"Frame t-{num_frames - 1 - i}" for i in range(num_frames - 1)] + ["Frame t (current)"]


def frames_to_strip_png(
    grids: list[Any | None],
    scale: int = 8,
    labels: list[str] | None = None,
) -> bytes:
    """
    Render frames side by side as one labeled PNG, oldest on the left.

    We draw each frame as a panel in the official palette, with its label in a band above it (28 px
    font, smaller for narrow panels). The last grid is the current frame. We draw a None grid as an
    empty gray panel: early in a level, the env passes None for history the agent hasn't seen yet.
    The strip then keeps its layout, and the current panel never moves.

    Args:
        grids (list[Any | None]): The frames, each a 64x64 array of color indices or None,
            oldest first.
        scale (int): Pixels per cell.
        labels (list[str] | None): One label per frame. None uses `strip_labels`.

    Returns:
        bytes: The PNG file contents.

    Example:
        >>> png = frames_to_strip_png([grid_t2, grid_t1, grid_t], scale=8)
        >>> Image.open(io.BytesIO(png)).size
        (1552, 556)
    """
    from PIL import Image, ImageDraw, ImageFont

    labels = labels or strip_labels(len(grids))
    layout = StripLayout(num_frames=len(grids), scale=scale)
    strip = Image.new("RGB", (layout.width, layout.height), STRIP_BACKGROUND)
    draw = ImageDraw.Draw(strip)
    # Shrink the font until the longest label fits its panel (e.g., narrow panels at large N)
    font_size = STRIP_FONT_SIZE
    font = ImageFont.load_default(size=font_size)
    while font_size > 8 and max(draw.textlength(label, font=font) for label in labels) > layout.panel_size - 8:
        font_size -= 2
        font = ImageFont.load_default(size=font_size)
    for index, (grid, label) in enumerate(zip(grids, labels)):
        x0, y0 = layout.get_panel_origin(index)
        if grid is None:
            panel = Image.new("RGB", (layout.panel_size, layout.panel_size), STRIP_EMPTY_PANEL)
        else:
            panel = Image.fromarray(_frame_to_rgb(grid, scale), mode="RGB")
        strip.paste(panel, (x0, y0))
        # Center the label in the band above its panel
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        text_x = x0 + (layout.panel_size - (right - left)) // 2
        text_y = (layout.label_height - (bottom - top)) // 2 - top
        draw.text((text_x, text_y), label, fill=STRIP_LABEL_COLOR, font=font)
    return _png_bytes(np.asarray(strip))


def frame_to_ansi(grid: Any) -> str:
    """
    Render one frame for a truecolor terminal in the official palette.

    We draw each pair of rows as one line of upper half-blocks (▀): the foreground shows one cell,
    and the background shows the cell below. A 64x64 frame takes 64 columns and 32 lines. We only
    emit color codes where colors change. Inside tmux, enable truecolor first
    (`set -ga terminal-overrides ",*:Tc"`).

    Args:
        grid (Any): The frame, a 64x64 array of color indices.

    Returns:
        str: The frame as ANSI escape codes and half-blocks.
    """
    from arc_agi.rendering import COLOR_MAP, hex_to_rgb

    palette = {value: hex_to_rgb(hex_color) for value, hex_color in COLOR_MAP.items()}
    arr = np.asarray(grid)
    height, width = arr.shape
    lines = []
    for y in range(0, height, 2):
        parts, last = [], None
        for x in range(width):
            top = palette.get(int(arr[y, x]), (0, 0, 0))
            bottom = palette.get(int(arr[y + 1, x]), (0, 0, 0)) if y + 1 < height else (0, 0, 0)
            if (top, bottom) != last:
                parts.append(f"\x1b[38;2;{top[0]};{top[1]};{top[2]}m\x1b[48;2;{bottom[0]};{bottom[1]};{bottom[2]}m")
                last = (top, bottom)
            parts.append("▀")
        lines.append("".join(parts) + "\x1b[0m")
    return "\n".join(lines)


# Lines of a rendered text grid: the hex format's x ruler and `y=NN |` rows, or the list format's rows
_GRID_LINE = re.compile(r"^(\s+x [0-9 ]+|\s+[0-9]{10,}|y=\d\d \| [0-9a-f]+|\s+\[\d+(, \d+)*\])\s*$")
OMITTED_GRID = "[frame grid omitted from earlier context]"


def omit_frame_grids(text: str, placeholder: str = OMITTED_GRID) -> str:
    """
    Replace every rendered text grid in an observation with a one-line placeholder.

    A grid is a run of at least 8 consecutive grid lines (`render_grid`'s hex or list format). The
    rest of the observation (status, diff, actions, narration reminder) stays unchanged.

    Args:
        text (str): Observation text.
        placeholder (str): Line to put in place of each grid.

    Returns:
        str: The text without its grids.

    Example:
        >>> omit_frame_grids("Frame:\\n" + render_grid(grid) + "\\n\\nAvailable actions: ACTION1")
        'Frame:\\n[frame grid omitted from earlier context]\\n\\nAvailable actions: ACTION1'
    """
    lines = text.split("\n")
    output: list[str] = []
    run: list[str] = []
    for line in [*lines, None]:
        if line is not None and _GRID_LINE.match(line):
            run.append(line)
            continue
        # Close the current run of grid lines: replace a long run, keep a short one
        output.extend([placeholder] if len(run) >= 8 else run)
        run = []
        if line is not None:
            output.append(line)
    return "\n".join(output)


def describe_diff(prev: Any | None, cur: Any, max_cells: int = 40) -> str:
    """
    Describe what changed between two frames.

    We list the changed cells when there are at most `max_cells`, and give a count and bounding box
    otherwise. The line tells the model what its action did, without comparing two 4k-cell grids
    itself.

    Args:
        prev (Any | None): The previous frame, or None at the start.
        cur (Any): The current frame.
        max_cells (int): Most cells to list one by one.

    Returns:
        str: One sentence about the change.
    """
    if prev is None:
        return "No previous frame."
    a, b = np.asarray(prev), np.asarray(cur)
    if a.shape != b.shape:
        return f"The grid changed shape: {a.shape} -> {b.shape}."
    ys, xs = np.nonzero(a != b)
    if len(xs) == 0:
        return "No cells changed."
    bbox = f"x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()}"
    if len(xs) > max_cells:
        return f"{len(xs)} cells changed, within {bbox}."
    cells = ", ".join(
        f"({x},{y}): {HEX_DIGITS[int(a[y, x])]}->{HEX_DIGITS[int(b[y, x])]}"
        for y, x in zip(ys.tolist(), xs.tolist())
    )
    return f"{len(xs)} cells changed, within {bbox}: {cells}"


def get_level_score(baseline_actions: int, actions_taken: int, solved: bool, exponent: float = 2.0) -> float:
    """
    Compute the RHAE score of one level.

    We score `min((baseline / actions)^exponent, 1.15)`, or 0 for an unsolved level. Count every
    action spent on the level in `actions_taken`, including failed attempts and the RESETs between
    them (as the official scorecard does). The official score squares the ratio (`exponent` 2).
    `exponent` 1 gives a linear efficiency reward for training.

    Args:
        baseline_actions (int): Human baseline actions for the level.
        actions_taken (int): All actions spent on the level.
        solved (bool): Whether the agent solved the level.
        exponent (float): Power of the efficiency ratio (2: official RHAE).

    Returns:
        float: The level score, in [0, 1.15].
    """
    if not solved or actions_taken <= 0 or baseline_actions <= 0:
        return 0.0
    return min((baseline_actions / actions_taken) ** exponent, LEVEL_SCORE_CAP)


def get_game_score(level_scores: list[float]) -> float:
    """
    Compute the RHAE score of one game over all of its levels.

    We weight each level score by its 1-indexed level number, then cap the average at the solved
    levels' share of the weights (as `arc_agi.scorecard` does). Unsolved levels score 0. For
    example, solving 4 of 5 levels caps the game at 10/15.

    Args:
        level_scores (list[float]): The score of every level of the game, in level order.

    Returns:
        float: The game score.
    """
    if not level_scores:
        return 0.0
    weights = list(range(1, len(level_scores) + 1))
    total = sum(weights)
    score = sum(w * s for w, s in zip(weights, level_scores)) / total
    solved_share = sum(w for w, s in zip(weights, level_scores) if s > 0) / total
    return min(score, solved_share)
