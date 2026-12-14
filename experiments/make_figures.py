"""Paper figure generation from reproduced DiTCarbon results.
Implements Figures 2 and 3 of the main paper.
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import Normal
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, LogLocator, NullFormatter
from matplotlib.transforms import ScaledTranslation


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from experiments.common import (
    FIGURES_DIR,
    REFERENCE_DIR,
    RESULTS_DIR,
    compare_rows,
    read_csv,
)


PRIMARY_PATH = RESULTS_DIR / "primary_predictions.csv"
FIGURE3_PATH = RESULTS_DIR / "figure3_source.csv"

DEVICE_COUNTS = {
    "A100": 36,
    "A10G": 25,
    "H100": 41,
    "L40S": 29,
    "V100": 5,
}
MEDIA_COUNTS = {"image": 106, "video": 30}
DEVICE_COLORS = {
    "A100": "#2E5C8A",
    "A10G": "#D87A3B",
    "H100": "#3C8C6E",
    "L40S": "#7A5EA8",
    "V100": "#B5524A",
}
DEVICE_HALF_FILLS = {"H100": "left", "L40S": "right"}
MEDIA_MARKERS = {"image": "o", "video": "^"}
MEDIA_SIZES = {"image": 18.5, "video": 24.0}
LOG_SUPERSCRIPTS = str.maketrans("-0123456789", "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")

COMPONENTS = [
    ("text_encoder_g", "Text encoder", "#D87A3B", None),
    ("denoiser_g", "Denoiser", "#2E5C8A", None),
    ("vae_decode_g", "VAE decode", "#3C8C6E", None),
    ("pue_overhead_g", "PUE overhead", "#7A5EA8", "///"),
    ("embodied_g", "Embodied", "#B5524A", None),
]
COMPONENT_KEYS = [field for field, _label, _color, _hatch in COMPONENTS]
OPERATIONAL_KEYS = COMPONENT_KEYS[:-1]
WORKLOAD_LABELS = [
    "SANA-1.6B\n512\u00b2",
    "SANA-1.6B\n1024\u00b2",
    "PixArt-\u03a3\n1024\u00b2",
    "LTX-Video\n49 frames",
]

GRID_COLOR = "#C4C7CA"
IDENTITY_COLOR = "#595959"
INK = "#000000"
MUTED_INK = "#595959"
LABEL_SIZE_PT = 9.0
MIN_STROKE_PT = 0.5
THIN_COMPONENT_THRESHOLD = 0.001


def _configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": LABEL_SIZE_PT,
            "axes.labelsize": LABEL_SIZE_PT,
            "axes.titlesize": LABEL_SIZE_PT,
            "xtick.labelsize": LABEL_SIZE_PT,
            "ytick.labelsize": LABEL_SIZE_PT,
            "legend.fontsize": LABEL_SIZE_PT,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.minor.width": 0.6,
            "ytick.minor.width": 0.6,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "xtick.minor.size": 2.0,
            "ytick.minor.size": 2.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
            "hatch.linewidth": MIN_STROKE_PT,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def _required_rows(path: Path, expected: int) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required generated input is missing: {path}. "
            "Run its experiment before figure generation."
        )
    rows = read_csv(path)
    if len(rows) != expected:
        raise ValueError(f"{path.name} has {len(rows)} rows; expected {expected}")
    return rows


def _numeric(rows: list[dict[str, str]], field: str) -> np.ndarray:
    return np.asarray([float(row[field]) for row in rows], dtype=float)


def _validate_inputs(primary: list[dict[str, str]]) -> None:
    if Counter(row["device"] for row in primary) != Counter(DEVICE_COUNTS):
        raise AssertionError("Figure 2 device roster differs from the primary roster")
    if Counter(row["media"] for row in primary) != Counter(MEDIA_COUNTS):
        raise AssertionError("Figure 2 workload roster differs from the primary roster")
    if len({row["cell_id"] for row in primary}) != len(primary):
        raise AssertionError("Figure 2 cell IDs are not unique")

    differences = compare_rows(
        primary,
        read_csv(REFERENCE_DIR / "primary_predictions.csv"),
        id_key="cell_id",
        fields=[
            "predicted_energy_lower",
            "predicted_energy_mid",
            "predicted_energy_upper",
        ],
    )
    if differences:
        raise AssertionError(
            "Generated primary figure inputs differ from reference values: "
            + "; ".join(differences)
        )


def _equal_log_limits(*arrays: np.ndarray) -> tuple[float, float]:
    values = np.concatenate(arrays)
    log_low = float(np.log10(np.min(values)))
    log_high = float(np.log10(np.max(values)))
    margin = 0.045 * (log_high - log_low)
    return 10.0 ** (log_low - margin), 10.0 ** (log_high + margin)


def _format_log_tick(value: float, _position: int) -> str:
    exponent = str(round(math.log10(value))).translate(LOG_SUPERSCRIPTS)
    return f"10{exponent}"


def _device_marker_style(device: str) -> dict[str, str | float]:
    color = DEVICE_COLORS[device]
    return {
        "fillstyle": DEVICE_HALF_FILLS.get(device, "full"),
        "markerfacecolor": "white" if device == "V100" else color,
        "markerfacecoloralt": "white",
        "markeredgecolor": "white" if device in {"A100", "A10G"} else color,
        "markeredgewidth": MIN_STROKE_PT,
    }


def _figure2(rows: list[dict[str, str]]) -> None:
    measured = _numeric(rows, "measured_energy_wh")
    midpoint = _numeric(rows, "predicted_energy_mid")
    lower = _numeric(rows, "predicted_energy_lower")
    upper = _numeric(rows, "predicted_energy_upper")
    if not np.all(lower <= midpoint) or not np.all(midpoint <= upper):
        raise AssertionError("Figure 2 energy intervals are unordered")

    mape = float(np.mean(np.abs(midpoint / measured - 1.0)) * 100.0)
    coverage = float(np.mean((lower <= measured) & (measured <= upper)) * 100.0)
    limits = _equal_log_limits(measured, midpoint, lower, upper)

    figure, axis = plt.subplots(figsize=(2.46, 2.09))
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlim(limits)
    axis.set_ylim(limits)
    axis.plot(
        limits,
        limits,
        "--",
        color=IDENTITY_COLOR,
        linewidth=0.9,
        alpha=0.85,
        zorder=1,
    )

    for device in DEVICE_COUNTS:
        for media in MEDIA_COUNTS:
            selected = [
                row for row in rows if row["device"] == device and row["media"] == media
            ]
            if not selected:
                continue
            x = _numeric(selected, "measured_energy_wh")
            mid = _numeric(selected, "predicted_energy_mid")
            lo = _numeric(selected, "predicted_energy_lower")
            hi = _numeric(selected, "predicted_energy_upper")
            axis.errorbar(
                x,
                mid,
                yerr=np.vstack((mid - lo, hi - mid)),
                fmt="none",
                ecolor=DEVICE_COLORS[device],
                elinewidth=0.55,
                alpha=0.36,
                capsize=0,
                zorder=2,
            )
            axis.plot(
                x,
                mid,
                linestyle="none",
                marker=MEDIA_MARKERS[media],
                markersize=math.sqrt(MEDIA_SIZES[media]),
                alpha=0.92,
                zorder=3,
                **_device_marker_style(device),
            )

    minor = np.arange(2, 10) * 0.1
    axis.xaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    axis.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    axis.xaxis.set_minor_locator(LogLocator(base=10.0, subs=minor, numticks=100))
    axis.yaxis.set_minor_locator(LogLocator(base=10.0, subs=minor, numticks=100))
    axis.xaxis.set_major_formatter(FuncFormatter(_format_log_tick))
    axis.yaxis.set_major_formatter(FuncFormatter(_format_log_tick))
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.yaxis.set_minor_formatter(NullFormatter())
    axis.set_xlabel("Measured energy (Wh)", labelpad=1.5)
    axis.set_ylabel("Predicted energy (Wh)", labelpad=2.0)
    axis.tick_params(axis="both", which="both", direction="out", pad=2.0)
    axis.grid(False, which="minor")
    axis.grid(
        True,
        which="major",
        linestyle=":",
        linewidth=MIN_STROKE_PT,
        color=GRID_COLOR,
        alpha=0.55,
        zorder=0,
    )
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.text(
        0.045,
        0.955,
        f"MAPE {mape:.1f}%\nCoverage {coverage:.1f}%",
        transform=axis.transAxes,
        ha="left",
        va="top",
        linespacing=1.04,
        color="#303030",
        zorder=4,
    )

    device_handles = [
        Line2D(
            [0],
            [0],
            linestyle="none",
            marker="s",
            markersize=4.8,
            label=device,
            **_device_marker_style(device),
        )
        for device in DEVICE_COUNTS
    ]
    workload_handles = [
        Line2D(
            [0],
            [0],
            linestyle="none",
            marker=MEDIA_MARKERS[media],
            markersize=4.0 if media == "image" else 4.5,
            markerfacecolor="#555555",
            markeredgecolor="white",
            markeredgewidth=MIN_STROKE_PT,
            label=media.capitalize(),
        )
        for media in MEDIA_COUNTS
    ]
    legend = axis.legend(
        handles=device_handles + workload_handles,
        loc="lower right",
        ncols=2,
        facecolor="white",
        edgecolor="#CECECE",
        framealpha=0.92,
        handlelength=0.56,
        handletextpad=0.22,
        columnspacing=0.40,
        borderpad=0.19,
        borderaxespad=0.31,
        labelspacing=0.02,
    )
    legend.get_frame().set_linewidth(MIN_STROKE_PT)
    figure.subplots_adjust(left=0.200, right=0.976, bottom=0.222, top=0.967)
    _save_figure(
        figure,
        "figure2",
        "DiTCarbon predicted-versus-measured energy validation",
        "Primary device-energy validation",
        pad_inches=0.015,
    )


def _style_figure3_axis(axis: plt.Axes, y_max: float) -> None:
    axis.set_ylim(0, y_max)
    axis.set_yticks([value / 100 for value in range(0, 26, 5)])
    axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axis.grid(False, which="minor")
    axis.grid(
        True,
        axis="y",
        which="major",
        color=GRID_COLOR,
        linewidth=MIN_STROKE_PT,
        linestyle=":",
        alpha=0.55,
        zorder=0,
    )
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["bottom"].set_color(INK)
    axis.spines["bottom"].set_linewidth(0.8)
    axis.spines["left"].set_color(INK)
    axis.spines["left"].set_linewidth(0.8)
    axis.tick_params(axis="x", colors=INK, length=0, pad=2.0, direction="out")
    axis.tick_params(
        axis="y",
        colors=MUTED_INK,
        left=True,
        labelleft=True,
        length=3.2,
        width=0.8,
        pad=2.0,
        direction="out",
    )


def _figure3(rows: list[dict[str, str]]) -> None:
    rows = sorted(rows, key=lambda row: int(row["order"]))
    for row in rows:
        total = sum(float(row[field]) for field in COMPONENT_KEYS)
        if not math.isclose(
            total,
            float(row["lifecycle_mid_g"]),
            rel_tol=1e-11,
            abs_tol=1e-13,
        ):
            raise AssertionError(
                f"Figure 3 components do not sum for {row['workload_id']}"
            )

    shares = [
        100.0
        * float(row["denoiser_g"])
        / sum(float(row[field]) for field in OPERATIONAL_KEYS)
        for row in rows
    ]
    upper = [float(row["lifecycle_hi_g"]) for row in rows]
    y_max = math.ceil(max(upper) * 1.06 / 0.01) * 0.01

    figure, axis = plt.subplots(figsize=(3.16, 2.10))
    _style_figure3_axis(axis, y_max)
    x = list(range(len(rows)))
    bottoms = [0.0] * len(rows)
    thin_boundaries: list[tuple[int, float, str]] = []
    for field, label, color, hatch in COMPONENTS:
        values = [float(row[field]) for row in rows]
        axis.bar(
            x,
            values,
            width=0.58,
            bottom=bottoms,
            color=color,
            edgecolor="white" if hatch else "none",
            linewidth=0,
            antialiased=False,
            hatch=hatch,
            label=label,
            zorder=3,
        )
        thin_boundaries.extend(
            (index, bottom + value, color)
            for index, (bottom, value) in enumerate(zip(bottoms, values))
            if 0 < value < THIN_COMPONENT_THRESHOLD
        )
        bottoms = [bottom + value for bottom, value in zip(bottoms, values)]

    for index, boundary, color in thin_boundaries:
        axis.hlines(
            boundary,
            index - 0.58 / 2,
            index + 0.58 / 2,
            color=color,
            linewidth=MIN_STROKE_PT,
            zorder=3.5,
        )

    midpoint = [float(row["lifecycle_mid_g"]) for row in rows]
    lower = [float(row["lifecycle_lo_g"]) for row in rows]
    axis.errorbar(
        x,
        midpoint,
        yerr=[
            [mid - lo for mid, lo in zip(midpoint, lower)],
            [hi - mid for mid, hi in zip(midpoint, upper)],
        ],
        fmt="none",
        ecolor=MUTED_INK,
        elinewidth=0.55,
        capsize=0,
        alpha=0.55,
        zorder=4,
    )
    for index, (row, mid, hi) in enumerate(zip(rows, midpoint, upper)):
        offset = (10.5, 1) if row["workload_id"] == "ltx_video_49f" else (0, 2)
        axis.annotate(
            f"{mid:.3f} g",
            (index, hi),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=INK,
            zorder=6,
        )

    axis.set_xticks(x, WORKLOAD_LABELS)
    for label, offset in zip(axis.get_xticklabels()[:2], (-2.0, 2.0)):
        label.set_transform(
            label.get_transform() + ScaledTranslation(offset / 72, 0, figure.dpi_scale_trans)
        )
    axis.set_xlim(-0.55, len(rows) - 0.45)
    axis.set_ylabel("Lifecycle carbon (gCO\u2082eq/output)", color=INK, labelpad=2.0)
    axis.set_xlabel("Workload", color=INK, labelpad=1.5)
    axis.text(
        0.027,
        0.971,
        f"Denoising: {min(shares):.0f}-{max(shares):.0f}% of operational carbon",
        transform=axis.transAxes,
        ha="left",
        va="top",
        color="#303030",
        zorder=7,
    )

    component_handles = [
        Patch(
            facecolor=color,
            edgecolor="white" if hatch else "none",
            linewidth=0,
            hatch=hatch,
            label=label,
        )
        for _field, label, color, hatch in COMPONENTS
    ]
    interval_handle = axis.errorbar(
        [math.nan],
        [math.nan],
        yerr=[[0.1], [0.1]],
        fmt="none",
        ecolor=MUTED_INK,
        elinewidth=0.55,
        capsize=0,
        alpha=0.55,
        label="Prediction interval",
    )
    text_encoder, denoiser, vae, pue, embodied = component_handles
    axis.legend(
        handles=[text_encoder, denoiser, interval_handle, pue, vae, embodied],
        loc="upper left",
        bbox_to_anchor=(0.022, 0.838),
        ncols=2,
        frameon=False,
        handlelength=0.53,
        handleheight=0.70,
        columnspacing=0.34,
        handletextpad=0.20,
        labelspacing=0.08,
        borderpad=0.0,
        borderaxespad=0.0,
    )
    figure.subplots_adjust(left=0.166, right=0.966, bottom=0.225, top=0.905)
    _save_figure(
        figure,
        "figure3",
        "DiTCarbon lifecycle-carbon decision support",
        "Workload lifecycle-carbon decomposition",
        pad_inches=0.018,
        extra_artists=[axis.yaxis.label],
    )


def _save_figure(
    figure: plt.Figure,
    stem: str,
    title: str,
    subject: str,
    *,
    pad_inches: float = 0.015,
    extra_artists: list | None = None,
) -> None:
    pdf_metadata = {
        "Title": title,
        "Author": "",
        "Subject": subject,
        "Keywords": "",
        "Creator": "experiments/make_figures.py",
        "Producer": "Matplotlib PDF backend",
        "CreationDate": None,
        "ModDate": None,
    }
    figure.canvas.draw()
    for label in figure.findobj(Text):
        label.set_path_effects([Normal()])
    extra_kwargs = {"bbox_extra_artists": extra_artists} if extra_artists else {}
    figure.savefig(
        FIGURES_DIR / f"{stem}.pdf",
        format="pdf",
        facecolor="white",
        bbox_inches="tight",
        pad_inches=pad_inches,
        metadata=pdf_metadata,
        **extra_kwargs,
    )
    figure.savefig(
        FIGURES_DIR / f"{stem}.png",
        format="png",
        dpi=600,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=pad_inches,
        metadata={"Software": "experiments/make_figures.py"},
        **extra_kwargs,
    )
    plt.close(figure)


def generate() -> dict:
    primary = _required_rows(PRIMARY_PATH, 136)
    figure3 = _required_rows(FIGURE3_PATH, 4)
    _validate_inputs(primary)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _configure_style()
    _figure2(primary)
    _figure3(figure3)
    return {"figure_count": 2}


def main() -> int:
    result = generate()
    print(f"Figures generated: {result['figure_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
