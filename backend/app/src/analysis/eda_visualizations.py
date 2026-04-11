import csv
import sys
import math
import logging
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
from collections import Counter, defaultdict


PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "eda"
CSV_PATH = DATA_DIR / "frame_level_features.csv"
FIGURES_DIR = DATA_DIR / "figures"
DEFAULT_FPS = 30.0  # Assumed FPS for duration calculations; keep aligned with exploratory_analysis
CUSTOM_BASE_PALETTE = [
    "#003F5C",  # deep indigo blue
    "#38b000",  # vibrant green
    "#1e6091",  # emerald green
    "#70e000",  # aqua green
    "#1E6091",  # denim blue
    "#c52233",  # bright cyan
    "#1a759f",  # fresh green
    "#9ef01a",  # navy blue
    "#00B4D8",  # electric teal
    "#70e000",  # midnight blue
]
DESIRED_ZONE_ORDER = [
    "out_of_goal",
    "lower_left",
    "middle_left",
    "upper_left",
    "upper_center",
    "center",
    "lower_center",
    "lower_right",
    "middle_right",
    "upper_right",
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("eda_visualizations")

matplotlib.use("Agg")

def load_dataset(
    csv_path: Path,
) -> Tuple[
    Counter,
    Counter,
    Dict[str, List[float]],
    Dict[int, List[float]],
    Dict[str, List[Tuple[float, float]]],
    Dict[str, int],
    Dict[str, str],
    Dict[str, int],
]:
    """Load precomputed frame features and aggregate for plotting."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    zone_counts: Counter = Counter()
    feature_by_zone: Dict[str, List[float]] = defaultdict(list)
    feature_by_goal: Dict[int, List[float]] = defaultdict(list)
    ball_positions: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    frames_by_video: Dict[str, int] = defaultdict(int)
    zone_by_video: Dict[str, str] = {}
    score_by_video: Dict[str, int] = {}

    with open(csv_path, "r", newline="") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            zone = row.get("zone_name", "unknown")
            zone_counts[zone] += 1
            video = row.get("video", "unknown")
            frames_by_video[video] += 1
            zone_by_video.setdefault(video, zone)

            try:
                score_value = int(float(row.get("zone_value", "0")))
            except ValueError:
                score_value = 0
            score_by_video.setdefault(video, score_value)

            try:
                is_goal = int(float(row.get("is_goal", 0)))
            except ValueError:
                is_goal = 0

            # Feature examples: right_wrist_y (height of shooting arm) and center_mass_y
            try:
                wrist_y = float(row.get("right_wrist_y", "nan"))
            except ValueError:
                wrist_y = math.nan
            if not math.isnan(wrist_y):
                feature_by_zone[zone].append(wrist_y)

            try:
                center_mass_y = float(row.get("center_mass_y", "nan"))
            except ValueError:
                center_mass_y = math.nan
            if not math.isnan(center_mass_y):
                feature_by_goal[is_goal].append(center_mass_y)

            # Normalised ball position
            try:
                ball_x = float(row.get("ball_norm_x", "nan"))
                ball_y = float(row.get("ball_norm_y", "nan"))
            except ValueError:
                ball_x = ball_y = math.nan

            if not math.isnan(ball_x) and not math.isnan(ball_y):
                ball_positions[zone].append((ball_x, ball_y))

    zone_video_counts: Counter = Counter(zone_by_video.values())

    for zone in DESIRED_ZONE_ORDER:
        zone_counts.setdefault(zone, 0)
        zone_video_counts.setdefault(zone, 0)

    return (
        zone_counts,
        zone_video_counts,
        feature_by_zone,
        feature_by_goal,
        ball_positions,
        frames_by_video,
        zone_by_video,
        score_by_video,
    )


def build_zone_palette(zones: List[str]) -> Tuple[List, Dict[str, Tuple[float, float, float]]]:
    if not zones:
        return [], {}

    if sns is not None:
        base_colors = sns.color_palette(CUSTOM_BASE_PALETTE)
        colors = [base_colors[i % len(base_colors)] for i in range(len(zones))]
    elif plt is not None:
        colors = plt.cm.tab10(np.linspace(0, 1, len(zones)))
    else:
        colors = [(0.2, 0.4, 0.6)] * len(zones)

    palette_list = list(colors)
    palette_dict = {zone: palette_list[idx] for idx, zone in enumerate(zones)}
    return palette_list, palette_dict


def plot_zone_distribution(
    zone_frame_counts: Counter,
    zone_video_counts: Counter,
    zones: List[str],
    palette_list: List,
    output_path: Path,
) -> None:
    """Dual bar chart showing zone distribution by videos and by frames."""
    if plt is None:
        return
    if sns is None:
        logger.warning("Seaborn not available; falling back to Matplotlib bar chart.")
        # Fallback to original single bar chart
        counts = [zone_frame_counts.get(z, 0) for z in zones]
        plt.figure(figsize=(10, 5))
        bars = plt.bar(zones, counts, color="#1f77b4")
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("Frames")
        plt.title("Distribución de frames por zona de impacto")
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(count), ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.close()
        logger.info("Saved zone distribution bar chart to %s", output_path)
        return

    sns.set_theme(style="whitegrid")

    df_videos = pd.DataFrame(
        {"zone": zones, "count": [zone_video_counts.get(z, 0) for z in zones]}
    )
    df_frames = pd.DataFrame(
        {"zone": zones, "count": [zone_frame_counts.get(z, 0) for z in zones]}
    )

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    sns.barplot(
        data=df_videos,
        x="zone",
        y="count",
        hue="zone",
        palette=palette_list,
        ax=axes[0],
        order=zones,
        legend=False,
        dodge=False,
    )
    axes[0].set_title("Distribución de zonas por cantidad de videos", fontsize=14, weight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Videos", fontsize=12)
    axes[0].tick_params(axis="x", labelsize=11)
    axes[0].tick_params(axis="y", labelsize=10)
    axes[0].set_facecolor("#f7f7f7")
    for spine in axes[0].spines.values():
        spine.set_visible(False)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%d", padding=3, fontsize=10, color="#333333")

    sns.barplot(
        data=df_frames,
        x="zone",
        y="count",
        hue="zone",
        palette=palette_list,
        ax=axes[1],
        order=zones,
        legend=False,
        dodge=False,
    )
    axes[1].set_title("Distribución de frames por zona de impacto", fontsize=14, weight="bold")
    axes[1].set_xlabel("Zona de impacto", fontsize=12)
    axes[1].set_ylabel("Frames", fontsize=12)
    axes[1].tick_params(axis="x", rotation=45, labelsize=11)
    axes[1].tick_params(axis="y", labelsize=10)
    axes[1].set_facecolor("#f7f7f7")
    for spine in axes[1].spines.values():
        spine.set_visible(False)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%d", padding=3, fontsize=10, color="#333333")

    fig.tight_layout(h_pad=2.2)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved dual zone distribution chart to %s", output_path)


def plot_wrist_boxplot(
    feature_by_zone: Dict[str, List[float]],
    zones: List[str],
    palette_dict: Dict[str, Tuple[float, float, float]],
    output_path: Path,
) -> None:
    """Boxplot of right wrist Y coordinate grouped by impact zone."""
    if plt is None:
        return

    zones_filtered = [z for z in zones if feature_by_zone.get(z)]
    data = [feature_by_zone[z] for z in zones_filtered]

    if not data:
        logger.warning("No wrist data available for boxplot.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    boxplot = ax.boxplot(
        data,
        labels=zones_filtered,
        patch_artist=True,
    )
    for patch, zone in zip(boxplot["boxes"], zones_filtered):
        color = palette_dict.get(zone, (0.2, 0.4, 0.6))
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    for median in boxplot["medians"]:
        median.set_color("#333333")
        median.set_linewidth(1.5)

    ax.set_xticklabels(zones_filtered, rotation=45, ha="right", fontsize=11)
    ax.set_ylabel("Coordenada Y muñeca derecha (px)", fontsize=12)
    ax.set_title("Altura de la muñeca derecha por zona de impacto", fontsize=14, weight="bold")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)
    ax.set_facecolor("#f9f9f9")
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved wrist-height boxplot to %s", output_path)


def plot_center_mass_histograms(feature_by_goal: Dict[int, List[float]], output_path: Path) -> None:
    """Histogram of center-of-mass Y for goals vs misses."""
    if plt is None:
        return

    if not feature_by_goal:
        logger.warning("No center-of-mass data available for histogram.")
        return

    plt.figure(figsize=(8, 5))
    bins = 30
    colors = {1: "#2ca02c", 0: "#d62728"}
    labels = {1: "Gol", 0: "No gol"}

    for goal_flag, values in feature_by_goal.items():
        if values:
            plt.hist(values, bins=bins, alpha=0.6, color=colors.get(goal_flag, "#7f7f7f"), label=labels.get(goal_flag, str(goal_flag)))

    plt.xlabel("Centro de masa Y (px)")
    plt.ylabel("Frames")
    plt.title("Distribución del centro de masa según gol")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info("Saved center-of-mass histogram to %s", output_path)


def plot_ball_scatter(
    ball_positions: Dict[str, List[Tuple[float, float]]],
    zones: List[str],
    palette_dict: Dict[str, Tuple[float, float, float]],
    output_path: Path,
) -> None:
    """Scatter plot of normalised ball impact positions per zone."""
    if plt is None:
        return

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.grid(False)
    for zone in zones:
        points = ball_positions.get(zone, [])
        if not points:
            continue
        xs, ys = zip(*points)
        color = palette_dict.get(zone, None)
        ax.scatter(xs, ys, s=42, alpha=0.65, label=zone, color=color, edgecolors="white", linewidth=0.6)

    grid_color = "#b0b0b0"
    grid_width = 1.2
    ax.axvline(1 / 3, color=grid_color, linestyle="--", linewidth=grid_width)
    ax.axvline(2 / 3, color=grid_color, linestyle="--", linewidth=grid_width)
    ax.axhline(1 / 3, color=grid_color, linestyle="--", linewidth=grid_width)
    ax.axhline(2 / 3, color=grid_color, linestyle="--", linewidth=grid_width)
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_xticks([0, 1 / 3, 2 / 3, 1])
    ax.set_xticklabels(["0", "1/3", "2/3", "1"])
    ax.set_yticks([1, 2 / 3, 1 / 3, 0])
    ax.set_yticklabels(["1", "2/3", "1/3", "0"])
    ax.set_aspect("equal")
    ax.set_xlabel("Posición X normalizada", fontsize=12)
    ax.set_ylabel("Posición Y normalizada", fontsize=12)
    ax.set_title("Impactos del balón normalizados por zona", fontsize=14, weight="bold")
    ax.set_facecolor("#f9f9f9")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(fontsize=9, loc="upper right", framealpha=0.9, title="Zona", title_fontsize=10)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved ball impact scatter to %s", output_path)


def plot_feature_boxplot_from_df(
    df: pd.DataFrame,
    feature: str,
    ylabel: str,
    title: str,
    zones: List[str],
    palette_dict: Dict[str, Tuple[float, float, float]],
    output_path: Path,
) -> None:
    if plt is None or df.empty or feature not in df.columns:
        return

    ordered_df = df[df["zone_name"].isin(zones)].copy()
    if ordered_df.empty:
        logger.warning("No data available to plot %s boxplot.", feature)
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    box = ax.boxplot(
        [ordered_df[ordered_df["zone_name"] == zone][feature].dropna() for zone in zones],
        labels=zones,
        patch_artist=True,
    )

    for patch, zone in zip(box["boxes"], zones):
        color = palette_dict.get(zone, (0.2, 0.4, 0.6))
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for median in box["medians"]:
        median.set_color("#1c1c1c")
        median.set_linewidth(1.6)

    ax.set_facecolor("#f9f9f9")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)

    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xlabel("Zona de impacto", fontsize=12)
    ax.set_title(title, fontsize=14, weight="bold")
    ax.tick_params(axis="x", rotation=45, labelsize=11)
    ax.tick_params(axis="y", labelsize=10)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s boxplot to %s", feature, output_path)


def plot_feature_trend_by_zone(
    df: pd.DataFrame,
    feature: str,
    ylabel: str,
    title: str,
    zones: List[str],
    palette_dict: Dict[str, Tuple[float, float, float]],
    output_path: Path,
    bins: int = 10,
) -> None:
    if plt is None or sns is None or df.empty or feature not in df.columns:
        return

    filtered = df[df["zone_name"].isin(zones)].copy()
    if filtered.empty:
        logger.warning("No data available to plot trend for %s.", feature)
        return

    filtered["frame_bin"] = pd.cut(
        filtered["frame_position"],
        bins=np.linspace(0, 1, bins + 1),
        labels=range(bins),
        include_lowest=True,
    )
    trend = (
        filtered.groupby(["zone_name", "frame_bin"])[feature]
        .median()
        .reset_index()
        .dropna()
    )
    if trend.empty:
        logger.warning("Insufficient data to plot trend for %s.", feature)
        return

    trend["frame_bin"] = trend["frame_bin"].astype(int)
    trend["frame_position"] = (trend["frame_bin"] + 0.5) / bins

    fig, ax = plt.subplots(figsize=(10, 6))
    for zone in zones:
        zone_trend = trend[trend["zone_name"] == zone]
        if zone_trend.empty:
            continue
        color = palette_dict.get(zone, None)
        ax.plot(
            zone_trend["frame_position"],
            zone_trend[feature],
            marker="o",
            linewidth=2,
            label=zone,
            color=color,
        )

    ax.set_facecolor("#f9f9f9")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.4)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xlim(0, 1)
    ax.set_xlabel("Proporción del video (0=inicio, 1=impacto)", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, weight="bold")
    ax.legend(title="Zona", fontsize=9, title_fontsize=10, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved trend plot for %s to %s", feature, output_path)


def summarize_counts(counts: List[int]) -> Tuple[int, float, float, int, int, float, float, float, float]:
    arr = np.array(counts, dtype=float)
    durations = arr / DEFAULT_FPS if DEFAULT_FPS else arr
    return (
        len(counts),
        float(np.mean(arr)),
        float(np.std(arr)),
        int(np.min(arr)),
        int(np.max(arr)),
        float(np.mean(durations)),
        float(np.std(durations)),
        float(np.min(durations)),
        float(np.max(durations)),
    )


def plot_frames_summary_tables(
    frames_by_video: Dict[str, int],
    zone_by_video: Dict[str, str],
    score_by_video: Dict[str, int],
    output_dir: Path,
) -> None:
    if plt is None or not frames_by_video:
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    counts = list(frames_by_video.values())
    total_videos, avg, std, min_frames, max_frames, avg_dur, std_dur, min_dur, max_dur = summarize_counts(counts)

    logger.info("Duration metrics assume %.1f FPS", DEFAULT_FPS)

    overall_headers = [
        "Total videos",
        "Prom. frames",
        "Desv. frames",
        "Mín. frames",
        "Máx. frames",
        "Prom. duración (s)",
        "Desv. duración",
        "Mín. duración",
        "Máx. duración",
    ]
    overall_row = [
        f"{total_videos}",
        f"{avg:.1f}",
        f"{std:.1f}",
        f"{min_frames}",
        f"{max_frames}",
        f"{avg_dur:.2f}",
        f"{std_dur:.2f}",
        f"{min_dur:.2f}",
        f"{max_dur:.2f}",
    ]
    _render_table(
        [overall_headers, overall_row],
        "Resumen general de frames por video",
        output_dir / "frames_per_video_summary.png",
        column_widths=[0.12, 0.14, 0.14, 0.14, 0.14, 0.18, 0.16, 0.16, 0.16],
    )

    zone_groups: Dict[str, List[int]] = defaultdict(list)
    for video, zone in zone_by_video.items():
        zone_groups[zone].append(frames_by_video[video])

    zone_headers = [
        "Zona",
        "Videos",
        "Prom. frames",
        "Desv. frames",
        "Mín. frames",
        "Máx. frames",
        "Prom. duración (s)",
        "Desv. duración",
        "Mín. duración",
        "Máx. duración",
    ]
    zone_rows = []
    for zone in sorted(zone_groups.keys()):
        stats = summarize_counts(zone_groups[zone])
        zone_rows.append(
            [
                zone,
                f"{stats[0]}",
                f"{stats[1]:.1f}",
                f"{stats[2]:.1f}",
                f"{stats[3]}",
                f"{stats[4]}",
                f"{stats[5]:.2f}",
                f"{stats[6]:.2f}",
                f"{stats[7]:.2f}",
                f"{stats[8]:.2f}",
            ]
        )
    _render_table(
        [zone_headers] + zone_rows,
        "Frames por video según zona de impacto",
        output_dir / "frames_per_video_by_zone.png",
        column_widths=[0.24, 0.1, 0.14, 0.12, 0.12, 0.12, 0.2, 0.16, 0.16, 0.16],
    )

    score_groups: Dict[int, List[int]] = defaultdict(list)
    for video, score in score_by_video.items():
        score_groups[score].append(frames_by_video[video])

    score_headers = [
        "Puntaje",
        "Videos",
        "Prom. frames",
        "Desv. frames",
        "Mín. frames",
        "Máx. frames",
        "Prom. duración (s)",
        "Desv. duración",
        "Mín. duración",
        "Máx. duración",
    ]
    score_rows = []
    for score in sorted(score_groups.keys()):
        stats = summarize_counts(score_groups[score])
        score_rows.append(
            [
                f"{score}",
                f"{stats[0]}",
                f"{stats[1]:.1f}",
                f"{stats[2]:.1f}",
                f"{stats[3]}",
                f"{stats[4]}",
                f"{stats[5]:.2f}",
                f"{stats[6]:.2f}",
                f"{stats[7]:.2f}",
                f"{stats[8]:.2f}",
            ]
        )

    _render_table(
        [score_headers] + score_rows,
        "Frames por video según puntaje",
        output_dir / "frames_per_video_by_score.png",
        column_widths=[0.14, 0.12, 0.16, 0.14, 0.14, 0.14, 0.2, 0.16, 0.16, 0.16],
    )


def _render_table(table_data: List[List[str]], title: str, output_path: Path, column_widths: List[float] = None) -> None:
    if plt is None:
        return

    rows = table_data[1:]
    n_rows = len(rows)
    n_cols = len(table_data[0])

    cell_width = 1.4
    fig_width = max(10.0, cell_width * n_cols)
    fig_height = max(2.8, 0.5 * n_rows + 1.6)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")

    table = ax.table(
        cellText=rows,
        colLabels=table_data[0],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.3)

    if column_widths:
        total_width = sum(column_widths)
        for col_idx, width in enumerate(column_widths):
            normalized_width = (width / total_width) * 0.9  # Allow padding inside figure
            for row_idx in range(n_rows + 1):
                table._cells[(row_idx, col_idx)]._width = normalized_width

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#1f77b4")
            cell.set_text_props(color="white", weight="bold")
        cell.set_edgecolor("#e0e0e0")

    table.auto_set_column_width(list(range(n_cols)))

    ax.set_title(title, fontsize=14, pad=12, weight="bold")
    fig.subplots_adjust(left=0.1, right=0.9, top=0.88, bottom=0.12)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved table to %s", output_path)


def plot_player_performance(df: pd.DataFrame, output_path: Path) -> None:
    """Plot total points and average points per video by player."""
    if plt is None or df.empty or "player" not in df.columns:
        return

    # Aggregate by player and video to get one score per video
    video_scores = df.groupby(["player", "video"])["zone_value"].first().reset_index()
    player_stats = video_scores.groupby("player")["zone_value"].agg(["sum", "mean", "count"]).reset_index()
    player_stats.columns = ["player", "total_points", "avg_points", "video_count"]
    player_stats = player_stats.sort_values("avg_points", ascending=False)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

    sns.barplot(data=player_stats, x="player", y="total_points", palette=CUSTOM_BASE_PALETTE, ax=ax1)
    ax1.set_title("Puntaje Total por Jugador", fontsize=14, weight="bold")
    ax1.set_ylabel("Puntos Totales")
    ax1.tick_params(axis="x", rotation=45)

    sns.barplot(data=player_stats, x="player", y="avg_points", palette=CUSTOM_BASE_PALETTE, ax=ax2)
    ax2.set_title("Promedio de Puntos por Remate", fontsize=14, weight="bold")
    ax2.set_ylabel("Puntos Promedio")
    ax2.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved player performance plot to %s", output_path)


def plot_player_biomechanical_distributions(df: pd.DataFrame, output_dir: Path) -> None:
    """Plot biomechanical feature distributions grouped by player."""
    if plt is None or df.empty or "player" not in df.columns:
        return

    features = {
        "torso_angle": "Ángulo del Torso (rad)",
        "right_leg_angle": "Ángulo Pierna Dominante (rad)",
        "delta_right_wrist_y_norm": "Velocidad Vertical Muñeca (norm/s)",
    }

    for feature, label in features.items():
        if feature not in df.columns:
            continue

        fig, ax = plt.subplots(figsize=(12, 6))
        sns.boxplot(data=df, x="player", y=feature, palette=CUSTOM_BASE_PALETTE, ax=ax)
        ax.set_title(f"Distribución de {label} por Jugador", fontsize=14, weight="bold")
        ax.set_ylabel(label)
        ax.set_xlabel("Jugador")
        ax.tick_params(axis="x", rotation=45)

        fig.tight_layout()
        fig.savefig(output_dir / f"player_{feature}_distribution.png", dpi=300)
        plt.close(fig)
    
    logger.info("Saved player biomechanical distributions to %s", output_dir)


def plot_player_ball_scatter(df: pd.DataFrame, output_path: Path) -> None:
    """Scatter plot of ball impact positions colored by player."""
    if plt is None or df.empty or "player" not in df.columns:
        return

    # Use only one record per video (the impact frame)
    impact_df = df[df["is_last_five"] == 1].groupby("video").last().reset_index()
    
    fig, ax = plt.subplots(figsize=(8, 8))
    sns.scatterplot(
        data=impact_df, 
        x="ball_norm_x", 
        y="ball_norm_y", 
        hue="player", 
        style="player",
        s=100, 
        palette=CUSTOM_BASE_PALETTE,
        ax=ax
    )

    # Add goal grid
    grid_color = "#b0b0b0"
    ax.axvline(1/3, color=grid_color, linestyle="--", alpha=0.5)
    ax.axvline(2/3, color=grid_color, linestyle="--", alpha=0.5)
    ax.axhline(1/3, color=grid_color, linestyle="--", alpha=0.5)
    ax.axhline(2/3, color=grid_color, linestyle="--", alpha=0.5)

    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0) # Invert Y for goal orientation
    ax.set_aspect("equal")
    ax.set_title("Posiciones de Impacto por Jugador", fontsize=14, weight="bold")
    ax.set_xlabel("X Normalizada")
    ax.set_ylabel("Y Normalizada")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title="Jugador")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved player ball impact scatter to %s", output_path)


CORRELATION_FEATURES = [
    "center_mass_y_norm",
    "right_wrist_y_norm",
    "shoulder_width_norm",
    "right_foot_hip_distance_norm",
    "torso_angle",
    "right_leg_angle",
    "right_elbow_angle",
    "right_knee_angle",
    "delta_right_wrist_y_norm",
    "delta_torso_angle",
]


def plot_feature_correlation_matrix(df: pd.DataFrame, output_path: Path) -> None:
    """Plot Pearson correlation matrix for key biomechanical features.

    Reveals multicollinearity between features before interpreting model
    feature importance. Highly correlated pairs (|r| > 0.8) may inflate
    or suppress individual importance scores in downstream models.
    """
    if plt is None:
        logger.warning("matplotlib not available; skipping correlation matrix.")
        return

    available = [f for f in CORRELATION_FEATURES if f in df.columns]
    if len(available) < 2:
        logger.warning("Not enough features available for correlation matrix.")
        return

    corr = df[available].dropna().corr()

    short_names = {
        col: col.replace("_norm", "").replace("delta_", "Δ").replace("_", " ")
        for col in available
    }
    corr.index = [short_names[c] for c in corr.index]
    corr.columns = [short_names[c] for c in corr.columns]

    fig, ax = plt.subplots(figsize=(10, 8))

    if sns is not None:
        sns.heatmap(
            corr,
            ax=ax,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.5,
        )
    else:
        im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.index)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right")
        ax.set_yticklabels(corr.index)
        for i in range(len(corr.index)):
            for j in range(len(corr.columns)):
                ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)

    ax.set_title("Correlation matrix — key biomechanical features", fontsize=13, pad=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Feature correlation matrix saved to %s", output_path)


def main():
    if plt is None:
        logger.error("matplotlib is not available; aborting visualization generation.")
        return

    if sns is not None:
        sns.set_theme(style="whitegrid", palette=sns.color_palette(CUSTOM_BASE_PALETTE))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (
        zone_counts,
        zone_video_counts,
        feature_by_zone,
        feature_by_goal,
        ball_positions,
        frames_by_video,
        zone_by_video,
        score_by_video,
    ) = load_dataset(CSV_PATH)

    zone_set = set(DESIRED_ZONE_ORDER) | set(zone_counts.keys()) | set(zone_video_counts.keys())
    zone_order = [z for z in DESIRED_ZONE_ORDER if z in zone_set]
    remaining_zones = [z for z in sorted(zone_set) if z not in DESIRED_ZONE_ORDER]
    zone_order.extend(remaining_zones)
    palette_list, palette_dict = build_zone_palette(zone_order)

    plot_zone_distribution(
        zone_counts,
        zone_video_counts,
        zone_order,
        palette_list,
        FIGURES_DIR / "zone_distribution.png",
    )
    plot_wrist_boxplot(
        feature_by_zone,
        zone_order,
        palette_dict,
        FIGURES_DIR / "right_wrist_y_by_zone.png",
    )
    plot_center_mass_histograms(feature_by_goal, FIGURES_DIR / "center_mass_y_goal_hist.png")
    plot_ball_scatter(
        ball_positions,
        zone_order,
        palette_dict,
        FIGURES_DIR / "ball_positions_scatter.png",
    )
    plot_frames_summary_tables(frames_by_video, zone_by_video, score_by_video, FIGURES_DIR / "tables")

    try:
        df = pd.read_csv(CSV_PATH)
        df = df[df["valid_keypoints"] >= 10]
    except Exception as exc:
        logger.error("Unable to load CSV for additional visualizations: %s", exc)
        df = pd.DataFrame()

    if not df.empty:
        angles_dir = FIGURES_DIR / "angles"
        angles_dir.mkdir(parents=True, exist_ok=True)

        plot_feature_boxplot_from_df(
            df,
            feature="torso_angle",
            ylabel="Ángulo del torso (rad)",
            title="Distribución del ángulo de torso por zona",
            zones=zone_order,
            palette_dict=palette_dict,
            output_path=angles_dir / "torso_angle_boxplot.png",
        )

        plot_feature_boxplot_from_df(
            df,
            feature="right_leg_angle",
            ylabel="Ángulo pierna dominante (rad)",
            title="Ángulo de la pierna dominante por zona",
            zones=zone_order,
            palette_dict=palette_dict,
            output_path=angles_dir / "right_leg_angle_boxplot.png",
        )

        plot_feature_trend_by_zone(
            df,
            feature="right_wrist_y",
            ylabel="Altura muñeca derecha (px)",
            title="Evolución de la altura de la muñeca derecha hacia el impacto",
            zones=zone_order,
            palette_dict=palette_dict,
            output_path=angles_dir / "right_wrist_trend.png",
            bins=12,
        )

        plot_feature_boxplot_from_df(
            df,
            feature="delta_right_wrist_y_norm",
            ylabel="Velocidad muñeca (norm/seg)",
            title="Velocidad vertical de la muñeca derecha",
            zones=zone_order,
            palette_dict=palette_dict,
            output_path=angles_dir / "right_wrist_velocity_boxplot.png",
        )

        plot_feature_boxplot_from_df(
            df,
            feature="delta_torso_angle",
            ylabel="Velocidad angular torso (rad/seg)",
            title="Velocidad angular del torso por zona",
            zones=zone_order,
            palette_dict=palette_dict,
            output_path=angles_dir / "torso_angular_velocity_boxplot.png",
        )

        plot_feature_trend_by_zone(
            df,
            feature="delta_right_wrist_y_norm",
            ylabel="Velocidad muñeca (norm/seg)",
            title="Evolución de la velocidad de la muñeca derecha",
            zones=zone_order,
            palette_dict=palette_dict,
            output_path=angles_dir / "right_wrist_velocity_trend.png",
            bins=12,
        )

        # New player-specific visualizations
        player_dir = FIGURES_DIR / "players"
        player_dir.mkdir(parents=True, exist_ok=True)

        plot_player_performance(df, player_dir / "player_performance.png")
        plot_player_biomechanical_distributions(df, player_dir)
        plot_player_ball_scatter(df, player_dir / "player_ball_impacts.png")

        plot_feature_correlation_matrix(df, FIGURES_DIR / "feature_correlation_matrix.png")


if __name__ == "__main__":
    main()
