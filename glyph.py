import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Arc, Wedge
import warnings
warnings.filterwarnings("ignore")


ZONE = "F_2_Z_1"          # Формат: F_2_Z_1 (с подчёркиванием)
CSV_PATH = "bldg-MC2.csv"
OUTPUT_PNG = f"glyph_{ZONE}.png"

BIN_HOURS = 2
N_SECTORS = 24 // BIN_HOURS  # 12

CO2_THRESHOLD = 1200
FLOW_RATIO_THRESHOLD = 1.5


# ============================================================
# 1. Загрузка и подготовка данных
# ============================================================
def load_and_prepare(csv_path, zone):
    df = pd.read_csv(csv_path)
    # Столбец времени называется Date/Time
    df["timestamp"] = pd.to_datetime(df["Date/Time"])
    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
    df["bin"] = (df["hour"] // BIN_HOURS).astype(int).clip(0, N_SECTORS - 1)

    # Выбор столбцов зоны: имя столбца содержит zone (например "F_2_Z_1")
    zone_cols = [c for c in df.columns if zone in c]
    if not zone_cols:
        raise ValueError(f"Столбцы для зоны {zone} не найдены. Пример доступных: {[c for c in df.columns if 'Z_1' in c][:10]}")

    print(f"[{zone}] Найдено {len(zone_cols)} связанных столбцов:")
    for c in zone_cols:
        print(f"  - {c}")

    # Точное сопоставление ключевых параметров (по суффиксу/ключевым словам)
    def find_col(keywords):
        for c in zone_cols:
            low = c.lower()
            if all(k in low for k in keywords):
                return c
        return None

    col_temp      = find_col(["thermostat temp"])
    col_heat_sp   = find_col(["thermostat heating setpoint"])
    col_cool_sp   = find_col(["thermostat cooling setpoint"])
    col_supply_temp = find_col(["supply inlet temperature"])
    col_flow      = find_col(["supply inlet mass flow rate"])
    col_damper    = find_col(["damper position"])
    col_co2       = find_col(["co2 concentration"])

    print(f"  Temp={col_temp}")
    print(f"  HeatSP={col_heat_sp}, CoolSP={col_cool_sp}")
    print(f"  SupplyTemp={col_supply_temp}, Flow={col_flow}")
    print(f"  Damper={col_damper}, CO2={col_co2}")

    # Агрегация
    agg_dict = {}
    if col_temp:        agg_dict[col_temp] = "mean"
    if col_heat_sp:     agg_dict[col_heat_sp] = "mean"
    if col_cool_sp:     agg_dict[col_cool_sp] = "mean"
    if col_supply_temp: agg_dict[col_supply_temp] = "mean"
    if col_flow:        agg_dict[col_flow] = "mean"
    if col_damper:      agg_dict[col_damper] = "mean"
    if col_co2:         agg_dict[col_co2] = "mean"

    grouped = df.groupby(["date", "bin"]).agg(agg_dict).reset_index()

    rename_map = {}
    if col_temp:        rename_map[col_temp] = "temp"
    if col_heat_sp:     rename_map[col_heat_sp] = "heat_sp"
    if col_cool_sp:     rename_map[col_cool_sp] = "cool_sp"
    if col_supply_temp: rename_map[col_supply_temp] = "supply_temp"
    if col_flow:        rename_map[col_flow] = "flow"
    if col_damper:      rename_map[col_damper] = "damper"
    if col_co2:         rename_map[col_co2] = "co2"
    grouped = grouped.rename(columns=rename_map)
    grouped = grouped.sort_values(["date", "bin"]).reset_index(drop=True)

    return grouped, list(rename_map.values())


# ============================================================
# 2. Глобальная нормализация
# ============================================================
def compute_scales(grouped, value_cols):
    scales = {}
    for col in value_cols:
        if col in grouped.columns:
            vals = grouped[col].dropna()
            if len(vals):
                scales[col] = (vals.min(), vals.max())
    return scales


# ============================================================
# 3. Обнаружение аномалий
# ============================================================
def detect_anomalies(grouped):
    df = grouped.copy()
    if all(c in df.columns for c in ["temp", "heat_sp", "cool_sp"]):
        df["temp_out"] = (df["temp"] < df["heat_sp"]) | (df["temp"] > df["cool_sp"])
    else:
        df["temp_out"] = False

    if "co2" in df.columns:
        df["co2_high"] = df["co2"] > CO2_THRESHOLD
    else:
        df["co2_high"] = False

    if "flow" in df.columns:
        med = df["flow"].median()
        df["flow_anom"] = df["flow"] > FLOW_RATIO_THRESHOLD * med
    else:
        df["flow_anom"] = False
    return df


# ============================================================
# 4. Отрисовка одного глифа
# ============================================================
def draw_glyph(ax, day_df, scales, day_label):
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.add_patch(plt.Circle((0, 0), 0.55, fill=False, color="#cccccc", lw=0.8, ls="--"))

    def bin_angle_start(b):
        return -np.pi / 2 + b * (2 * np.pi / N_SECTORS)

    def bin_angle_mid(b):
        return bin_angle_start(b) + np.pi / N_SECTORS

    # Функции отображения
    def make_linear_scale(col, lo, hi, default):
        if col in scales:
            vmin, vmax = scales[col]
            if vmax > vmin:
                return lambda v: lo + (hi - lo) * (v - vmin) / (vmax - vmin)
        return lambda v: default

    temp_r      = make_linear_scale("temp", 0.18, 0.48, 0.30)
    flow_len    = make_linear_scale("flow", 0.05, 0.30, 0.12)
    supply_lw   = make_linear_scale("supply_temp", 1.0, 5.0, 2.5)
    co2_sat     = make_linear_scale("co2", 0.3, 1.0, 0.5)

    if "damper" in scales:
        dmin, dmax = scales["damper"]
        cmap = plt.cm.coolwarm
        damper_color = lambda v: cmap((v - dmin) / (dmax - dmin)) if dmax > dmin else "#888888"
    else:
        damper_color = lambda v: "#888888"

    for _, row in day_df.iterrows():
        b = int(row["bin"])
        ang_start = bin_angle_start(b)
        ang_end = ang_start + 2 * np.pi / N_SECTORS
        ang_mid = bin_angle_mid(b)

        r_val = 0.30
        if "temp" in row and pd.notna(row["temp"]):
            r_val = temp_r(row["temp"])
            wedge = Wedge((0, 0), r_val, np.degrees(ang_start), np.degrees(ang_end),
                          width=0.05, facecolor="#4a90d9", edgecolor="none", alpha=0.85)
            ax.add_patch(wedge)

        if "flow" in row and pd.notna(row["flow"]):
            fl = flow_len(row["flow"])
            x0, y0 = r_val * np.cos(ang_mid), r_val * np.sin(ang_mid)
            x1, y1 = (r_val + fl) * np.cos(ang_mid), (r_val + fl) * np.sin(ang_mid)
            lw = supply_lw(row["supply_temp"]) if "supply_temp" in row and pd.notna(row.get("supply_temp")) else 2.5
            color = damper_color(row["damper"]) if "damper" in row and pd.notna(row.get("damper")) else "#888888"
            ax.plot([x0, x1], [y0, y1], color=color, lw=lw, solid_capstyle="round", alpha=0.9)

        if "co2" in row and pd.notna(row["co2"]):
            sat = co2_sat(row["co2"])
            arc = Arc((0, 0), 1.9, 1.9, angle=0,
                      theta1=np.degrees(ang_start), theta2=np.degrees(ang_end),
                      color="#ff6b35", lw=3 * sat, alpha=sat)
            ax.add_patch(arc)

        if row.get("temp_out", False):
            arc_anom = Arc((0, 0), 1.44, 1.44, angle=0,
                           theta1=np.degrees(ang_start), theta2=np.degrees(ang_end),
                           color="#d62728", lw=5, alpha=0.9)
            ax.add_patch(arc_anom)

        if row.get("co2_high", False):
            arc_hi = Arc((0, 0), 2.2, 2.2, angle=0,
                         theta1=np.degrees(ang_start), theta2=np.degrees(ang_end),
                         color="#d62728", lw=2.5, ls=":", alpha=0.95)
            ax.add_patch(arc_hi)

    ax.text(0, 0, day_label, ha="center", va="center",
            fontsize=8, fontweight="bold", color="#333333")

    total_anom = int(day_df.get("temp_out", pd.Series([False])).sum() +
                     day_df.get("co2_high", pd.Series([False])).sum())
    if total_anom > 0:
        ax.text(1.18, 1.18, "!" * min(total_anom, 3),
                ha="center", va="center", fontsize=10,
                color="#d62728", fontweight="bold")


# ============================================================
# 5. Основной процесс
# ============================================================
def main():
    print(f"Загрузка данных: {CSV_PATH}, зона: {ZONE}")
    grouped, value_cols = load_and_prepare(CSV_PATH, ZONE)

    if grouped.empty:
        print("Данные после агрегации пусты.")
        return

    scales = compute_scales(grouped, value_cols)
    print("Диапазоны нормализации:", {k: (round(v[0], 2), round(v[1], 2)) for k, v in scales.items()})

    grouped = detect_anomalies(grouped)
    dates = sorted(grouped["date"].unique())
    print(f"Всего {len(dates)} дней: {dates[0]} ~ {dates[-1]}")

    n_cols = 4
    n_rows = int(np.ceil(len(dates) / n_cols))

    # Резервируем место сверху под заголовок и снизу под легенду
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 3.2, n_rows * 3.2 + 1.2),
        gridspec_kw={"top": 0.92, "bottom": 0.10, "hspace": 0.15, "wspace": 0.10}
    )
    axes = axes.flatten() if n_rows * n_cols > 1 else [axes]

    for i, d in enumerate(dates):
        day_df = grouped[grouped["date"] == d].copy()
        draw_glyph(axes[i], day_df, scales, d.strftime("%m-%d"))

    for j in range(len(dates), len(axes)):
        axes[j].axis("off")

    legend_elems = [
        mpatches.Patch(color="#4a90d9", label="Температура (радиус)"),
        mpatches.Patch(color="#d62728", label="Температура вне диапазона"),
        mpatches.Patch(color="#ff6b35", label="CO2 (внешняя дуга)"),
        plt.Line2D([0], [0], color="gray", lw=2.5, label="Темп. притока (толщина)"),
        plt.Line2D([0], [0], color="#d62728", lw=2.5, ls=":", label="CO2 высокий"),
    ]
    # Легенда внутри фигуры, по центру снизу
    fig.legend(handles=legend_elems, loc="lower center", ncol=5,
               fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.01), bbox_transform=fig.transFigure)

    # Заголовок внутри фигуры, по центру сверху
    fig.suptitle(f"Обзор HVAC-глифов — {ZONE} ({dates[0]} ~ {dates[-1]})",
                 fontsize=12, fontweight="bold", y=0.97)

    # НЕ используем tight_layout — он конфликтует с gridspec_kw
    plt.savefig(OUTPUT_PNG, dpi=150)  # без bbox_inches="tight"
    print(f"Сохранено: {OUTPUT_PNG}")
    plt.show()


if __name__ == "__main__":
    main()