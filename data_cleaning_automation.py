"""
=============================================================
  Data Cleaning & Reporting Automation — Thiranex Task #4
=============================================================
Automates data cleaning workflows and generates visual reports.

Features:
  • Handle missing values, duplicates, and inconsistent data
  • Generate automated reports and visual summaries
  • Export cleaned data + HTML/Excel report
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os, warnings, textwrap
from datetime import datetime

warnings.filterwarnings("ignore")

# ── Styling ──────────────────────────────────────────────────
sns.set_theme(style="whitegrid")
PALETTE   = ["#2563eb", "#16a34a", "#dc2626", "#f59e0b", "#7c3aed"]
ACCENT    = "#2563eb"
BG        = "#f8fafc"
OUT_DIR   = "/mnt/user-data/outputs"
os.makedirs(OUT_DIR, exist_ok=True)


# ════════════════════════════════════════════════════════════
#  1. GENERATE SAMPLE DIRTY DATASET
# ════════════════════════════════════════════════════════════
def generate_dirty_data(n=200, seed=42):
    rng = np.random.default_rng(seed)

    depts   = ["Sales", "HR", "Engineering", "Marketing", "Finance"]
    regions = ["North", "South", "East", "West", None]

    data = {
        "EmployeeID": [f"E{i:04d}" for i in range(1, n + 1)],
        "Name":       [f"Employee_{i}" for i in range(1, n + 1)],
        "Age":        rng.integers(22, 60, n).astype(float),
        "Department": rng.choice(depts, n),
        "Region":     rng.choice(regions, n),
        "Salary":     rng.normal(55000, 15000, n).round(2),
        "JoinYear":   rng.integers(2015, 2025, n),
        "Rating":     rng.choice([1, 2, 3, 4, 5, None], n),
        "SalesTarget":rng.normal(100000, 20000, n).round(2),
        "SalesActual":rng.normal(95000, 25000, n).round(2),
    }

    df = pd.DataFrame(data)

    # Inject dirt ------------------------------------------------
    # Missing values
    for col in ["Age", "Salary", "Rating"]:
        idx = rng.choice(n, size=int(n * 0.08), replace=False)
        df.loc[idx, col] = np.nan

    # Duplicates
    dupes = df.sample(10, random_state=seed)
    df = pd.concat([df, dupes], ignore_index=True)

    # Inconsistent casing
    idx_case = rng.choice(n, size=20, replace=False)
    df.loc[idx_case, "Department"] = df.loc[idx_case, "Department"].str.lower()

    # Outliers
    df.loc[rng.choice(df.index, 5), "Salary"] = rng.choice([-5000, 500000], 5)

    # Negative age
    df.loc[rng.choice(df.index, 3), "Age"] = -10

    return df.reset_index(drop=True)


# ════════════════════════════════════════════════════════════
#  2. DATA CLEANING ENGINE
# ════════════════════════════════════════════════════════════
class DataCleaner:
    def __init__(self, df: pd.DataFrame):
        self.original = df.copy()
        self.df       = df.copy()
        self.log      = []

    def _record(self, step, detail):
        self.log.append({"Step": step, "Detail": detail})
        print(f"  ✔ {step}: {detail}")

    # -- 2a. Duplicates --
    def remove_duplicates(self):
        before = len(self.df)
        self.df.drop_duplicates(inplace=True)
        self.df.reset_index(drop=True, inplace=True)
        removed = before - len(self.df)
        self._record("Duplicates removed", f"{removed} rows dropped  ({before} → {len(self.df)})")

    # -- 2b. Standardise text --
    def standardise_text(self, cols):
        for col in cols:
            if col in self.df.columns:
                self.df[col] = self.df[col].str.strip().str.title()
        self._record("Text standardised", f"Title-cased: {cols}")

    # -- 2c. Handle missing values --
    def handle_missing(self):
        report = {}
        for col in self.df.columns:
            n_miss = self.df[col].isna().sum()
            if n_miss == 0:
                continue
            if self.df[col].dtype in [np.float64, np.int64]:
                fill_val = self.df[col].median()
                self.df[col].fillna(fill_val, inplace=True)
                report[col] = f"filled {n_miss} with median={fill_val:.2f}"
            else:
                fill_val = self.df[col].mode().iloc[0] if not self.df[col].mode().empty else "Unknown"
                self.df[col].fillna(fill_val, inplace=True)
                report[col] = f"filled {n_miss} with mode='{fill_val}'"
        summary = "; ".join(f"{k}: {v}" for k, v in report.items()) or "none"
        self._record("Missing values handled", summary)

    # -- 2d. Fix invalid values --
    def fix_invalid(self):
        fixed = 0
        if "Age" in self.df.columns:
            mask = self.df["Age"] < 0
            self.df.loc[mask, "Age"] = np.nan
            self.df["Age"].fillna(self.df["Age"].median(), inplace=True)
            fixed += mask.sum()
        self._record("Invalid values fixed", f"{fixed} negative ages corrected")

    # -- 2e. Cap outliers (IQR) --
    def cap_outliers(self, cols):
        capped = {}
        for col in cols:
            if col not in self.df.columns:
                continue
            Q1, Q3 = self.df[col].quantile([0.25, 0.75])
            IQR = Q3 - Q1
            lo, hi = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
            n = ((self.df[col] < lo) | (self.df[col] > hi)).sum()
            self.df[col] = self.df[col].clip(lo, hi)
            capped[col] = n
        self._record("Outliers capped", str(capped))

    # -- 2f. Feature engineering --
    def add_features(self):
        if "SalesTarget" in self.df.columns and "SalesActual" in self.df.columns:
            self.df["AchievementPct"] = (
                (self.df["SalesActual"] / self.df["SalesTarget"]) * 100
            ).round(2)
        if "JoinYear" in self.df.columns:
            self.df["Tenure"] = datetime.now().year - self.df["JoinYear"]
        self._record("Features engineered", "AchievementPct, Tenure")

    def run_all(self):
        print("\n━━━  CLEANING PIPELINE  ━━━")
        self.remove_duplicates()
        self.standardise_text(["Department", "Region"])
        self.handle_missing()
        self.fix_invalid()
        self.cap_outliers(["Salary", "SalesActual", "SalesTarget"])
        self.add_features()
        print(f"\n  Dataset: {len(self.original)} rows → {len(self.df)} rows cleaned.\n")
        return self.df, self.log


# ════════════════════════════════════════════════════════════
#  3. REPORT GENERATOR
# ════════════════════════════════════════════════════════════
class ReportGenerator:
    def __init__(self, original, cleaned, clean_log):
        self.orig  = original
        self.df    = cleaned
        self.log   = clean_log
        self.ts    = datetime.now().strftime("%Y-%m-%d %H:%M")

    # ── helpers ──────────────────────────────────────────
    @staticmethod
    def _wrap(text, width=60):
        return "\n".join(textwrap.wrap(str(text), width))

    def _section_title(self, ax, title):
        ax.set_title(title, fontsize=12, fontweight="bold", color=ACCENT,
                     pad=10, loc="left")

    # ── 3a. Summary stats table ───────────────────────────
    def _summary_stats(self):
        num = self.df.select_dtypes(include=np.number)
        return num.describe().T.round(2)

    # ── 3b. Missing-value heatmap (before/after) ──────────
    def _plot_missing(self, ax_before, ax_after):
        def miss_matrix(df):
            return df.isnull().astype(int)

        sns.heatmap(miss_matrix(self.orig), ax=ax_before,
                    cmap=["#e2e8f0", "#dc2626"], cbar=False,
                    yticklabels=False, linewidths=0.1)
        ax_before.set_title("Missing Values — BEFORE", fontsize=10,
                             fontweight="bold", color="#dc2626")
        ax_before.set_xlabel("")

        sns.heatmap(miss_matrix(self.df), ax=ax_after,
                    cmap=["#e2e8f0", "#16a34a"], cbar=False,
                    yticklabels=False, linewidths=0.1)
        ax_after.set_title("Missing Values — AFTER", fontsize=10,
                            fontweight="bold", color="#16a34a")
        ax_after.set_xlabel("")

    # ── 3c. Salary distribution ───────────────────────────
    def _plot_salary(self, ax):
        ax.hist(self.df["Salary"], bins=25, color=ACCENT,
                edgecolor="white", alpha=0.85)
        ax.axvline(self.df["Salary"].median(), color="#dc2626",
                   linestyle="--", linewidth=1.5, label="Median")
        ax.set_xlabel("Salary (₹)", fontsize=9)
        ax.set_ylabel("Count", fontsize=9)
        self._section_title(ax, "Salary Distribution")
        ax.legend(fontsize=8)

    # ── 3d. Dept headcount bar ────────────────────────────
    def _plot_dept(self, ax):
        counts = self.df["Department"].value_counts()
        bars = ax.barh(counts.index, counts.values,
                       color=PALETTE[:len(counts)], edgecolor="white")
        for bar, val in zip(bars, counts.values):
            ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                    str(val), va="center", fontsize=8)
        ax.set_xlabel("Employees", fontsize=9)
        self._section_title(ax, "Headcount by Department")
        ax.invert_yaxis()

    # ── 3e. Sales achievement ─────────────────────────────
    def _plot_achievement(self, ax):
        dept_ach = (self.df.groupby("Department")["AchievementPct"]
                    .mean().sort_values())
        colors = ["#16a34a" if v >= 100 else ACCENT for v in dept_ach.values]
        bars = ax.barh(dept_ach.index, dept_ach.values,
                       color=colors, edgecolor="white")
        ax.axvline(100, color="#dc2626", linestyle="--",
                   linewidth=1.2, label="Target (100%)")
        for bar, val in zip(bars, dept_ach.values):
            ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", fontsize=8)
        ax.set_xlabel("Avg Achievement %", fontsize=9)
        self._section_title(ax, "Sales Achievement by Dept")
        ax.legend(fontsize=8)
        ax.invert_yaxis()

    # ── 3f. Rating pie ────────────────────────────────────
    def _plot_ratings(self, ax):
        ratings = self.df["Rating"].value_counts().sort_index()
        wedge_props = dict(width=0.5, edgecolor="white")
        ax.pie(ratings.values, labels=[f"★ {int(r)}" for r in ratings.index],
               autopct="%1.0f%%", colors=PALETTE,
               wedgeprops=wedge_props, textprops={"fontsize": 8},
               startangle=90)
        self._section_title(ax, "Employee Rating Distribution")

    # ── 3g. Tenure vs Salary scatter ─────────────────────
    def _plot_tenure_salary(self, ax):
        sc = ax.scatter(self.df["Tenure"], self.df["Salary"],
                        c=self.df["Rating"], cmap="RdYlGn",
                        alpha=0.6, s=20, edgecolors="none")
        plt.colorbar(sc, ax=ax, label="Rating", shrink=0.8)
        m, b = np.polyfit(self.df["Tenure"].dropna(),
                          self.df.loc[self.df["Tenure"].notna(), "Salary"], 1)
        x_line = np.linspace(self.df["Tenure"].min(), self.df["Tenure"].max(), 100)
        ax.plot(x_line, m * x_line + b, color="#dc2626",
                linewidth=1.5, label="Trend")
        ax.set_xlabel("Tenure (years)", fontsize=9)
        ax.set_ylabel("Salary (₹)", fontsize=9)
        self._section_title(ax, "Tenure vs Salary (colored by Rating)")
        ax.legend(fontsize=8)

    # ── 3h. Cleaning log table ────────────────────────────
    def _plot_log(self, ax):
        ax.axis("off")
        log_df = pd.DataFrame(self.log)
        wrapped = [(r["Step"], self._wrap(r["Detail"], 70))
                   for _, r in log_df.iterrows()]
        tbl = ax.table(
            cellText=wrapped,
            colLabels=["Step", "Detail"],
            cellLoc="left", loc="center",
            colWidths=[0.25, 0.75],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("#e2e8f0")
            if r == 0:
                cell.set_facecolor(ACCENT)
                cell.set_text_props(color="white", fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor("#f1f5f9")
        self._section_title(ax, "Cleaning Log")

    # ── 3i. KPI banner ───────────────────────────────────
    def _plot_kpis(self, ax):
        ax.axis("off")
        kpis = [
            ("Total Employees", len(self.df)),
            ("Avg Salary", f"₹{self.df['Salary'].mean():,.0f}"),
            ("Avg Rating", f"{self.df['Rating'].mean():.1f} / 5"),
            ("Avg Achievement", f"{self.df['AchievementPct'].mean():.1f}%"),
            ("Avg Tenure", f"{self.df['Tenure'].mean():.1f} yrs"),
            ("Duplicates Removed", self.log[0]["Detail"].split()[0]),
        ]
        n = len(kpis)
        for i, (label, value) in enumerate(kpis):
            x = (i + 0.5) / n
            ax.text(x, 0.72, str(value), ha="center", va="center",
                    fontsize=16, fontweight="bold", color=ACCENT,
                    transform=ax.transAxes)
            ax.text(x, 0.35, label, ha="center", va="center",
                    fontsize=8, color="#64748b",
                    transform=ax.transAxes)
            if i < n - 1:
                ax.axvline((i + 1) / n, color="#e2e8f0",
                           linewidth=1, ymin=0.1, ymax=0.9)
        ax.set_facecolor("#f1f5f9")
        ax.set_title(f"📊 Data Cleaning & Reporting Automation Report  |  {self.ts}",
                     fontsize=13, fontweight="bold", color="#1e293b",
                     loc="center", pad=12)

    # ── 3j. Build the full figure ─────────────────────────
    def build_figure(self):
        fig = plt.figure(figsize=(20, 26), facecolor=BG)
        fig.patch.set_facecolor(BG)

        gs = gridspec.GridSpec(
            5, 4, figure=fig,
            hspace=0.55, wspace=0.4,
            top=0.97, bottom=0.03, left=0.05, right=0.97
        )

        # Row 0 — KPI banner (full width)
        ax_kpi = fig.add_subplot(gs[0, :])
        self._plot_kpis(ax_kpi)

        # Row 1 — missing heatmaps
        ax_mb = fig.add_subplot(gs[1, :2])
        ax_ma = fig.add_subplot(gs[1, 2:])
        self._plot_missing(ax_mb, ax_ma)

        # Row 2 — salary + dept bar
        ax_sal = fig.add_subplot(gs[2, :2])
        ax_dep = fig.add_subplot(gs[2, 2:])
        self._plot_salary(ax_sal)
        self._plot_dept(ax_dep)

        # Row 3 — achievement + rating pie
        ax_ach = fig.add_subplot(gs[3, :2])
        ax_rat = fig.add_subplot(gs[3, 2:])
        self._plot_achievement(ax_ach)
        self._plot_ratings(ax_rat)

        # Row 4 — tenure scatter + cleaning log
        ax_ten = fig.add_subplot(gs[4, :2])
        ax_log = fig.add_subplot(gs[4, 2:])
        self._plot_tenure_salary(ax_ten)
        self._plot_log(ax_log)

        return fig

    # ── 3k. Save PNG report ───────────────────────────────
    def save_png(self, path):
        print("━━━  BUILDING VISUAL REPORT  ━━━")
        fig = self.build_figure()
        fig.savefig(path, dpi=150, bbox_inches="tight",
                    facecolor=BG)
        plt.close(fig)
        print(f"  ✔ Report saved → {path}")

    # ── 3l. Save Excel (cleaned data + stats) ─────────────
    def save_excel(self, path):
        print("━━━  EXPORTING EXCEL  ━━━")
        with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
            # Cleaned data
            self.df.to_excel(writer, sheet_name="Cleaned_Data", index=False)

            # Summary stats
            stats = self._summary_stats()
            stats.to_excel(writer, sheet_name="Summary_Stats")

            # Cleaning log
            pd.DataFrame(self.log).to_excel(
                writer, sheet_name="Cleaning_Log", index=False)

            # Department summary
            dept_summary = self.df.groupby("Department").agg(
                Headcount=("EmployeeID", "count"),
                Avg_Salary=("Salary", "mean"),
                Avg_Rating=("Rating", "mean"),
                Avg_Achievement=("AchievementPct", "mean"),
            ).round(2)
            dept_summary.to_excel(writer, sheet_name="Dept_Summary")

        print(f"  ✔ Excel saved  → {path}")


# ════════════════════════════════════════════════════════════
#  4. MAIN
# ════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n╔══════════════════════════════════════════════╗")
    print("║  Data Cleaning & Reporting Automation         ║")
    print("║  Thiranex Task #4  |  by Student              ║")
    print("╚══════════════════════════════════════════════╝\n")

    # Step 1 — generate raw data
    print("━━━  GENERATING SAMPLE DATASET  ━━━")
    raw = generate_dirty_data(n=200)
    print(f"  Raw dataset: {raw.shape[0]} rows × {raw.shape[1]} cols")
    print(f"  Missing values: {raw.isna().sum().sum()} cells\n")

    # Step 2 — clean
    cleaner = DataCleaner(raw)
    cleaned, log = cleaner.run_all()

    # Step 3 — report
    rg = ReportGenerator(raw, cleaned, log)
    png_path   = f"{OUT_DIR}/data_cleaning_report.png"
    excel_path = f"{OUT_DIR}/cleaned_data.xlsx"

    rg.save_png(png_path)
    rg.save_excel(excel_path)

    print("\n╔══════════════════════════════════════════════╗")
    print("║  ✅  ALL DONE — outputs ready for submission  ║")
    print("╚══════════════════════════════════════════════╝")
    print(f"\n  📊  Visual report : data_cleaning_report.png")
    print(f"  📋  Excel export  : cleaned_data.xlsx\n")
