# coding: utf-8
"""
UI Monitor & Terminal Studio for CRAFT-MMRec
Provides Rich terminal formatting, live batch progress tracking, real-time ETA,
emoji-width-safe table alignment, and HTML-formatted markdown report generation.
"""

import os
import sys
import time
from datetime import timedelta
import torch

from rich.console import Console
from rich.table import Table
from rich import box
from rich.panel import Panel
from rich.text import Text

# ---------------------------------------------------------------------------
# HTML report styling shared by every report in reports/ (GitHub renders inline styles)
# ---------------------------------------------------------------------------
TABLE_TAG = (
    '<table border="1" style="border-collapse: collapse; width: 100%; text-align: center; '
    'font-family: sans-serif;">'
)
HEAD_BG = ("#24292e", "#2f363d")  # first / further header rows
GROUP_BG = {
    "recall": "#1f364d",
    "ndcg": "#3b331f",
    "test": "#1f3d2b",
    "stats": "#3d1f33",
}
ROW_BG = ("#f6f8fa", "#ffffff")
COLORS = {
    "r10": "#0366d6",
    "r20": "#22863a",
    "n10": "#b08800",
    "n20": "#d73a49",
    "ok": "#28a745",
    "gain": "#22863a",
    "loss": "#cb2431",
    "muted": "#6a737d",
    "text": "#24292e",
}


def H(label, rowspan=1, colspan=1, bg=None):
    """Header cell of html_table."""
    return {"text": label, "rowspan": rowspan, "colspan": colspan, "bg": bg}


def C(text, color=None, bold=False, weight=None, bg=None):
    """Body cell of html_table (weight overrides bold, e.g. 600 for model names)."""
    return {
        "text": text,
        "color": color,
        "weight": weight or ("bold" if bold else None),
        "bg": bg,
    }


def delta_cell(pct, digits=1, suffix="%"):
    """Signed relative change, green when positive, red when negative."""
    if pct is None or pct != pct:
        return C("-", COLORS["muted"])
    color = (
        COLORS["gain"] if pct > 0 else COLORS["loss"] if pct < 0 else COLORS["muted"]
    )
    return C(f"{pct:+.{digits}f}{suffix}", color, bold=True)


def html_table(header_rows, groups):
    """Inline-styled HTML table in the style of baseline_report.md.

    header_rows: rows of H() cells. groups: [(label, rows)] where rows are lists of C() cells or
    strings; a non-None label becomes a bold, uppercase-style rowspan first column, and the row
    background alternates per group.
    """
    out = [TABLE_TAG, "  <thead>"]
    for i, hrow in enumerate(header_rows):
        pad = 8 if i == 0 else 6
        out.append(
            f'    <tr style="background-color: {HEAD_BG[min(i, 1)]}; color: #ffffff;">'
        )
        for h in hrow:
            attrs = "".join(
                f' {k}="{h[k]}"' for k in ("rowspan", "colspan") if h[k] > 1
            )
            bg = f' background-color: {h["bg"]};' if h["bg"] else ""
            out.append(
                f'      <th{attrs} style="padding: {pad}px; border: 1px solid #444d56;{bg}">{h["text"]}</th>'
            )
        out.append("    </tr>")
    out += ["  </thead>", "  <tbody>"]
    for g, (label, rows) in enumerate(groups):
        bg = ROW_BG[g % 2]
        for i, row in enumerate(rows):
            out.append(
                f'    <tr style="background-color: {bg}; color: {COLORS["text"]};">'
            )
            if label is not None and i == 0:
                out.append(
                    f'      <td rowspan="{len(rows)}" style="padding: 8px; border: 1px solid #d1d5da; '
                    f'font-weight: bold; background-color: #e1e4e8;">{label}</td>'
                )
            for c in row:
                c = c if isinstance(c, dict) else C(c)
                style = "padding: 8px; border: 1px solid #d1d5da;"
                if c["weight"]:
                    style += f' font-weight: {c["weight"]};'
                if c["color"]:
                    style += f' color: {c["color"]};'
                if c["bg"]:
                    style += f' background-color: {c["bg"]};'
                out.append(f'      <td style="{style}">{c["text"]}</td>')
            out.append("    </tr>")
    out += ["  </tbody>", "</table>\n"]
    return "\n".join(out)


def report_header(title, *meta_lines):
    """'# title' followed by italic meta lines: each a list of (key, value) or a plain string."""
    lines = [f"# {title}\n"]
    for m in meta_lines:
        if isinstance(m, str):
            lines.append(f"*{m}*\n")
        else:
            lines.append(" | ".join(f"*{k}: {v}*" for k, v in m) + "\n")
    return lines


def detect_device():
    if torch.cuda.is_available():
        return f"NVIDIA CUDA ({torch.cuda.get_device_name(0)})"
    if torch.backends.mps.is_available():
        return "Apple Silicon / AMD GPU (MPS, Metal 3)"
    return "CPU"


def render_benchmark_markdown(records, mode, device_name):
    """Render a mode-specific benchmark report with dataset/model deduplication."""
    mode = (mode or "raw").lower()
    mode_label = "CRAFT" if mode == "craft" else "Baseline"
    mode_desc = (
        "OC-BASA Features + Freq-SAPF Prior Fusion" if mode == "craft" else "Raw Features"
    )

    deduped = {}
    for r in records:
        if r.get("feature_mode", "raw").lower() != mode:
            continue
        deduped[(r["dataset"].lower(), r["model"].lower())] = r

    if not deduped:
        return None

    grouped = {}
    for r in deduped.values():
        grouped.setdefault(r["dataset"], []).append(r)
    for dataset_records in grouped.values():
        dataset_records.sort(key=lambda x: x["model"].lower())

    dataset_names = sorted(grouped, key=str.lower)
    total_rows = sum(len(v) for v in grouped.values())
    distinct_models = len({r["model"].lower() for r in deduped.values()})

    lines = report_header(
        f"CRAFT-MMRec {mode_label} Report ({mode_desc})",
        [
            ("Generated on", time.strftime("%Y-%m-%d %H:%M:%S")),
            ("Device", device_name),
            ("Mode", mode.capitalize()),
        ],
        f"Datasets: {len(grouped)} | Models: {distinct_models} | Result rows: {total_rows}",
    )
    header = [
        [
            H("Dataset", 2),
            H("Model", 2),
            H("Epochs", 2),
            H("Time", 2),
            H("Recall", colspan=3, bg=GROUP_BG["recall"]),
            H("NDCG", colspan=3, bg=GROUP_BG["ndcg"]),
            H("Status", 2),
        ],
        [H(f"@{k}") for k in (10, 20, 50)] * 2,
    ]
    groups = []
    for dataset_name in dataset_names:
        rows = []
        for r in grouped[dataset_name]:
            rows.append(
                [
                    C(r["model"], weight=600),
                    str(r.get("epochs", "-")),
                    str(r.get("time_taken", "-")),
                    C(f"{r.get('recall@10', 0.0):.4f}", COLORS["r10"], bold=True),
                    C(f"{r.get('recall@20', 0.0):.4f}", COLORS["r20"], bold=True),
                    f"{r.get('recall@50', 0.0):.4f}",
                    C(f"{r.get('ndcg@10', 0.0):.4f}", COLORS["n10"]),
                    C(f"{r.get('ndcg@20', 0.0):.4f}", COLORS["n20"], bold=True),
                    f"{r.get('ndcg@50', 0.0):.4f}",
                    C(r.get("status", "-"), COLORS["ok"], bold=True),
                ]
            )
        groups.append((dataset_name.upper(), rows))
    lines.append(html_table(header, groups))
    if mode != "raw":
        lines += _comparison_section(records, deduped, mode_label)
    return "\n".join(lines)


def _comparison_section(records, deduped, mode_label):
    """Test-split gains of a non-raw mode over the raw record of the same (dataset, model), with the
    learned Freq-SAPF gate stored in the record: alpha = softplus(b) at an item degree of 30, the slope
    omega, and the mean alpha_i of tail (f < 30) and head (f >= 30) items (significance:
    reports/improvement_significance.md).
    """
    raw = {
        (r["dataset"].lower(), r["model"].lower()): r
        for r in records
        if r.get("feature_mode", "raw").lower() == "raw"
    }
    pairs = {}
    for key, r in deduped.items():
        if (
            key in raw
            and float(r.get("recall@20") or 0) > 0
            and float(raw[key].get("recall@20") or 0) > 0
        ):
            pairs.setdefault(r["dataset"], []).append((r, raw[key]))
    if not pairs:
        return []
    rel = lambda a, b, k: (
        (float(a[k]) / float(b[k]) - 1) * 100 if float(b.get(k) or 0) > 0 else 0.0
    )  # noqa: E731
    n = sum(len(v) for v in pairs.values())
    wins = sum(rel(a, b, "recall@20") > 0 for v in pairs.values() for a, b in v)
    out = [
        f"\n## {mode_label} vs Raw (test split)\n",
        f"Same model, same dataset, same hyperparameters; the raw record is the baseline run "
        f"([`baseline_report.md`](baseline_report.md)). R@20 higher in **{wins}/{n}** cells. α = softplus(b) is the prior "
        f"weight at an item degree of 30 and ω the learned frequency slope (α_i = softplus(b + ω φ_i), φ_i > 0 "
        f"for tail items); α tail / head are the mean α_i of items with degree < 30 / >= 30. Paired significance tests: "
        f"[`improvement_significance.md`](improvement_significance.md).\n",
    ]
    header = [
        [
            H("Dataset", 2),
            H("Model", 2),
            H("Recall@20", colspan=3, bg=GROUP_BG["recall"]),
            H("NDCG@20", colspan=3, bg=GROUP_BG["ndcg"]),
            H("Freq-SAPF Gate", colspan=4, bg=GROUP_BG["stats"]),
        ],
        [H("Raw"), H(mode_label), H("Δ"), H("Raw"), H(mode_label), H("Δ"),
         H("α"), H("ω"), H("α tail"), H("α head")],
    ]
    groups = []
    for ds in sorted(pairs, key=str.lower):
        rows = []
        for a, b in sorted(pairs[ds], key=lambda x: x[0]["model"].lower()):
            rows.append(
                [
                    C(a["model"], weight=600),
                    f"{float(b['recall@20']):.4f}",
                    C(f"{float(a['recall@20']):.4f}", COLORS["r20"], bold=True),
                    delta_cell(rel(a, b, "recall@20")),
                    f"{float(b['ndcg@20']):.4f}",
                    C(f"{float(a['ndcg@20']):.4f}", COLORS["n20"], bold=True),
                    delta_cell(rel(a, b, "ndcg@20")),
                    f"{a['alpha']:.3f}" if "alpha" in a else "-",
                    f"{a['omega']:+.3f}" if "omega" in a else "-",
                    f"{a['alpha_tail']:.3f}" if a.get("alpha_tail") is not None else "-",
                    f"{a['alpha_head']:.3f}" if a.get("alpha_head") is not None else "-",
                ]
            )
        groups.append((ds.upper(), rows))
    out.append(html_table(header, groups))
    return out


class TrainingStudioMonitor:
    LOG_WIDTH = 120  # console width when stdout is not a terminal

    def __init__(
        self,
        queue_jobs,
        device_name=None,
        feature_mode="raw",
        title="Multimodal Training Studio",
        info="Concurrency: Sequential Worker | Target Metric: Recall@20",
    ):
        try:
            terminal_width = max(120, os.get_terminal_size().columns)
        except Exception:
            terminal_width = self.LOG_WIDTH
        self.console = Console(width=terminal_width, highlight=False)
        self.queue_jobs = queue_jobs  # list of (dataset, model)
        self.total_jobs = len(queue_jobs)
        self.current_job_idx = 0
        self.completed_jobs = 0
        self.start_time = time.time()
        self.results_ledger = []  # list of dicts recording best results
        self.feature_mode = feature_mode
        self.banner_title, self.banner_info = title, info

        self.device_name = device_name or detect_device()

        self.print_top_banner()

    def print_top_banner(self):
        banner_text = Text()
        banner_text.append(
            f"⚡ CRAFT-MMRec {self.banner_title} ⚡\n", style="bold yellow"
        )
        banner_text.append(
            f"Target Device: {self.device_name} | Platform: {sys.platform}\n",
            style="bold green",
        )
        banner_text.append(
            f"Active Queue: {self.total_jobs} runs | {self.banner_info}",
            style="bold magenta",
        )
        panel = Panel(banner_text, border_style="bright_blue", expand=False)
        self.console.print(panel)

    def start_job(self, dataset, model, total_epochs, feature_mode=None):
        self.current_dataset = dataset
        self.current_model = model
        self.current_feature_mode = feature_mode or self.feature_mode
        self.total_epochs = total_epochs
        self.job_start_time = time.time()
        self.current_job_idx += 1
        self.current_best_valid = 0.0
        self.epoch_start_time = time.time()
        self.current_epoch = 1

        self.console.print()
        header = Text(
            f"▶ [{self.current_job_idx}/{self.total_jobs}] Running: {model} on {dataset.upper()} ({total_epochs} Max Epochs)",
            style="bold cyan",
        )
        self.console.print(header)

        # Print table header for epoch logs
        header_table = Table(
            box=box.HORIZONTALS,
            header_style="bold white on blue",
            show_header=True,
            expand=False,
        )
        header_table.add_column(
            "Dataset / Model", style="bright_cyan", width=18, no_wrap=True
        )
        header_table.add_column("Progress Bar", width=22, no_wrap=True)
        header_table.add_column(
            "Epoch", justify="center", style="bold yellow", width=8, no_wrap=True
        )
        header_table.add_column(
            "Speed", justify="right", style="green", width=11, no_wrap=True
        )
        header_table.add_column(
            "Train Loss", justify="right", style="magenta", width=11, no_wrap=True
        )
        header_table.add_column(
            "Valid R@20", justify="right", style="bold white", width=13, no_wrap=True
        )
        header_table.add_column(
            "Elapsed", justify="center", style="cyan", width=9, no_wrap=True
        )
        header_table.add_column(
            "Realtime ETA", justify="center", style="yellow", width=11, no_wrap=True
        )
        header_table.add_column("Status", justify="center", width=13, no_wrap=True)
        self.console.print(header_table)

    def start_epoch(self, epoch_idx, total_batches):
        self.current_epoch = epoch_idx + 1
        self.total_batches = total_batches
        self.epoch_start_time = time.time()
        self.update_batch(0, total_batches, 0.0)

    def update_batch(self, batch_idx, total_batches, batch_loss):
        if not sys.stdout.isatty():
            # If output is redirected to log file, throttle updates to prevent log bloat
            step_interval = max(1, total_batches // 4)
            if batch_idx % step_interval != 0 and batch_idx != total_batches:
                return

        now = time.time()
        elapsed_sec = now - self.epoch_start_time
        pct = min(1.0, batch_idx / max(1, total_batches))
        speed_bat_sec = batch_idx / max(0.001, elapsed_sec)
        rem_batches = max(0, total_batches - batch_idx)
        eta_sec = rem_batches / max(0.001, speed_bat_sec) if speed_bat_sec > 0 else 0

        filled = int(14 * pct)
        bar = "━" * filled + ("╸" if filled < 14 and filled > 0 else "")
        empty = " " * (14 - len(bar))
        pbar_str = f"[{bar}{empty}] {int(pct*100):3d}%"

        ep_str = f"{self.current_epoch:02d}/{self.total_epochs:02d}"
        speed_str = f"⚡ {speed_bat_sec:.1f} b/s"
        loss_str = f"{batch_loss:.4f}" if batch_loss > 0 else "..."
        valid_str = (
            "..." if self.current_best_valid <= 0 else f"{self.current_best_valid:.4f}"
        )
        elap_str = f"⏱ {timedelta(seconds=int(elapsed_sec))}"
        eta_str = f"⏳ {timedelta(seconds=int(eta_sec))}"
        status_str = "⚡ RUNNING"

        # Format line with clean in-place carriage return
        line = (
            f"\r  \033[1;36m{self.current_dataset[:6]:<6}/{self.current_model[:9]:<9}\033[0m │ "
            f"\033[32m{pbar_str}\033[0m │ "
            f"\033[1;33m{ep_str:^6}\033[0m │ "
            f"\033[32m{speed_str:>10}\033[0m │ "
            f"\033[35m{loss_str:>10}\033[0m │ "
            f"\033[1;37m{valid_str:>12}\033[0m │ "
            f"\033[36m{elap_str:^8}\033[0m │ "
            f"\033[33m{eta_str:^10}\033[0m │ "
            f"\033[1;34m{status_str:^11}\033[0m"
        )
        sys.stdout.write(line)
        sys.stdout.flush()

    def update_eval(self, epoch_idx):
        now = time.time()
        start_t = getattr(
            self, "epoch_start_time", getattr(self, "job_start_time", now)
        )
        elapsed_sec = now - start_t
        ep_str = f"{self.current_epoch:02d}/{self.total_epochs:02d}"
        pbar_str = "[━━━━━━━━━━━━━━] 100%"
        elap_str = f"⏱ {timedelta(seconds=int(elapsed_sec))}"
        line = (
            f"\r  \033[1;36m{self.current_dataset[:6]:<6}/{self.current_model[:9]:<9}\033[0m │ "
            f"\033[1;32m{pbar_str}\033[0m │ "
            f"\033[1;33m{ep_str:^6}\033[0m │ "
            f"\033[32m{'evaluating':>10}\033[0m │ "
            f"\033[35m{'...':>10}\033[0m │ "
            f"\033[1;33m{'evaluating':>12}\033[0m │ "
            f"\033[36m{elap_str:^8}\033[0m │ "
            f"\033[33m{'⏳ ...':^10}\033[0m │ "
            f"\033[1;33m{'⏳ EVAL':^11}\033[0m"
        )
        sys.stdout.write(line)
        sys.stdout.flush()

    def finish_epoch(
        self,
        epoch_idx,
        train_loss,
        valid_score,
        test_result,
        is_best=False,
        early_stopped=False,
    ):
        now = time.time()
        start_t = getattr(
            self, "epoch_start_time", getattr(self, "job_start_time", now)
        )
        epoch_sec = now - start_t
        if is_best:
            self.current_best_valid = valid_score

        # Clear the in-place live progress line
        sys.stdout.write("\r" + " " * 120 + "\r")
        sys.stdout.flush()

        pbar = "[bold green]━━━━━━━━━━━━━━[/bold green] [bold white]100%[/bold white]"
        ep_str = f"{epoch_idx+1:02d}/{self.total_epochs:02d}"
        speed_str = f"⚡ {epoch_sec:.1f}s/ep"
        loss_val = (
            train_loss
            if isinstance(train_loss, (float, int))
            else (train_loss[0] if train_loss else 0.0)
        )
        loss_str = f"{loss_val:.4f}"

        if is_best:
            valid_str = f"★ [bold green]{valid_score:.4f}[/bold green]"
            status_str = "[bold green]★ NEW BEST[/bold green]"
        elif early_stopped:
            valid_str = f"{valid_score:.4f}"
            status_str = "[bold yellow]EARLY STOP[/bold yellow]"
        else:
            valid_str = f"{valid_score:.4f}"
            status_str = "[dim cyan]✓ DONE[/dim cyan]"

        elap_str = f"⏱ {timedelta(seconds=int(epoch_sec))}"
        eta_str = "✓ DONE"

        # Print frozen completed row with exact matching dimensions
        completed_row = Table(
            box=box.HORIZONTALS,
            header_style="bold white on blue",
            show_header=False,
            expand=False,
        )
        completed_row.add_column(width=18, no_wrap=True)
        completed_row.add_column(width=22, no_wrap=True)
        completed_row.add_column(
            justify="center", style="bold yellow", width=8, no_wrap=True
        )
        completed_row.add_column(justify="right", style="green", width=11, no_wrap=True)
        completed_row.add_column(
            justify="right", style="magenta", width=11, no_wrap=True
        )
        completed_row.add_column(
            justify="right", style="bold white", width=13, no_wrap=True
        )
        completed_row.add_column(justify="center", style="cyan", width=9, no_wrap=True)
        completed_row.add_column(
            justify="center", style="yellow", width=11, no_wrap=True
        )
        completed_row.add_column(justify="center", width=13, no_wrap=True)

        completed_row.add_row(
            f"{self.current_dataset} / {self.current_model}",
            pbar,
            ep_str,
            speed_str,
            loss_str,
            valid_str,
            elap_str,
            eta_str,
            status_str,
        )
        self.console.print(completed_row)

    def finish_job(
        self, best_valid_score, best_test_result, best_epoch, status="✓ CONVERGED"
    ):
        self.completed_jobs += 1
        elapsed_sec = time.time() - self.job_start_time

        job_record = {
            "dataset": self.current_dataset,
            "model": self.current_model,
            "feature_mode": getattr(self, "current_feature_mode", self.feature_mode),
            "epochs": f"{best_epoch}/{self.total_epochs}",
            "time_taken": str(timedelta(seconds=int(elapsed_sec))),
            "time_sec": elapsed_sec,
            "best_valid_r20": best_valid_score,
            "recall@10": best_test_result.get("recall@10", 0.0),
            "recall@20": best_test_result.get("recall@20", 0.0),
            "recall@50": best_test_result.get("recall@50", 0.0),
            "ndcg@10": best_test_result.get("ndcg@10", 0.0),
            "ndcg@20": best_test_result.get("ndcg@20", 0.0),
            "ndcg@50": best_test_result.get("ndcg@50", 0.0),
            "precision@20": best_test_result.get("precision@20", 0.0),
            "map@20": best_test_result.get("map@20", 0.0),
            "status": status,
        }
        self.results_ledger.append(job_record)

        # Print Dedicated Result Table for this Completed Model
        self.render_single_job_result(job_record)

        # Print Queue Progress Bar if running multiple jobs
        self.print_queue_progress()

    def print_queue_progress(self, rate_jobs=None):
        """Queue panel; the ETA extrapolates the time per job over `rate_jobs` (default: all done)."""
        if self.total_jobs <= 1:
            return
        rate_jobs = self.completed_jobs if rate_jobs is None else rate_jobs
        queue_pct = (self.completed_jobs / self.total_jobs) * 100.0
        tot_elapsed = time.time() - self.start_time
        if self.completed_jobs < self.total_jobs:
            tot_eta = (tot_elapsed / max(1, rate_jobs)) * (
                self.total_jobs - self.completed_jobs
            )
            tot_eta_str = str(timedelta(seconds=int(tot_eta)))
        else:
            tot_eta_str = "00:00"

        q_bar = "━" * int(20 * (self.completed_jobs / self.total_jobs))
        q_empty = " " * (20 - len(q_bar))

        queue_text = Text()
        queue_text.append("Queue Progress: ", style="bold white")
        queue_text.append(f"[{q_bar}{q_empty}] {queue_pct:.1f}%", style="bold green")
        queue_text.append(
            f" | Runs: {self.completed_jobs}/{self.total_jobs} done",
            style="bold yellow",
        )
        queue_text.append(
            f" | Total Elapsed: ⏱ {timedelta(seconds=int(tot_elapsed))}",
            style="bold cyan",
        )
        queue_text.append(f" | Total ETA: ⏳ {tot_eta_str}", style="bold magenta")
        self.console.print(Panel(queue_text, border_style="green", expand=False))

    def render_single_job_result(self, r):
        table = Table(
            box=box.HEAVY_EDGE,
            border_style="bright_green",
            header_style="bold bright_green",
            show_lines=True,
            expand=False,
        )
        table.add_column("Dataset", style="bold cyan", no_wrap=True)
        table.add_column("Model", style="bold white", no_wrap=True)
        table.add_column("Epochs", justify="center", style="yellow", no_wrap=True)
        table.add_column("Time Taken", justify="center", style="cyan", no_wrap=True)
        table.add_column("R@10", justify="right", style="bold green", no_wrap=True)
        table.add_column("R@20", justify="right", style="bold green", no_wrap=True)
        table.add_column("R@50", justify="right", style="bold green", no_wrap=True)
        table.add_column("N@10", justify="right", style="bold yellow", no_wrap=True)
        table.add_column("N@20", justify="right", style="bold yellow", no_wrap=True)
        table.add_column("N@50", justify="right", style="bold yellow", no_wrap=True)
        table.add_column(
            "Status", justify="center", style="bold bright_green", no_wrap=True
        )

        table.add_row(
            f"{r['dataset']} [{r.get('feature_mode', 'raw')}]",
            r["model"],
            r["epochs"],
            r["time_taken"],
            f"{r['recall@10']:.4f}",
            f"{r['recall@20']:.4f}",
            f"{r['recall@50']:.4f}",
            f"{r['ndcg@10']:.4f}",
            f"{r['ndcg@20']:.4f}",
            f"{r['ndcg@50']:.4f}",
            r["status"],
        )
        self.console.print()
        self.console.print(table)

    def render_final_summary(self):
        # Only render final summary if multiple distinct models were queued and evaluated
        distinct_jobs = {}
        for r in self.results_ledger:
            distinct_jobs[
                (
                    r["dataset"].lower(),
                    r["model"].lower(),
                    r.get("feature_mode", "raw").lower(),
                )
            ] = r

        if len(distinct_jobs) > 1:
            self.console.print()
            celebration = Panel(
                Text(
                    "🎉 All Queued Model Benchmark Runs Completed 🎉",
                    justify="center",
                    style="bold bright_green",
                ),
                border_style="bright_green",
                expand=False,
            )
            self.console.print(celebration)

            summary_table = Table(
                box=box.HEAVY_EDGE,
                border_style="bright_green",
                header_style="bold bright_green",
                show_lines=True,
                expand=False,
            )
            summary_table.add_column("Dataset", style="bold cyan", no_wrap=True)
            summary_table.add_column("Mode", style="bold magenta", no_wrap=True)
            summary_table.add_column("Model", style="bold white", no_wrap=True)
            summary_table.add_column(
                "Epochs", justify="center", style="yellow", no_wrap=True
            )
            summary_table.add_column(
                "Time Taken", justify="center", style="cyan", no_wrap=True
            )
            summary_table.add_column(
                "R@10", justify="right", style="bold green", no_wrap=True
            )
            summary_table.add_column(
                "R@20", justify="right", style="bold green", no_wrap=True
            )
            summary_table.add_column(
                "R@50", justify="right", style="bold green", no_wrap=True
            )
            summary_table.add_column(
                "N@10", justify="right", style="bold yellow", no_wrap=True
            )
            summary_table.add_column(
                "N@20", justify="right", style="bold yellow", no_wrap=True
            )
            summary_table.add_column(
                "N@50", justify="right", style="bold yellow", no_wrap=True
            )
            summary_table.add_column(
                "Status", justify="center", style="bold bright_green", no_wrap=True
            )
            show_gate = any("alpha" in r for r in distinct_jobs.values())
            if show_gate:
                summary_table.add_column(
                    "α / ω (tail|head)", justify="right", style="cyan", no_wrap=True
                )

            def gate_cell(r):
                if "alpha" not in r:
                    return "-"
                tail, head = r.get("alpha_tail"), r.get("alpha_head")
                grp = (
                    f" ({tail:.2f}|{head:.2f})"
                    if tail is not None and head is not None
                    else ""
                )
                return f"{r['alpha']:.2f} / {r.get('omega', 0.0):+.2f}{grp}"

            for r in distinct_jobs.values():
                summary_table.add_row(
                    r["dataset"],
                    r.get("feature_mode", "raw"),
                    r["model"],
                    r["epochs"],
                    r["time_taken"],
                    f"{r['recall@10']:.4f}",
                    f"{r['recall@20']:.4f}",
                    f"{r['recall@50']:.4f}",
                    f"{r['ndcg@10']:.4f}",
                    f"{r['ndcg@20']:.4f}",
                    f"{r['ndcg@50']:.4f}",
                    r["status"],
                    *([gate_cell(r)] if show_gate else []),
                )
            self.console.print(summary_table)

    def export_html_markdown_report(self, output_paths):
        """Persist benchmark history and write separate raw/CRAFT Markdown reports."""
        import json

        if isinstance(output_paths, dict):
            mode_paths = {}
            for mode, paths in output_paths.items():
                if isinstance(paths, (str, os.PathLike)):
                    paths = [paths]
                mode_paths[str(mode).lower()] = list(paths)
        else:
            mode_paths = {"raw": list(output_paths)}

        first_paths = next((paths for paths in mode_paths.values() if paths), [])
        if not first_paths:
            return

        history_file = os.path.join(
            os.path.dirname(os.path.abspath(first_paths[0])), "benchmark_history.json"
        )
        history_records = []
        if os.path.exists(history_file):
            try:
                with open(history_file, "r", encoding="utf-8") as f:
                    history_records = json.load(f)
            except Exception:
                history_records = []

        seen = {}
        for r in history_records:
            seen[
                (
                    r["dataset"].lower(),
                    r["model"].lower(),
                    r.get("feature_mode", "raw").lower(),
                )
            ] = r
        for r in self.results_ledger:
            seen[
                (
                    r["dataset"].lower(),
                    r["model"].lower(),
                    r.get("feature_mode", "raw").lower(),
                )
            ] = r

        all_records = list(seen.values())
        for r in all_records:
            r.setdefault("feature_mode", "raw")
        try:
            with open(history_file, "w", encoding="utf-8") as f:
                json.dump(all_records, f, indent=2)
        except Exception:
            pass

        updated_paths = []
        for mode, paths in mode_paths.items():
            content = render_benchmark_markdown(all_records, mode, self.device_name)
            if content is None:
                continue
            for p in paths:
                os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
                with open(p, "w", encoding="utf-8") as f:
                    f.write(content)
                updated_paths.append(p)

        if updated_paths:
            self.console.print(
                "[dim green]✓ Benchmark reports updated: "
                f"{', '.join(updated_paths)}[/dim green]"
            )


class StageStudioMonitor(TrainingStudioMonitor):
    """The training studio for the closed-form stages (alignment probes, frozen prior, significance
    tests): each job runs named steps instead of epochs, a step can show live batch
    progress, and the per-job result table has the stage's own `columns`.

    columns: [(header, style)] between the Dataset / Model and the Time / Status columns
    (show_model=False drops the Model column, e.g. when every job is the same stage).
    """

    LOG_WIDTH = 160
    STEP_COLUMNS = (
        ("Dataset / Job", 18, "left", "bright_cyan"),
        ("Progress Bar", 22, "left", None),
        ("Step", 7, "center", "bold yellow"),
        ("Stage", 28, "left", "bold white"),
        ("Detail", 20, "right", "magenta"),
        ("Elapsed", 9, "center", "cyan"),
        ("Status", 13, "center", None),
    )

    def __init__(
        self,
        queue_jobs,
        title,
        columns,
        info="Concurrency: Sequential Worker",
        device_name=None,
        feature_mode="raw",
        show_model=True,
    ):
        self.columns = list(columns)
        self.show_model = show_model
        self.run_jobs = 0
        self.step_name = None
        super().__init__(
            queue_jobs,
            device_name=device_name,
            feature_mode=feature_mode,
            title=title,
            info=info,
        )

    def _step_table(self, show_header):
        t = Table(
            box=box.HORIZONTALS,
            header_style="bold white on blue",
            show_header=show_header,
            expand=False,
        )
        for name, width, justify, style in self.STEP_COLUMNS:
            t.add_column(
                name if show_header else "",
                justify=justify,
                style=style,
                width=width,
                no_wrap=True,
            )
        return t

    def start_job(self, dataset, model, n_steps=None, feature_mode=None):
        self.current_dataset, self.current_model = dataset, model
        self.current_feature_mode = feature_mode or self.feature_mode
        self.n_steps, self.step_idx, self.step_name = n_steps, 0, None
        self.job_start_time = time.time()
        self.current_job_idx += 1
        self.console.print()
        steps = f" ({n_steps} Steps)" if n_steps else ""
        self.console.print(
            Text(
                f"▶ [{self.current_job_idx}/{self.total_jobs}] Running: {model} on "
                f"{dataset.upper()}{steps}",
                style="bold cyan",
            )
        )
        self.console.print(self._step_table(True))

    def step(self, name, detail="", total=None):
        """Freeze the running step and start `name` (`total` batches if it reports progress)."""
        self._close_step()
        self.step_idx += 1
        self.step_name, self.step_detail, self.step_total = name, detail, total
        self.step_start = time.time()
        self.advance(0)

    def advance(self, done, detail=None):
        """Live in-place progress line of the running step (throttled when stdout is not a tty)."""
        if self.step_name is None:
            return
        if detail is not None:
            self.step_detail = detail
        total = self.step_total
        if (
            not sys.stdout.isatty()
            and total
            and done not in (0, total)
            and done % max(1, total // 4)
        ):
            return
        pct = min(1.0, done / total) if total else 0.0
        filled = int(14 * pct)
        bar = "━" * filled + ("╸" if 0 < filled < 14 else "")
        pbar = (
            f"[{bar}{' ' * (14 - len(bar))}] {int(pct * 100):3d}%"
            if total
            else "[" + "·" * 14 + "]  ..."
        )
        step = f"{self.step_idx}/{self.n_steps}" if self.n_steps else f"{self.step_idx}"
        elap = f"⏱ {timedelta(seconds=int(time.time() - self.step_start))}"
        line = (
            f"\r  \033[1;36m{self.current_dataset[:6]:<6}/{self.current_model[:9]:<9}\033[0m │ "
            f"\033[32m{pbar:<20}\033[0m │ "
            f"\033[1;33m{step:^5}\033[0m │ "
            f"\033[1;37m{self.step_name[:26]:<26}\033[0m │ "
            f"\033[35m{str(self.step_detail)[:18]:>18}\033[0m │ "
            f"\033[36m{elap:^8}\033[0m │ "
            f"\033[1;34m{'⚡ RUNNING':^11}\033[0m"
        )
        sys.stdout.write(line)
        sys.stdout.flush()

    def _close_step(self, status="[dim cyan]✓ DONE[/dim cyan]"):
        if self.step_name is None:
            return
        sys.stdout.write("\r" + " " * 130 + "\r")
        sys.stdout.flush()
        row = self._step_table(False)
        step = f"{self.step_idx}/{self.n_steps}" if self.n_steps else f"{self.step_idx}"
        row.add_row(
            f"{self.current_dataset} / {self.current_model}",
            "[bold green]━━━━━━━━━━━━━━[/bold green] [bold white]100%[/bold white]",
            step,
            self.step_name,
            str(self.step_detail),
            f"⏱ {timedelta(seconds=int(time.time() - self.step_start))}",
            status,
        )
        self.console.print(row)
        self.step_name = None

    @staticmethod
    def _status_style(status):
        return (
            "bold red"
            if "FAIL" in status or status.startswith("✗")
            else "bold bright_green" if status.startswith("✓") else "bold yellow"
        )

    def finish_job(self, row, status="✓ DONE"):
        """Close the job with its result `row` (one value per column) and print the queue panel."""
        self._close_step(
            "[bold red]✗ FAILED[/bold red]"
            if "FAIL" in status
            else "[dim cyan]✓ DONE[/dim cyan]"
        )
        self.completed_jobs += 1
        self.run_jobs += 1
        elapsed = time.time() - self.job_start_time
        r = {
            "dataset": self.current_dataset,
            "model": self.current_model,
            "feature_mode": self.current_feature_mode,
            "row": [str(v) for v in row],
            "time_taken": str(timedelta(seconds=int(elapsed))),
            "time_sec": elapsed,
            "status": status,
        }
        self.results_ledger.append(r)
        self.render_single_job_result(r)
        self.print_queue_progress(rate_jobs=self.run_jobs)

    def fail_job(self, error, status=None):
        self._close_step("[bold red]✗ FAILED[/bold red]")
        self.console.print(
            f"[bold red]✗ {self.current_model} on {self.current_dataset}: {error}[/bold red]"
        )
        self.finish_job(
            ["-"] * len(self.columns),
            status=status or f"FAILED ({type(error).__name__})",
        )

    def skip_job(
        self,
        dataset,
        model,
        row,
        reason="Already completed",
        status="✓ CACHED",
        feature_mode=None,
    ):
        """A job whose result is reused: print it like a finished one, without steps."""
        self.current_job_idx += 1
        self.completed_jobs += 1
        mode = feature_mode or self.feature_mode
        self.console.print(
            f"\n[bold green]⏭ Skipping {model} on {dataset} ({mode}): {reason}.[/bold green]"
        )
        r = {
            "dataset": dataset,
            "model": model,
            "feature_mode": mode,
            "row": [str(v) for v in row],
            "time_taken": "-",
            "time_sec": 0.0,
            "status": status,
        }
        self.results_ledger.append(r)
        self.render_single_job_result(r)

    def _result_table(self):
        t = Table(
            box=box.HEAVY_EDGE,
            border_style="bright_green",
            header_style="bold bright_green",
            show_lines=True,
            expand=False,
        )
        t.add_column("Dataset", style="bold cyan", no_wrap=True)
        if self.show_model:
            t.add_column("Model", style="bold white", no_wrap=True)
        for header, style in self.columns:
            t.add_column(header, justify="right", style=style, no_wrap=True)
        t.add_column("Time", justify="center", style="cyan", no_wrap=True)
        t.add_column("Status", justify="center", no_wrap=True)
        return t

    def _result_row(self, t, r):
        t.add_row(
            r["dataset"],
            *([r["model"]] if self.show_model else []),
            *r["row"],
            r["time_taken"],
            Text(r["status"], style=self._status_style(r["status"])),
        )

    def render_single_job_result(self, r):
        t = self._result_table()
        self._result_row(t, r)
        self.console.print()
        self.console.print(t)

    def render_final_summary(self, title="🎉 All Queued Runs Completed 🎉"):
        if len(self.results_ledger) <= 1:
            return
        self.console.print()
        self.console.print(
            Panel(
                Text(title, justify="center", style="bold bright_green"),
                border_style="bright_green",
                expand=False,
            )
        )
        t = self._result_table()
        for r in self.results_ledger:
            self._result_row(t, r)
        self.console.print(t)

    def report_written(self, *paths):
        self.console.print(
            f"[dim green]✓ Reports updated: {', '.join(str(p) for p in paths)}[/dim green]"
        )
