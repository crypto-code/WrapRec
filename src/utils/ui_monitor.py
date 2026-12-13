# coding: utf-8
"""
UI Monitor & Terminal Studio for MMRec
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

from utils.results_store import load_results, save_mode_json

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
    """Inline-styled HTML table in the style of baseline.md.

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
    mode_label = "Baseline" if mode == "raw" else mode
    mode_desc = "Raw Features" if mode == "raw" else f"Backbones wrapped by '{mode}'"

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
        f"MMRec {mode_label} Report ({mode_desc})",
        [
            ("Generated on", time.strftime("%Y-%m-%d %H:%M:%S")),
            ("Device", device_name),
            ("Mode", mode),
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
    """Test-split gains of a wrapper over the raw (baseline) record of the same (dataset, model)."""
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
        f"\n## {mode_label} vs Baseline (test split)\n",
        f"Same model, same dataset, same hyperparameters; the baseline record is the raw run "
        f"([`baseline.md`](baseline.md)). R@20 higher in **{wins}/{n}** cells. Paired significance tests: "
        f"`python scripts/eval_significance.py --wrapper {mode_label}`.\n",
    ]
    header = [
        [
            H("Dataset", 2),
            H("Model", 2),
            H("Recall@20", colspan=3, bg=GROUP_BG["recall"]),
            H("NDCG@20", colspan=3, bg=GROUP_BG["ndcg"]),
        ],
        [H("Baseline"), H(mode_label), H("Δ"), H("Baseline"), H(mode_label), H("Δ")],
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
        live=None,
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
        self.live = live  # utils.live_state.LiveState feeding the web dashboard (scripts/dashboard.py), or None

        self.device_name = device_name or detect_device()

        self.print_top_banner()

    def print_top_banner(self):
        banner_text = Text()
        banner_text.append(
            f"⚡ MMRec {self.banner_title} ⚡\n", style="bold yellow"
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
        if self.live:
            self.live.start_job(dataset, model, total_epochs)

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
        if self.live:
            self.live.batch(self.current_epoch, batch_idx, total_batches, batch_loss)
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
        if self.live:
            self.live.evaluating()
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
        if self.live:
            self.live.epoch(epoch_idx + 1, train_loss, valid_score, test_result, is_best, epoch_sec)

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
        if self.live:
            self.live.finish_job(job_record)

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
                )
            self.console.print(summary_table)

    def export_html_markdown_report(self, output_paths):
        """Persist benchmark history and write one Markdown report per feature mode."""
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
        # results that exist only in a report / <wrapper>_results.json (history lost or never written) are carried
        # over too: the reports are rewritten from this set, so they must not shrink to the cells run just now
        reports_dir = os.path.dirname(os.path.abspath(first_paths[0]))
        for mode in set(mode_paths) | {"raw"}:
            for (ds, model), r in load_results(reports_dir, mode).items():
                seen.setdefault((ds, model, mode), r)
        for r in self.results_ledger:
            seen[
                (
                    r["dataset"].lower(),
                    r["model"].lower(),
                    r.get("feature_mode", "raw").lower(),
                )
            ] = r

        all_records = [{k: v for k, v in r.items() if not k.startswith("_")} for r in seen.values()]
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
            try:  # <wrapper>_results.json next to its report: a second copy that can restore the results
                save_mode_json(os.path.dirname(os.path.abspath(first_paths[0])), mode, all_records)
            except OSError:
                pass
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
