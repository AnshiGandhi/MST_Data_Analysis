from __future__ import annotations

import ast
import csv
import math
import re
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np
from scipy import stats

MPLCONFIG = Path(__file__).resolve().parent / ".matplotlib"
MPLCONFIG.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG))

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "analysis_outputs"
OUTDIR.mkdir(exist_ok=True)


CONDITIONS = {
    "both": {
        "label": "Both item and task boundary",
        "data_dir": ROOT / "MST_Data" / "Both_item_task" / "both_data",
        "object_bins": ROOT / "MST_Data" / "Both_item_task" / "Set6 bins.txt",
        "scene_bins": ROOT / "MST_Data" / "Both_item_task" / "SetScC bins.txt",
    },
    "item_only": {
        "label": "Item-only boundary",
        "data_dir": ROOT / "MST_Data" / "item_only" / "item_only_data",
        "object_bins": ROOT / "MST_Data" / "item_only" / "Set6 bins.txt",
        "scene_bins": ROOT / "MST_Data" / "item_only" / "SetScC bins.txt",
    },
    "task_only": {
        "label": "Task-only boundary",
        "data_dir": ROOT / "MST_Data" / "task_only" / "task_only_data",
        "object_bins": ROOT / "MST_Data" / "task_only" / "Set6 bins_ob.txt",
        "scene_bins": None,
    },
}

BOUNDARY_LABELS = ["post", "mid", "pre"]
BOUNDARY_POSITIONS = {1: "post", 4: "mid", 7: "pre"}
RESPONSE_MAP = {"o": "old", "n": "new", "s": "similar"}


@dataclass
class Session:
    participant_id: str
    condition: str
    task_file: Path
    test_file: Path
    attempt_index: int
    selected: bool
    note: str


def parse_bins(path: Path | None) -> dict[int, int]:
    bins: dict[int, int] = {}
    if path is None:
        return bins
    with open(path, encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item, lure_bin = line.split()
            bins[int(item)] = int(lure_bin)
    return bins


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def normalize_slashes(value: str) -> str:
    return value.replace("\\\\", "/").replace("\\", "/").strip()


def has_real_value(value: str | None) -> bool:
    return value is not None and value.strip() not in {"", "None", "nan"}


def parse_image_info(image_path: str) -> dict[str, object]:
    clean = normalize_slashes(image_path)
    prefix, filename = clean.split("/", 1)
    stem = Path(filename).stem
    suffix = stem[-1].lower() if stem and stem[-1].isalpha() else ""
    match = re.search(r"(\d+)", stem)
    number = int(match.group(1)) if match else None
    return {
        "path": clean,
        "prefix": prefix,
        "stem": stem,
        "number": number,
        "suffix": suffix,
    }


def canonical_key(image_path: str) -> tuple[str, int]:
    info = parse_image_info(image_path)
    return info["prefix"], int(info["number"])


def resolve_sessions() -> tuple[list[Session], list[dict[str, str]]]:
    sessions: list[Session] = []
    exclusions: list[dict[str, str]] = []

    for condition, cfg in CONDITIONS.items():
        by_pid: dict[str, dict[str, list[Path]]] = defaultdict(lambda: {"task": [], "test": []})
        for path in sorted(cfg["data_dir"].glob("*.csv")):
            pid = path.name.split("_")[0]
            kind = "test" if "_test_" in path.name else "task"
            by_pid[pid][kind].append(path)

        for pid, files in sorted(by_pid.items()):
            task_files = sorted(files["task"])
            test_files = sorted(files["test"])
            pair_count = min(len(task_files), len(test_files))

            if pair_count == 0:
                reason = "missing task file" if not task_files else "missing test file"
                exclusions.append(
                    {
                        "condition": condition,
                        "participant_id": pid,
                        "reason": reason,
                        "task_files": str(len(task_files)),
                        "test_files": str(len(test_files)),
                    }
                )
                continue

            if len(task_files) != len(test_files):
                exclusions.append(
                    {
                        "condition": condition,
                        "participant_id": pid,
                        "reason": "unbalanced attempts, latest complete pair retained",
                        "task_files": str(len(task_files)),
                        "test_files": str(len(test_files)),
                    }
                )

            for idx in range(pair_count):
                selected = idx == pair_count - 1
                note = "latest complete attempt retained" if pair_count > 1 and selected else ""
                sessions.append(
                    Session(
                        participant_id=pid,
                        condition=condition,
                        task_file=task_files[idx],
                        test_file=test_files[idx],
                        attempt_index=idx + 1,
                        selected=selected,
                        note=note,
                    )
                )
    return sessions, exclusions


def extract_main_task_trials(task_rows: list[dict[str, str]]) -> tuple[list[dict[str, object]], float | None, list[str]]:
    summary = task_rows[-1]
    main_stimuli: list[str]
    if "list_of_stimuli" in summary and has_real_value(summary.get("list_of_stimuli")):
        stimuli = ast.literal_eval(summary["list_of_stimuli"])
        main_stimuli = [normalize_slashes(item) for item in stimuli]
        stimulus_set = set(main_stimuli)
        candidate_rows = [
            row
            for row in task_rows
            if normalize_slashes(row.get("image_path", "")) in stimulus_set
        ]
    else:
        candidate_rows = [
            row
            for row in task_rows
            if has_real_value(row.get("image_path")) and "practice_images/" not in normalize_slashes(row["image_path"])
        ]
        main_stimuli = [normalize_slashes(row["image_path"]) for row in candidate_rows]

    trials: list[dict[str, object]] = []
    for idx, row in enumerate(candidate_rows, start=1):
        image_path = normalize_slashes(row["image_path"])
        rt = None
        key = None
        if has_real_value(row.get("key_resp_9.keys")) and has_real_value(row.get("key_resp_9.rt")):
            key = row["key_resp_9.keys"]
            rt = float(row["key_resp_9.rt"])
        elif has_real_value(row.get("key_resp_8.keys")) and has_real_value(row.get("key_resp_8.rt")):
            key = row["key_resp_8.keys"]
            rt = 3.0 + float(row["key_resp_8.rt"])

        within_event_position = ((idx - 1) % 7) + 1
        info = parse_image_info(image_path)
        trials.append(
            {
                "trial_index": idx,
                "event_index": ((idx - 1) // 7) + 1,
                "within_event_position": within_event_position,
                "boundary_label": BOUNDARY_POSITIONS.get(within_event_position, "other"),
                "image_path": image_path,
                "prefix": info["prefix"],
                "number": info["number"],
                "response_key": key,
                "rt": rt,
                "category": row.get("category", "") or info["prefix"].lower(),
            }
        )

    accuracy = None
    if summary.get("encoding_task_accuracy"):
        try:
            accuracy = float(summary["encoding_task_accuracy"])
        except ValueError:
            accuracy = None

    return trials, accuracy, main_stimuli


def extract_test_trials(
    test_rows: list[dict[str, str]],
    encoded_lookup: dict[tuple[str, int], dict[str, object]],
    object_bins: dict[int, int],
    scene_bins: dict[int, int],
) -> list[dict[str, object]]:
    trials: list[dict[str, object]] = []
    for row in test_rows:
        raw_path = row.get("image_path", "").strip()
        if not raw_path:
            continue

        image_path = normalize_slashes(raw_path)
        info = parse_image_info(image_path)
        prefix = info["prefix"]
        response = RESPONSE_MAP.get((row.get("key_resp_3.keys") or "").lower())
        rt = float(row["key_resp_3.rt"]) if has_real_value(row.get("key_resp_3.rt")) else None

        if prefix.lower() == "foils":
            trial_type = "foil"
            boundary_label = None
            lure_bin = None
        else:
            trial_type = "lure" if info["suffix"] == "b" else "target"
            base_key = (prefix, int(info["number"]))
            source = encoded_lookup.get(base_key, {})
            boundary_label = source.get("boundary_label")
            if prefix == "Objects":
                lure_bin = object_bins.get(int(info["number"]))
            else:
                lure_bin = scene_bins.get(int(info["number"]))

        trials.append(
            {
                "image_path": image_path,
                "prefix": prefix,
                "number": info["number"],
                "trial_type": trial_type,
                "boundary_label": boundary_label,
                "lure_bin": lure_bin,
                "response": response,
                "rt": rt,
            }
        )
    return trials


def participant_metrics(
    task_trials: list[dict[str, object]],
    test_trials: list[dict[str, object]],
) -> dict[str, float | str]:
    metrics: dict[str, float | str] = {}
    foil_trials = [t for t in test_trials if t["trial_type"] == "foil"]
    foil_old = mean([(t["response"] == "old") for t in foil_trials]) if foil_trials else math.nan
    foil_similar = mean([(t["response"] == "similar") for t in foil_trials]) if foil_trials else math.nan
    metrics["foil_old_rate"] = foil_old
    metrics["foil_similar_rate"] = foil_similar
    metrics["foil_new_rate"] = mean([(t["response"] == "new") for t in foil_trials]) if foil_trials else math.nan
    metrics["test_mean_rt"] = mean([t["rt"] for t in test_trials if t["rt"] is not None]) if test_trials else math.nan

    boundary_task_trials = [t for t in task_trials if t["boundary_label"] in BOUNDARY_LABELS]
    metrics["encoding_rt_all_boundary_positions"] = (
        mean([t["rt"] for t in boundary_task_trials if t["rt"] is not None]) if boundary_task_trials else math.nan
    )

    for boundary in BOUNDARY_LABELS:
        enc = [t for t in task_trials if t["boundary_label"] == boundary]
        metrics[f"encoding_rt_{boundary}"] = mean([t["rt"] for t in enc if t["rt"] is not None]) if enc else math.nan

        boundary_tests = [t for t in test_trials if t["boundary_label"] == boundary]
        targets = [t for t in boundary_tests if t["trial_type"] == "target"]
        lures = [t for t in boundary_tests if t["trial_type"] == "lure"]
        metrics[f"target_old_rate_{boundary}"] = mean([(t["response"] == "old") for t in targets]) if targets else math.nan
        metrics[f"target_old_rt_{boundary}"] = mean([t["rt"] for t in targets if t["rt"] is not None]) if targets else math.nan
        metrics[f"lure_similar_rate_{boundary}"] = mean([(t["response"] == "similar") for t in lures]) if lures else math.nan
        metrics[f"lure_new_rate_{boundary}"] = mean([(t["response"] == "new") for t in lures]) if lures else math.nan
        metrics[f"lure_similar_rt_{boundary}"] = mean([t["rt"] for t in lures if t["rt"] is not None]) if lures else math.nan
        metrics[f"REC_{boundary}"] = metrics[f"target_old_rate_{boundary}"] - foil_old
        metrics[f"LDI_{boundary}"] = metrics[f"lure_similar_rate_{boundary}"] - foil_similar

    for lure_bin in range(1, 6):
        bin_trials = [t for t in test_trials if t["trial_type"] == "lure" and t["lure_bin"] == lure_bin]
        metrics[f"lure_similar_rate_bin{lure_bin}"] = (
            mean([(t["response"] == "similar") for t in bin_trials]) if bin_trials else math.nan
        )
        metrics[f"lure_new_rate_bin{lure_bin}"] = mean([(t["response"] == "new") for t in bin_trials]) if bin_trials else math.nan

    return metrics


def clean_array(values: list[float]) -> np.ndarray:
    clean: list[float] = []
    for value in values:
        if value is None:
            continue
        if isinstance(value, float) and math.isnan(value):
            continue
        clean.append(float(value))
    return np.array(clean, dtype=float)


def mean_sd_sem(values: list[float]) -> tuple[float, float, float]:
    arr = clean_array(values)
    if arr.size == 0:
        return math.nan, math.nan, math.nan
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    sem = sd / math.sqrt(arr.size) if arr.size > 0 else math.nan
    return float(np.mean(arr)), sd, sem


def paired_ttest(a: list[float], b: list[float]) -> tuple[float, float, float]:
    pairs = [
        (float(x), float(y))
        for x, y in zip(a, b)
        if not (isinstance(x, float) and math.isnan(x)) and not (isinstance(y, float) and math.isnan(y))
    ]
    if len(pairs) < 2:
        return math.nan, math.nan, math.nan
    x = np.array([p[0] for p in pairs], dtype=float)
    y = np.array([p[1] for p in pairs], dtype=float)
    stat, pvalue = stats.ttest_rel(x, y)
    diff = x - y
    dz = float(np.mean(diff) / np.std(diff, ddof=1)) if len(diff) > 1 and np.std(diff, ddof=1) > 0 else math.nan
    return float(stat), float(pvalue), dz


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_metric_by_boundary(participant_rows: list[dict[str, object]], metric_prefix: str, ylabel: str, filename: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, condition in zip(axes, CONDITIONS.keys()):
        subset = [row for row in participant_rows if row["condition"] == condition]
        xs = np.arange(len(BOUNDARY_LABELS))
        means = []
        sems = []
        for boundary in BOUNDARY_LABELS:
            avg, _, sem = mean_sd_sem([row[f"{metric_prefix}_{boundary}"] for row in subset])
            means.append(avg)
            sems.append(sem)
        ax.errorbar(xs, means, yerr=sems, marker="o", linewidth=2, capsize=4, color="#1f4e79")
        ax.set_xticks(xs, ["Post", "Mid", "Pre"])
        ax.set_title(CONDITIONS[condition]["label"])
        ax.set_xlabel("Boundary status")
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(OUTDIR / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_lure_bins(participant_rows: list[dict[str, object]], filename: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {
        "both": "#1f4e79",
        "item_only": "#a0512d",
        "task_only": "#2f6b2f",
    }
    xs = np.arange(1, 6)
    for condition in CONDITIONS:
        subset = [row for row in participant_rows if row["condition"] == condition]
        means = []
        sems = []
        for lure_bin in xs:
            avg, _, sem = mean_sd_sem([row[f"lure_similar_rate_bin{lure_bin}"] for row in subset])
            means.append(avg)
            sems.append(sem)
        ax.errorbar(
            xs,
            means,
            yerr=sems,
            marker="o",
            linewidth=2,
            capsize=4,
            color=colors[condition],
            label=CONDITIONS[condition]["label"],
        )
    ax.set_xlabel("Lure bin (1 = most similar, 5 = least similar)")
    ax.set_ylabel('P("similar" | lure)')
    ax.set_xticks(xs)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTDIR / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    object_bins = {condition: parse_bins(cfg["object_bins"]) for condition, cfg in CONDITIONS.items()}
    scene_bins = {condition: parse_bins(cfg["scene_bins"]) for condition, cfg in CONDITIONS.items()}
    sessions, exclusions = resolve_sessions()

    session_rows: list[dict[str, object]] = []
    participant_rows: list[dict[str, object]] = []
    test_trial_rows: list[dict[str, object]] = []
    task_trial_rows: list[dict[str, object]] = []

    for session in sessions:
        task_rows = read_csv_rows(session.task_file)
        test_rows = read_csv_rows(session.test_file)
        task_trials, encoding_accuracy, _stimuli = extract_main_task_trials(task_rows)
        encoded_lookup = {canonical_key(str(t["image_path"])): t for t in task_trials}
        tests = extract_test_trials(
            test_rows,
            encoded_lookup,
            object_bins[session.condition],
            scene_bins[session.condition],
        )

        metrics = participant_metrics(task_trials, tests)
        participant_record: dict[str, object] = {
            "condition": session.condition,
            "condition_label": CONDITIONS[session.condition]["label"],
            "participant_id": session.participant_id,
            "encoding_accuracy": encoding_accuracy,
            "task_file": session.task_file.name,
            "test_file": session.test_file.name,
        }
        participant_record.update(metrics)

        participant_rows.append(participant_record)
        session_rows.append(
            {
                "condition": session.condition,
                "participant_id": session.participant_id,
                "attempt_index": session.attempt_index,
                "selected": session.selected,
                "note": session.note,
                "task_file": session.task_file.name,
                "test_file": session.test_file.name,
            }
        )

        for trial in task_trials:
            trial_row = {
                "condition": session.condition,
                "participant_id": session.participant_id,
            }
            trial_row.update(trial)
            task_trial_rows.append(trial_row)

        for trial in tests:
            trial_row = {
                "condition": session.condition,
                "participant_id": session.participant_id,
            }
            trial_row.update(trial)
            test_trial_rows.append(trial_row)

    selected_participants = []
    for condition in CONDITIONS:
        grouped = defaultdict(list)
        for row in participant_rows:
            if row["condition"] == condition:
                grouped[row["participant_id"]].append(row)
        for pid, rows in grouped.items():
            rows = sorted(rows, key=lambda r: (r["task_file"], r["test_file"]))
            selected_participants.append(rows[-1])
    participant_rows = sorted(selected_participants, key=lambda r: (r["condition"], r["participant_id"]))

    descriptives: list[dict[str, object]] = []
    for condition in CONDITIONS:
        subset = [row for row in participant_rows if row["condition"] == condition]
        descriptives.append(
            {
                "condition": condition,
                "condition_label": CONDITIONS[condition]["label"],
                "n_participants": len(subset),
                "mean_encoding_accuracy": mean_sd_sem([row["encoding_accuracy"] for row in subset])[0],
                "sd_encoding_accuracy": mean_sd_sem([row["encoding_accuracy"] for row in subset])[1],
                "mean_foil_old_rate": mean_sd_sem([row["foil_old_rate"] for row in subset])[0],
                "mean_foil_similar_rate": mean_sd_sem([row["foil_similar_rate"] for row in subset])[0],
            }
        )
        for boundary in BOUNDARY_LABELS:
            descriptives.append(
                {
                    "condition": condition,
                    "condition_label": CONDITIONS[condition]["label"],
                    "n_participants": len(subset),
                    "metric": f"REC_{boundary}",
                    "mean": mean_sd_sem([row[f"REC_{boundary}"] for row in subset])[0],
                    "sd": mean_sd_sem([row[f"REC_{boundary}"] for row in subset])[1],
                    "sem": mean_sd_sem([row[f"REC_{boundary}"] for row in subset])[2],
                }
            )
            descriptives.append(
                {
                    "condition": condition,
                    "condition_label": CONDITIONS[condition]["label"],
                    "n_participants": len(subset),
                    "metric": f"LDI_{boundary}",
                    "mean": mean_sd_sem([row[f"LDI_{boundary}"] for row in subset])[0],
                    "sd": mean_sd_sem([row[f"LDI_{boundary}"] for row in subset])[1],
                    "sem": mean_sd_sem([row[f"LDI_{boundary}"] for row in subset])[2],
                }
            )
            descriptives.append(
                {
                    "condition": condition,
                    "condition_label": CONDITIONS[condition]["label"],
                    "n_participants": len(subset),
                    "metric": f"encoding_rt_{boundary}",
                    "mean": mean_sd_sem([row[f"encoding_rt_{boundary}"] for row in subset])[0],
                    "sd": mean_sd_sem([row[f"encoding_rt_{boundary}"] for row in subset])[1],
                    "sem": mean_sd_sem([row[f"encoding_rt_{boundary}"] for row in subset])[2],
                }
            )

    tests_out: list[dict[str, object]] = []
    for condition in CONDITIONS:
        subset = [row for row in participant_rows if row["condition"] == condition]
        for metric_prefix in ["REC", "LDI", "encoding_rt", "target_old_rate", "lure_similar_rate"]:
            comparisons = [("pre", "mid"), ("post", "mid"), ("pre", "post")]
            for a, b in comparisons:
                stat, pvalue, dz = paired_ttest(
                    [row[f"{metric_prefix}_{a}"] for row in subset],
                    [row[f"{metric_prefix}_{b}"] for row in subset],
                )
                tests_out.append(
                    {
                        "condition": condition,
                        "condition_label": CONDITIONS[condition]["label"],
                        "metric": metric_prefix,
                        "comparison": f"{a} vs {b}",
                        "n": len(subset),
                        "t": stat,
                        "p": pvalue,
                        "cohens_dz": dz,
                    }
                )

    write_csv(
        OUTDIR / "session_resolution.csv",
        session_rows,
        ["condition", "participant_id", "attempt_index", "selected", "note", "task_file", "test_file"],
    )
    write_csv(
        OUTDIR / "exclusions.csv",
        exclusions,
        ["condition", "participant_id", "reason", "task_files", "test_files"],
    )
    write_csv(
        OUTDIR / "participant_level_summary.csv",
        participant_rows,
        list(participant_rows[0].keys()),
    )
    write_csv(
        OUTDIR / "descriptive_summary.csv",
        descriptives,
        sorted({key for row in descriptives for key in row.keys()}),
    )
    write_csv(
        OUTDIR / "inferential_tests.csv",
        tests_out,
        ["condition", "condition_label", "metric", "comparison", "n", "t", "p", "cohens_dz"],
    )
    write_csv(
        OUTDIR / "task_trials.csv",
        task_trial_rows,
        list(task_trial_rows[0].keys()),
    )
    write_csv(
        OUTDIR / "test_trials.csv",
        test_trial_rows,
        list(test_trial_rows[0].keys()),
    )

    plot_metric_by_boundary(participant_rows, "REC", "Recognition memory index (REC)", "rec_by_boundary.png")
    plot_metric_by_boundary(participant_rows, "LDI", "Lure discrimination index (LDI)", "ldi_by_boundary.png")
    plot_metric_by_boundary(participant_rows, "encoding_rt", "Encoding RT (s)", "encoding_rt_by_boundary.png")
    plot_lure_bins(participant_rows, "lure_bins.png")

    counts = {
        condition: len([row for row in participant_rows if row["condition"] == condition])
        for condition in CONDITIONS
    }
    with open(OUTDIR / "analysis_notes.txt", "w", encoding="utf-8") as handle:
        handle.write("Participant counts retained after session resolution:\n")
        for condition, count in counts.items():
            handle.write(f"- {condition}: {count}\n")
        handle.write("\nBoundary coding rule: within each 7-item event, position 1 = post, 4 = mid, 7 = pre.\n")


if __name__ == "__main__":
    main()
