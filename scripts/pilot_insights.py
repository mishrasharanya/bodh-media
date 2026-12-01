"""Compare quiet frames in the public speech demo before and after trimming."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from bodh.audio import HOP, WINDOW, load_audio

def rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def quiet_differences(features: list[dict], audio_root: Path, human: str, synthetic: str) -> dict:
    """Compare full recordings with frames between the first and last active frame."""
    paired = defaultdict(dict)
    for row in features:
        sound = load_audio(audio_root / row["path"]).mono
        frames = np.lib.stride_tricks.sliding_window_view(sound, WINDOW)[::HOP]
        quiet = np.mean(frames ** 2, axis=1) < 10 ** (-50 / 10)
        active = np.flatnonzero(~quiet)
        if not len(active):
            raise ValueError(f"No active frames in {row['asset_id']}")
        middle = quiet[active[0]:active[-1] + 1]
        paired[row["source_group"]][row["condition"]] = np.array([quiet.mean(), middle.mean()])
    diffs = 100 * np.stack([pair[human] - pair[synthetic] for pair in paired.values()])
    return {
        label: {
            "n_pairs": len(diffs),
            "median_human_minus_synthetic_pp": np.median(diffs[:, index]),
            "pairs_higher_for_human": int((diffs[:, index] > 0).sum()),
        }
        for index, label in enumerate(("whole_clip", "between_active_frames"))
    }


def run(out: Path) -> None:
    features = rows(Path("runs/speech-pilot/features.csv"))
    acoustic = quiet_differences(features, Path("data/behavioral-signals-demo"), "bonafide", "spoofed")
    out.mkdir(parents=True)
    report = {
        "quiet_frames": {"Behavioral Signals": acoustic},
        "quiet_definition": "25 ms frames with RMS below −50 dBFS and a 10 ms hop",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
