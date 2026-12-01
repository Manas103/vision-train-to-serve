"""Training results across seeds, from the SUMMARY lines of the logs in docs/training/.

    python -m scripts.summarize_training > docs/training/summary.txt
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vtts.stats import mean_ci  # noqa: E402


def load(pattern):
    out = []
    for p in sorted(Path("docs/training").glob(pattern)):
        for line in p.read_text().splitlines():
            if line.startswith("SUMMARY "):
                out.append(json.loads(line[8:]))
    return out


def main():
    groups = {
        "PyTorch, from scratch, 60 epochs": (load("torch_scratch_s*.txt"), "test_acc_fp32"),
        "PyTorch, ImageNet weights, 15 epochs": (load("torch_pretrained_s*.txt"), "test_acc_fp32"),
        "Keras, from scratch, 60 epochs": (load("keras_scratch_s*.txt"), "test_acc"),
    }
    print("# Test accuracy on the 3,625-image split (fp32 evaluation), mean over seeds, 95% t interval")
    print("# images/s and seconds are timings from training runs on a shared GPU (other jobs running)")
    for name, (rows, key) in groups.items():
        if not rows:
            continue
        acc = [r[key] for r in rows]
        m, h = mean_ci(acc)
        print(f"{name}: seeds {[r['seed'] for r in rows]}  accuracy {m * 100:.2f} +/- {h * 100:.2f}%  "
              f"(per seed: {', '.join(f'{a * 100:.2f}' for a in acc)})  "
              f"median training images/s {np.median([r['steady_images_per_s'] for r in rows]):.0f}  "
              f"mean training time {np.mean([r['train_seconds'] for r in rows]):.0f} s")
    t, k = groups["PyTorch, from scratch, 60 epochs"][0], groups["Keras, from scratch, 60 epochs"][0]
    if t and k:
        from scipy import stats
        a, b = [r["test_acc_fp32"] for r in t], [r["test_acc"] for r in k]
        print(f"Keras minus PyTorch, from scratch: {100 * (np.mean(b) - np.mean(a)):+.2f} points "
              f"(Welch t-test p={stats.ttest_ind(b, a, equal_var=False).pvalue:.2g}, {len(b)} vs {len(a)} seeds)")


if __name__ == "__main__":
    main()
