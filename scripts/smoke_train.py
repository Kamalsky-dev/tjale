"""Train D5 briefly on synthetic series and check that it learns.

    python scripts/smoke_train.py [--require-gpu]

Needs no EGMS data. Uses the GPU if PyTorch sees one; ``--require-gpu`` fails without it.
"""

import sys
import time
from datetime import date, timedelta

import numpy as np
import torch

from tjale import detect as dt
from tjale.dl import d5


def synthetic(n: int = 1000, seed: int = 0) -> d5.SeriesSet:
    rng = np.random.default_rng(seed)
    dates = [date(2020, 1, 5) + timedelta(days=12 * i) for i in range(180)]
    st = dt.SegTrack("explorer_A1-x", [f"s{i}" for i in range(n)], rng.uniform(0, 30000, n),
                     rng.uniform(0, 30000, n), dates, dt.draw_t0(dates, n, rng))
    st.R["B1"] = rng.normal(0, 1.2, (n, len(dates)))
    return d5.series_set([st])


def main() -> None:
    device = d5.device_name()
    name = torch.cuda.get_device_name(0) if device == "cuda" else "no GPU"
    print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}, running on "
          f"{device} ({name})")
    if torch.version.cuda is None:
        sys.exit("this PyTorch build has no CUDA support")
    if "--require-gpu" in sys.argv and device != "cuda":
        sys.exit("no GPU visible")
    s = synthetic()
    start = time.time()
    _, loss = d5.train_model(s, np.arange(len(s)), d5.TrainConfig(epochs=10), seed=0,
                             device=device)
    print(f"10 epochs on {len(s)} series in {time.time() - start:.1f} s, "
          f"loss {loss[0]:.3f} -> {loss[-1]:.3f}")
    if not loss[-1] < 0.9 * loss[0]:
        sys.exit("the loss did not fall")
    print("ok")


if __name__ == "__main__":
    main()
