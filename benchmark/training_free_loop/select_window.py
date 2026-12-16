"""Select a non-source block near the middle of a V4.1 checkpoint."""

import json
import sys
from pathlib import Path


def select_window(raw, width=2):
    config = {**raw, **raw.get("text_config", {})}
    ratios = config["compress_ratios"]
    n = config["num_hidden_layers"]
    blocked = {config.get("candidate_source_layer_id", -1)}
    for key in ("kv_source_layer_ids", "index_source_layer_ids", "engram_layer_ids"):
        blocked.update(config.get(key, []))
    if len(ratios) < n or width < 1:
        raise ValueError("Invalid compression table or window width")
    candidates = [
        i
        for i in range(n - width + 1)
        if all(j not in blocked and ratios[j] in (0, 1, 2) for j in range(i, i + width))
    ]
    if not candidates:
        raise ValueError(f"No eligible window of width {width}. Try WINDOW_WIDTH=1")
    start = min(candidates, key=lambda i: abs(2 * i + width - n))
    return start, start + width


def model_config(model):
    path = Path(model) / "config.json"
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(model, "config.json"))
    return json.loads(path.read_text())


if __name__ == "__main__":
    start, end = select_window(model_config(sys.argv[1]), int(sys.argv[2]))
    print(
        json.dumps(
            dict(
                start=start,
                end=end,
                experimental_mhc=True,
                k=2,
                anchor_beta=0,
                mode="block",
                cache_strategy="last_iteration",
            )
        )
    )
