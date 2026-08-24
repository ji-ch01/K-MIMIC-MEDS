#!/usr/bin/env python
"""Driver for `meds-torch-eval`, patched for the PyTorch >=2.6 weights_only
checkpoint-loading blocker.

meds_torch.eval.evaluate() loads the checkpoint with a bare
`torch.load(cfg.ckpt_path, map_location="cpu")` (no `weights_only=False`),
so on PyTorch >=2.6 it raises `_pickle.UnpicklingError: Weights only load
failed` trying to unpickle the omegaconf.DictConfig stored in the Lightning
checkpoint's hyperparameters. This is a different code path than Lightning's
own `Trainer.fit/.test(ckpt_path=...)` loading (routed through
lightning/fabric/utilities/cloud_io.py), so the cloud_io.py patch used for
the within-dataset runs does not cover this one. Rather than enumerate every
omegaconf/lightning type that needs allow-listing, this monkeypatches
torch.load to default weights_only=False process-wide — safe here since the
only checkpoint ever loaded is one this project produced itself.

Usage: identical to meds-torch-eval, e.g.
    python experiments/lane_a/run_zeroshot_eval.py \\
        --config-dir experiments/lane_a/configs \\
        --config-name mimic_to_kmimic_zeroshot \\
        'hydra.searchpath=[pkg://meds_torch.configs]' \\
        ckpt_path=experiments/lane_a/results/mimic_shared/<timestamp>/checkpoints/epoch_XXX.ckpt
"""

import functools

import torch

_orig_load = torch.load


@functools.wraps(_orig_load)
def _load_trusted(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_load(*args, **kwargs)


torch.load = _load_trusted

from meds_torch.eval import main  # noqa: E402  (import after the monkeypatch above)

if __name__ == "__main__":
    main()
