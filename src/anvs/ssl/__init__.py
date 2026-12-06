"""Self-supervised (masked-image) pretraining of the TandemNet body and initialisation from its weights.

Modules:

* :mod:`anvs.ssl.manifest` -- the pretraining manifest (every included cached series; subject-level exclusion of all test
  subjects) and its sha256. ``python -m anvs.ssl.manifest --out <json>`` builds it on the CPU.
* :mod:`anvs.ssl.dataset` -- unlabelled slab dataset (composition with :class:`anvs.data.datasets.VSDataset`): task (a)
  single-series slabs, task (b) cross-sequence pairs, a validity map (FOV inside the head) per slab, the fixed 2 % val
  hold-out.
* :mod:`anvs.ssl.masking` -- tube masks (32x32 blocks shared by every slice) + whole-slice masks.
* :mod:`anvs.ssl.pretrain` -- the pretraining wrapper model (TandemNet body + 1x1x1 recon head + per-family mask value)
  and the loop with the ``anvs.train`` run contract; entered through ``anvs.train`` when ``train.task == 'mim'``.
* :mod:`anvs.ssl.init_from` -- ``train.init_from`` key mapping (pretrained EMA weights -> a TandemNet segmentation model).
"""
