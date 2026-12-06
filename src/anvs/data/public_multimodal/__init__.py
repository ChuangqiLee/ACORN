"""Public multi-source MRI datasets for the any-subset fusion experiments.

Dataset:

* ``brats2024_gli`` -- BraTS 2024 adult glioma post-treatment (Synapse syn53708249), K = 4 families t1n, t1c, t2w, t2f,
  co-registered 1 mm grids; label 1 NETC, 2 SNFH, 3 ET, 4 RC.

Modules
    ``specs``      dataset layouts, family names, label conventions, case discovery
    ``dataset``    ``PublicMultiSourceDataset``: per-case native-grid sources + label + subset mask
    ``subsets``    non-empty subset enumeration, target volumes (ET/TC/WT)
    ``geometry``   resampling helper (resampled early-fusion baselines only) and the grid-degradation helper
    ``cache``      K-family working cache (reorientation, working spacing, crop, z-score; build_cache.py)
    ``registration`` label-free rigid FLAIR -> DWI registration
    ``protocols``  evaluation grid protocols (coreg / thick5 / unaligned / c1; native / flair5), mismatch augmentation
    ``kfam_dataset`` ``KFamDataset`` (sample contract; imported explicitly, it needs torch)

Array conventions follow ``anvs.data``: arrays are ``[Z, H, W]`` = the NIfTI voxel
array transposed (``arr[k, j, i]``), and ``affine`` maps the voxel index ``(x = i, y = j, z = k, 1)`` to world mm (the
NIfTI affine, unchanged). No resampling or reorientation happens on load.
"""
from .specs import DATASETS, DatasetSpec, discover_cases, get_spec  # noqa: F401
from .subsets import enumerate_subsets, subset_name, target_volumes  # noqa: F401
from .dataset import PublicMultiSourceDataset  # noqa: F401
