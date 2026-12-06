"""TANDEM model package (two-source TANDEM and the K-family ACORN-K network).

Importing this package registers the ``'tandem'`` model in :mod:`anvs.models.registry`
(``build_model({'name': 'tandem', 'params': {...}})``). The TANDEM loss lives in :mod:`anvs.losses_tandem` and registers
``'tandem'`` in :mod:`anvs.losses`.

Modules: ``encoder`` (2.5D native-grid encoder), ``wsa`` (world-space alignment geometry, warps, fusion, learned delta),
``sas`` (spacing-aware slice state-space module + attention / conv3d / gated-CNN variants), ``heads`` (decoder, rater,
occupancy, SSN, side FiLM), ``tandem`` (the network and its config), ``tandem_k`` / ``wsa_k`` / ``heads_k`` (the K-family
network of ACORN-K), ``evidential`` / ``evidential_k`` (optional evidential heads), ``vjepa_prior`` (optional V-JEPA prior).
"""
from .tandem import TandemConfig, TandemNet, build_tandem, count_parameters, seq_family  # noqa: F401  (registers 'tandem')
from .heads import ssn_sample  # noqa: F401
from .wsa import theta_from_voxel_map, warp, warp_volume  # noqa: F401

__all__ = ["TandemConfig", "TandemNet", "build_tandem", "count_parameters", "seq_family", "ssn_sample",
           "theta_from_voxel_map", "warp", "warp_volume"]
