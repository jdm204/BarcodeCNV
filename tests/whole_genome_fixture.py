"""Build the old numerical workflow's result for its low-level regression tests.

This is not a supported public pipeline: the staged API is tested separately.
"""

from types import SimpleNamespace

from barcodecnv.clone_calling import default_clone_method
from barcodecnv.depth_controls import DepthOptions
from barcodecnv.evidence import PreparedEvidence, prepared_from_bundle
from barcodecnv.fitting import FitOptions
from barcodecnv.model import HaplotypeCNModel1
from barcodecnv.results import CountsResult, DualResult
from barcodecnv.signal import barcode_signal_test
from barcodecnv.total_cn import TotalCNModel3States
from barcodecnv.workflow import run_pbpc


def WholeGenomeOptions(**kwargs):
    defaults = dict(
        bootstraps=20,
        draws=16,
        seed=42,
        permutations=19,
        skip_signal=False,
        hf_refinement=None,
        cn_refinement=True,
        clone_method=None,
        grouping_bootstraps=None,
        min_membership_stability=0.9,
        grouping_workers=1,
        depth_outlier_probability=0.05,
        barcode_phase="joint",
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def whole_genome_result(input, *, model=None, options=None, out=None):
    prepared = (
        input if isinstance(input, PreparedEvidence) else prepared_from_bundle(input)
    )
    o = options or WholeGenomeOptions()
    kind = prepared.kind
    model = model or (
        TotalCNModel3States() if kind == "counts" else HaplotypeCNModel1()
    )
    method = o.clone_method or default_clone_method(kind)
    hf = (kind == "dual") if o.hf_refinement is None else o.hf_refinement
    repetitions = (
        o.grouping_bootstraps
        if o.grouping_bootstraps is not None
        else (
            64
            if method in ("self_expression", "self_expression_correlation") and not hf
            else 0
        )
    )
    values = run_pbpc(
        prepared.bundle,
        model=model,
        replicates=o.bootstraps,
        draws=o.draws,
        seed=o.seed,
        cn_refinement=o.cn_refinement,
        clone_method=method,
        hf_refinement=hf,
        grouping_bootstraps=repetitions,
        min_membership_stability=o.min_membership_stability,
        grouping_workers=o.grouping_workers,
        options=FitOptions(barcode_phase=o.barcode_phase),
        depth_options=DepthOptions(o.depth_outlier_probability),
    )
    if kind == "counts":
        for key in (
            "phase_groups",
            "pre_hf_groups",
            "hf_features",
            "hf_audit",
            "hf_stability",
            "hf_status",
        ):
            values.pop(key)
    cls = CountsResult if kind == "counts" else DualResult
    result = cls(
        **values,
        prepared=prepared,
        reference_fit=prepared.reference_fit,
        metadata={"options": vars(o)},
        signal=None
        if o.skip_signal
        else barcode_signal_test(prepared.bundle, permutations=o.permutations),
    )
    if out is not None:
        result.save(out)
    return result
