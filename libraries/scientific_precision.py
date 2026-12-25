"""Numerical policy for the exp022 to exp180 reproduction."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.metadata import version

import torch

POLICY = "highest"
_observations = ContextVar("precision_observations", default=None)


def check_caller():
    if (
        os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"
        or os.getenv("NVIDIA_TF32_OVERRIDE") == "1"
        or torch.get_float32_matmul_precision() != POLICY
        or torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
        or any(torch.is_autocast_enabled(d) for d in ("cpu", "cuda", "mps"))
    ):
        raise RuntimeError("Reduced precision enabled outside the SNNLab executor")


@contextmanager
def highest():
    """Cover loss, backward and optimizer operations outside SNNLab's scope."""
    previous = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
    token = _observations.set([])
    try:
        torch.set_float32_matmul_precision(POLICY)
        torch.backends.cudnn.allow_tf32 = False
        check_caller()
        yield
    finally:
        _observations.reset(token)
        torch.backends.cudnn.allow_tf32 = previous[1]
        torch.set_float32_matmul_precision(previous[0])


def report():
    return dict(
        requested=POLICY,
        torch=str(torch.__version__),
        snnlab=version("snnlab"),
        observed=list(_observations.get() or ()),
    )


def verify(metrics, device, *, native=False):
    """Only accept executed observations, never a build-only performance report."""
    check_caller()
    device = torch.device(device)
    if native:
        perf = metrics.get("performance", {})
        resolved = perf.get("resolved", {})
        policy = perf.get("requested", {}).get("precision")
        if resolved.get("device", "").split(":")[0] != device.type:
            raise RuntimeError(f"SNNLab did not execute on {device}")
        record = resolved.get("precision", {})
        training = metrics.get("precision", {})
        # simulate reports the policy name, train also reports actual autocast.
        if isinstance(training, str):
            training = {"policy": training}
        if (
            not isinstance(training, dict)
            or training.get("policy", policy) != POLICY
            or training.get("autocast", "off") != "off"
        ):
            raise RuntimeError(f"Reduced native precision on {device}: {training}")
    else:
        record = metrics.get("precision", {})
        policy = record.get("policy")
    matmul = "highest" if device.type == "cuda" else "caller"
    if (policy, record.get("autocast"), record.get("matmul")) != (
        POLICY,
        "off",
        matmul,
    ):
        raise RuntimeError(f"Unverified SNNLab precision on {device}: {record}")
    observed = _observations.get()
    row = dict(device=str(device), policy=policy, autocast="off", matmul=matmul)
    if observed is not None and row not in observed:
        observed.append(row)


def forward(model, *args, **kwargs):
    check_caller()
    if model.precision != POLICY:
        raise RuntimeError("GraphExecutor requires highest precision")
    parameters = tuple(model.parameters())
    if not parameters or any(
        p.dtype not in (torch.float32, torch.float64) for p in parameters
    ):
        raise RuntimeError("Reduced-precision model parameters")
    result = model(*args, **kwargs)
    verify(result.metrics, parameters[0].device)
    return result


def native(operation, **kwargs):
    check_caller()
    if kwargs["performance"].precision != POLICY:
        raise RuntimeError("Native SNNLab execution requires highest precision")
    result = operation(**kwargs)
    verify(result.metrics, kwargs["device"], native=True)
    return result


def require_cuda_report(report):
    observations = report.get("observed")
    if (
        report.get("requested") != POLICY
        or not observations
        or any(
            row.get("device", "").split(":")[0] != "cuda"
            or row.get("policy") != POLICY
            or row.get("matmul") != POLICY
            or row.get("autocast") != "off"
            for row in observations
        )
    ):
        raise ValueError("Missing or reduced-precision CUDA execution evidence")
