"""Private task workspaces. Only the outer live_stage publishes scientific results."""

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

from pingstore.core import PingstoreError, SourceRun, StageRun


class Payload(SourceRun):
    """Task payload backed by a verified stage or a private working directory."""

    def check_unchanged(self):
        # The owner validates the complete stage at the transaction boundary.
        if not self.export.is_dir():
            raise PingstoreError(f"Missing payload {self.run_id}")


_active = ContextVar("exp180_workspace")


@contextmanager
def working_set(directory, records):
    token = _active.set((Path(directory).resolve(), records))
    try:
        yield
    finally:
        _active.reset(token)


def resolve(root, identity, *, experiment=None, stage=None, reference=None):
    """Only allow previously registered task inputs and explicit source pins."""
    _, records = _active.get()
    if identity not in records:
        raise PingstoreError(f"Undeclared task input {identity}")
    source = records[identity]
    if (
        (experiment and source.record["experiment"] != experiment)
        or (stage and source.record["stage"] != stage)
        or (reference and source.reference != reference)
    ):
        raise PingstoreError(f"Inconsistent task input {identity}")
    return source


@contextmanager
def component(
    repo,
    experiment,
    stage,
    *,
    inputs,
    configuration=None,
    operation=None,
    run_id=None,
    **options,
):
    scratch, records = _active.get()
    identity = run_id or f"{experiment}-{uuid4().hex}-{stage}"
    folder = Path(mkdtemp(dir=scratch))
    (folder / "export").mkdir()
    details = dict(
        run_id=identity,
        experiment=experiment,
        stage=stage,
        inputs={key: value.reference for key, value in inputs.items()},
        execution=dict(configuration=configuration, operation=operation),
    )
    output = StageRun(folder, details)
    yield output
    record = dict(
        id=identity,
        experiment=experiment,
        stage=stage,
        depends_on=[value.run_id for value in inputs.values()],
    )
    records[identity] = Payload(folder, record, details)
