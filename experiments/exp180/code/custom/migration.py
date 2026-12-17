"""One-way mapping of archived recordings onto the internal task contracts."""

from copy import deepcopy

from pingstore.library import PingstoreError, load_json, source_run
from pingstore.live import fingerprint

from experiments.exp180.code import dataset, recipe
from experiments.exp180.code.custom.context import Payload

ARCHIVES = dict(
    baseline=("025-r015", "025-r20261214165800404735895233"),
    insertion_deletion=("037-r021",),
    loop_strength=("038-r012", "038-r20261215080211864480445987"),
    frequency=("041-r001",),
    replay_jitter=("042-r007",),
    timestep=("044-r010",),
    participation=("046-r001",),
    recurrent_learning=("049-r022",),
    streams=("082-r031",),
    decay=("123-r068",),
    artificial=("171-r20261215154634883212413978", "022-r171057"),
    pool_size=("173-r025",),
    decision_budget=("174-r014",),
)


def read(name, *, verify=True):
    for suffix in ARCHIVES[name]:
        identity = f"exp{suffix}-compute"
        source = source_run(
            dataset.ROOT, identity, experiment=identity[:6], stage="compute"
        )
        if verify and fingerprint(source.directory) != HASHES[identity]:
            raise PingstoreError(
                f"Missing or modified historical evidence: {identity} for {name}, figures {recipe.TASKS[name].figures}"
            )
        details = deepcopy(source.details)
        record = deepcopy(source.record)
        if name in ("insertion_deletion", "loop_strength") and suffix in (
            "037-r021",
            "038-r012",
        ):
            details["execution"]["configuration"] = load_json(
                source.file("evidence.json")
            )["recipe"]
        if name == "recurrent_learning":
            details["inputs"] = {"bank": details["inputs"]["bank"]}
        yield Payload(source.directory, record, details)


HASHES = {
    "exp025-r015-compute": "63f071d641a53bd3a2a5e52ad4b36aba2f868dbb9a5cb89c3a71f11225e4e1b5",
    "exp025-r20261214165800404735895233-compute": "0c84b51804f4a8684d03018d36653d7b1ecf0d1421c690a671ae132bd9d32440",
    "exp037-r021-compute": "5e5173e063dfd3910c70c6906283fc1292398b92925998fe78071fa1a7069620",
    "exp038-r012-compute": "1c3c3e1ed3ce5760e3fc8e67f51972bed83b73c6a63ab936565b50dd56be99b3",
    "exp038-r20261215080211864480445987-compute": "9ed268a6f6be4d62f240bca5faaedae473982064744ccd446192a794fca58b9d",
    "exp041-r001-compute": "920a7c19ec45ca9090a94d418f21208506effd8725399c7d67a3a71c634047a9",
    "exp042-r007-compute": "7768fc545a07e5c2f0f5f1649e3173ea94f73fca28ba8a123e2057feaf3d9c7a",
    "exp044-r010-compute": "b8f523468a05e8c79e8441d4ef0cc8c371d6627f7f1a1a4ac244e144452505eb",
    "exp046-r001-compute": "ed50e3b791837380778c4ac08bae00f405234bf669213e8701c71b659ac9a3c9",
    "exp049-r022-compute": "bcdd09ca05fa609c5d85ec2cb6fcaac833220b5629ababac1cb86b33be5709b5",
    "exp082-r031-compute": "f6e189dcf18801f946d249e0e54f5f07a8490e8d0655f14b51209947e0af0b40",
    "exp123-r068-compute": "09569a8df99dd22b1953600bfbf2b4ac24a2d67bf709c0c7190dc013e2106536",
    "exp171-r20261215154634883212413978-compute": "4e96f906dc5d87e3bf3a274e71fe3e806a3ff3e0fa5646fa90144f2a61a70e11",
    "exp022-r171057-compute": "e9178612dac102d6abc29db3673e4154396e942bbde770f32c02b1e8fa7fbb7d",
    "exp173-r025-compute": "fb71dc58af032abf1d8e8789e0ede40c1f4860d8abf20775e321c78fbf8b60cb",
    "exp174-r014-compute": "47e8f6889366005871bb8ef35d832c5478618ea171db4b68d764245179263ded",
}
