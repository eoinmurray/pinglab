"""The five report figures, their task graph and immutable scientific sources."""

from dataclasses import dataclass
from importlib import import_module

SLUG = "exp180"
TRAINING = tuple(f"exp022-r171{n:03}-compute" for n in range(47, 53))
BANK = "exp022-r038-compute"
SOURCES = {
    "exp022": ("exp022-r001-compute", "exp022-r037-compute", BANK, *TRAINING),
    "exp054": ("exp054-r015-compute", "exp054-r016-analyse"),
    "exp117": ("exp117-r023-compute", "exp117-r024-analyse"),
}


@dataclass(frozen=True)
class Task:
    protocol: str
    bank: int
    figures: tuple[int, ...]
    seconds: float | None
    needs: tuple[str, ...] = ()

    @property
    def pins(self):
        extra = TRAINING if self.protocol in ("exp171", "exp174") else ()
        return (SOURCES["exp022"][self.bank], *extra)


# Archival wall times in seconds, excluding packaging and TR-08 training.
TASKS = dict(
    baseline=Task("exp025", 2, (1, 3), 4309),
    insertion_deletion=Task("exp037", 2, (4,), 2794),
    loop_strength=Task("exp038", 2, (4,), 2450),
    frequency=Task("exp041", 0, (2,), 4),
    replay_jitter=Task("exp042", 0, (4,), 48),
    timestep=Task("exp044", 1, (3,), 145),
    participation=Task("exp046", 0, (2,), 26, ("frequency",)),
    recurrent_learning=Task("exp049", 0, (4,), 8),
    streams=Task("exp082", 0, (5,), 84),
    decay=Task("exp123", 0, (2, 3), 4599),
    artificial=Task("exp171", 2, (1, 3), 955, ("baseline",)),
    pool_size=Task("exp173", 2, (3,), 174),
    decision_budget=Task("exp174", 2, (3,), 272, ("artificial",)),
)


def adapter(name, phase):
    if name not in TASKS or phase not in ("analyse", "compute", "recipe"):
        raise ValueError("Unknown task or phase")
    return import_module(f"experiments.exp180.code.custom.{name}.{phase}")


def configuration():
    return dict(
        schema="exp180.recipe/v20",
        sources={k: list(v) for k, v in SOURCES.items()},
        tasks={
            k: dict(pins=list(v.pins), needs=list(v.needs), figures=list(v.figures))
            for k, v in TASKS.items()
        },
        tau_grid_ms=[4.5, 6.0, 9.0, 12.0, 18.0, 27.0],
    )


def affected(requested):
    chosen = set(requested)
    if not chosen or chosen - TASKS.keys():
        raise ValueError("Select known tasks")
    for key, task in TASKS.items():
        if chosen.intersection(task.needs):
            chosen.add(key)
    return [k for k in TASKS if k in chosen]


# SHA-256 over the original input inventory (historical provenance).
FINGERPRINTS = {
    "exp022-r001-compute": "afc8ba7e47803c915b187da10b168f994ff094bd0dc2deb2f2b155e4314d8f41",
    "exp022-r037-compute": "011820b1ca8c713125c862c91540b6a4097537b00433eb8f76a81e1c572bf389",
    "exp022-r038-compute": "21e87fdbd9312886941f97958806a119563b984f4b8abbc0efd097e2772746ce",
    "exp022-r171047-compute": "cea6e55ae8ca744624b5f9f64a021750368cf685e47d2c9f552be8791f3dc1fb",
    "exp022-r171048-compute": "cc98fdc40431a456f8d5fae1bee78ce4e6446f4fbab3cb871a8162c142ec4319",
    "exp022-r171049-compute": "576988e7ffe96e9881e010675a980e5f3c2b92e3c19618ac2a89b54054dc90b3",
    "exp022-r171050-compute": "c4a2def3de86d8d4ec628a493d8cb07fb92ca5664fa680a978ae68f429a8f05e",
    "exp022-r171051-compute": "07b08a219caa13e1d6d5d36ec8d28aea16f3832a98df057538d6e5ffcbfedb3b",
    "exp022-r171052-compute": "1df700cee3fc770f0fa42a7a602275f32d0db6fc125f685df9b78da4ca38de70",
    "exp054-r015-compute": "5be9c7c232af270fe7a4863bf1f02a447da590fbd45d511e99e99789eb1e78d4",
    "exp054-r016-analyse": "be07f2c06acc177b433616aa44478fa49989521aaffae4261b1972046bee1564",
    "exp117-r023-compute": "6f30c7d12d8a6fcd2b74d42d1141e1fb91a2babb565f4fb3df2d32223f493b79",
    "exp117-r024-analyse": "df476741b59a319d405df4241073146cc9c4d419a9a8e1fa60e606ef32ecdf98",
}
