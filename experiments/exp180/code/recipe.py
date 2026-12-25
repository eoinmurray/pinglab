"""The five report figures, their task graph and immutable scientific sources."""

from dataclasses import dataclass
from importlib import import_module

SLUG = "exp180"
TRAINING = tuple(f"exp022-r171{n:03}-compute" for n in range(47, 53))
BANK = "exp022-r038-compute"
SOURCES = {
    "exp022": ("exp022-r001-compute", "exp022-r037-compute", BANK, *TRAINING),
}


@dataclass(frozen=True)
class Task:
    protocol: str
    bank: int | None
    figures: tuple[int, ...]
    seconds: float | None
    needs: tuple[str, ...] = ()

    def source_pins(self, banks, training):
        if self.bank is None:
            return ()
        extra = training if self.protocol in ("exp171", "exp174") else ()
        return (banks[self.bank], *extra)

    @property
    def pins(self):
        return self.source_pins(SOURCES["exp022"], TRAINING)


# Archival wall times in seconds, excluding packaging and TR-02 fine-tuning.
TASKS = dict(
    coupling=Task("exp054", None, (2,), 457),
    mean_field=Task("exp117", None, (2,), 30),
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


def configuration(*, live_bank=None, students=(), legacy=True):
    """Keep v21 archival pins or bind all bank roles to one verified v9 bank."""
    if live_bank is None:
        if students:
            raise ValueError("Student records require their parent bank")
        banks, students = SOURCES["exp022"][:3], TRAINING
        inputs = SOURCES["exp022"]
    else:
        if legacy or len(students) != 6 or len(set(students)) != 6:
            raise ValueError("Live input requires six distinct nested students")
        banks = (live_bank,) * 3
        inputs = (live_bank, *students)
    return dict(
        schema="exp180.recipe/v21" if legacy else "exp180.recipe/v22",
        **(
            {}
            if legacy
            else dict(
                source_mode="archive" if live_bank is None else "live",
                precision="highest",
            )
        ),
        sources={"exp022": list(inputs)},
        tasks={
            k: dict(
                pins=list(v.source_pins(banks, students)),
                needs=list(v.needs),
                figures=list(v.figures),
            )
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
}
