import subprocess
from datetime import datetime, timezone


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def capture_code(repo, directory=None):
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=repo, text=True, timeout=30
        ).strip()

    return {
        "git_commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "code_dirty": bool(
            git(
                "status",
                "--porcelain",
                "--",
                "experiments",
                "libraries",
                "pyproject.toml",
                "uv.lock",
            )
        ),
    }
