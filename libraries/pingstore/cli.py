"""A small CLI over the same Store API used by Python."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from .core import EXPERIMENT_RE, Store, discover_runs, load_json
from .live import backup_workspace, migrate_live, recover_workspace, snapshot
from .remote import DEFAULT_DESTINATION, Remote


def parser():
    result = argparse.ArgumentParser(prog="pingstore")
    result.add_argument("--root", type=Path, default=Path("experiments"))
    commands = result.add_subparsers(dest="command", required=True)
    archive = commands.add_parser("archive", help="freeze the current live workspace")
    archive.add_argument("experiment")
    archive.add_argument("name")
    migrate_live_parser = commands.add_parser(
        "migrate-live",
        help="copy a numbered compute/analysis pair into an empty workspace",
    )
    migrate_live_parser.add_argument("experiment")
    migrate_live_parser.add_argument("group")
    recover = commands.add_parser(
        "recover", help="recover live or a named archive from backup"
    )
    recover.add_argument("experiment")
    recover.add_argument("--archive")
    recover.add_argument("--destination", default=DEFAULT_DESTINATION)
    insert = commands.add_parser("insert", help="insert a completed directory")
    insert.add_argument("directory", type=Path)
    insert.add_argument("--record", type=Path, help="run.json metadata to use")
    get = commands.add_parser("get", help="read one run's metadata")
    get.add_argument("id")
    listing = commands.add_parser(
        "list", help="list run metadata without reading payloads"
    )
    listing.add_argument("--experiment")
    listing.add_argument("--stage")
    commands.add_parser(
        "reindex", help="rebuild local size statistics without hashing payloads"
    )
    for name in ("backup", "restore", "delete"):
        command = commands.add_parser(name)
        command.add_argument("ids", nargs="*" if name == "backup" else "+")
        command.add_argument("--destination", default=DEFAULT_DESTINATION)
        if name == "delete":
            command.add_argument("--storage", choices=("local", "r2"), default="local")
            command.add_argument(
                "--yes",
                action="store_true",
                help="confirm explicit targets, including dependant warnings",
            )
            command.add_argument("--dry-run", action="store_true")
    discover = commands.add_parser("discover", help="Legacy presentation discovery")
    discover.add_argument("--source", type=Path)
    migrate = commands.add_parser(
        "migrate", help="copy old records to a separate simple store"
    )
    migrate.add_argument("source", type=Path, help="existing experiments directory")
    migrate.add_argument(
        "--apply", action="store_true", help="otherwise show the migration plan"
    )
    grouped = commands.add_parser(
        "group-runs", help="migrate one experiment to numbered run folders"
    )
    grouped.add_argument("experiment")
    grouped.add_argument(
        "--apply", action="store_true", help="otherwise show the mapping"
    )
    return result


def workspace_command(args, store):
    if args.command == "archive":
        return snapshot(store.root, args.experiment, args.name)
    if args.command == "migrate-live":
        return migrate_live(store.root, args.experiment, args.group)
    if args.command == "recover":
        return recover_workspace(
            store.root, args.experiment, args.destination, args.archive
        )
    if (
        args.command == "backup"
        and len(args.ids) == 1
        and EXPERIMENT_RE.fullmatch(args.ids[0])
    ):
        return backup_workspace(store.root, args.ids[0], args.destination)
    if (
        args.command == "restore"
        and len(args.ids) == 2
        and EXPERIMENT_RE.fullmatch(args.ids[0])
    ):
        return snapshot(store.root, *args.ids, restore=True)
    if args.command == "backup":
        if not args.ids and any(store.root.glob("exp[0-9][0-9][0-9]/data/live")):
            print(
                "Legacy backup only. Use pingstore backup expXXX for each live workspace.",
                file=sys.stderr,
            )
        return store.backup(args.destination, args.ids or None)
    return None


def main(argv=None):
    args = parser().parse_args(argv)
    started = time.perf_counter()
    store = Store(args.root)
    try:
        result = workspace_command(args, store)
        if result is not None:
            print(json.dumps(result, indent=2))
            return 0
        if args.command == "insert":
            result = store.insert(
                args.directory, record=load_json(args.record) if args.record else None
            ).record
        elif args.command == "get":
            result = store.get(args.id).record
        elif args.command == "list":
            result = store.list(experiment=args.experiment, stage=args.stage)
        elif args.command == "reindex":
            result = store.reindex()
        elif args.command == "restore":
            result = store.restore(args.destination, args.ids)
        elif args.command == "discover":
            result = discover_runs(args.source or store.root)
        elif args.command == "migrate":
            from .migration import migrate

            result = migrate(args.source, store.root, apply=args.apply)
        elif args.command == "group-runs":
            from .grouped import migrate_grouped

            result = migrate_grouped(store.root, args.experiment, apply=args.apply)
        else:
            remote = Remote(args.destination) if args.storage == "r2" else None
            deps = store.dependants(args.ids)
            if remote:
                index = remote.index()
                deps.update(
                    {
                        i: r["record"]["depends_on"]
                        for i, r in index["runs"].items()
                        if i not in args.ids
                        and set(args.ids).intersection(r["record"]["depends_on"])
                    }
                )
            plan = {"delete": args.ids, "storage": args.storage, "dependants": deps}
            print(json.dumps(plan, indent=2), file=sys.stderr)
            if args.dry_run:
                result = plan
            else:
                if (
                    not args.yes
                    and input(
                        "Delete these runs, including any dependency breakage? [y/N] "
                    ).lower()
                    != "y"
                ):
                    return 1
                result = (
                    remote.delete(store, args.ids, allow_dependants=True)
                    if remote
                    else store.delete(args.ids, allow_dependants=True)
                )
        print(json.dumps(result, indent=2))
        return 0
    except (OSError, ValueError, EOFError, subprocess.CalledProcessError) as error:
        print(f"pingstore: {error}", file=sys.stderr)
        return 1
    finally:
        print(f"Elapsed: {time.perf_counter() - started:.3f}s", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
