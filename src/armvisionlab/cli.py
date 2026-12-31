"""ARM-VisionLab: measure text-to-image diffusion on Arm CPUs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import config, hardware, report, runner


def _show(data: Any) -> None:
    print(json.dumps(data, indent=2))


def _select(records: list[report.Record], name: str) -> list[report.Record]:
    groups = report.group(r for r in records if r["config"]["name"] == name)
    if len(groups) != 1:
        cpus = sorted({g[0]["hardware"]["cpu"] for g in groups.values()})
        hint = f"; choose one of these with --cpu: {', '.join(cpus)}" if len(cpus) > 1 else ""
        raise report.ReportError(
            f"expected one group of runs named {name!r}, found {len(groups)}{hint}"
        )
    return next(iter(groups.values()))


def _read(args: argparse.Namespace) -> list[report.Record]:
    records = report.read(args.results)
    kept = [r for r in records if args.cpu in (None, r["hardware"]["cpu"])]
    if not kept:
        raise report.ReportError(f"no runs from a {args.cpu!r} in these files")
    return kept


def _load(path: Path, args: argparse.Namespace) -> config.Experiment:
    return config.override(config.load(path), args.set or [])


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="avl", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("hardware", help="describe this machine")
    p = sub.add_parser("ceilings", help="the most arithmetic and memory traffic this CPU can do")
    p.add_argument("--threads", type=int, nargs="+", required=True)
    p = sub.add_parser("validate", help="check config files without running them")
    p.add_argument("configs", nargs="+", type=Path)
    p = sub.add_parser("run", help="measure one or more configs, interleaved")
    p.add_argument("configs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/raw"))
    p.add_argument("--order-seed", type=int, default=0)
    p.add_argument("--threads", type=int, nargs="+", help="sweep these thread counts")
    p = sub.add_parser("count", help="arithmetic and data per operator; runs no model")
    p.add_argument("config", type=Path)
    p = sub.add_parser("profile", help="time per operator, from a separate profiled run")
    p.add_argument("config", type=Path)
    p = sub.add_parser("generate", help="make one image and save it")
    p.add_argument("config", type=Path)
    p.add_argument("--out", type=Path, required=True, help="a .png file; not committed")
    p.add_argument(
        "--nudge",
        type=float,
        default=0.0,
        help="scale the starting noise by 1 + this, as a control",
    )
    p = sub.add_parser("gallery", help="one image per prompt, to judge quality with")
    p.add_argument("config", type=Path)
    p.add_argument("--prompts", type=Path, required=True, help="a file with a number and a prompt")
    p.add_argument("--rows", required=True, help="rows of that file, such as 1-24")
    p.add_argument("--out", type=Path, required=True, help="a new folder; not committed")
    p.add_argument("--nudge", type=float, default=0.0, help="as in generate")
    p = sub.add_parser("score", help="judge the images of galleries made from the same prompts")
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--reference", nargs="+", required=True, help="measure distances to these")
    p.add_argument("--out", type=Path, required=True, help="a .jsonl file, one line per gallery")
    p.add_argument("--threads", type=int, required=True)
    p = sub.add_parser("error", help="single-call error of denoisers against a reference")
    p.add_argument("reference", type=Path)
    p.add_argument("candidates", nargs="+", type=Path)
    p.add_argument("--every", type=int, default=1, help="compare every n-th step")
    p = sub.add_parser("summarise", help="summarise result files")
    p.add_argument("results", nargs="+", type=Path)
    p = sub.add_parser("compare", help="speedup of one named config over another")
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--baseline", required=True)
    p.add_argument("--candidate", required=True)
    for name in ("summarise", "compare"):
        sub.choices[name].add_argument("--cpu", help='only runs from this CPU, "Neoverse N2" say')
    p = sub.add_parser("resolve-revision", help="print the current commit of a Hugging Face model")
    p.add_argument("model_id")
    for name in ("validate", "run", "count", "profile", "generate", "gallery", "error"):
        sub.choices[name].add_argument(
            "--set", nargs="+", metavar="SECTION.KEY=VALUE", help="change values in the config"
        )
    return parser


def _dispatch(args: argparse.Namespace) -> None:
    if args.command == "hardware":
        _show(hardware.collect())
    elif args.command == "ceilings":
        from . import ceilings

        hw = hardware.collect()
        found = [ceilings.measure(hw["features"], threads) for threads in args.threads]
        _show({"hardware": hw, "ceilings": found})
    elif args.command == "count":
        from . import counting

        _show(counting.count(_load(args.config, args)))
    elif args.command == "profile":
        _show(runner.run_profile(_load(args.config, args)))
    elif args.command == "generate":
        record = runner.run_generate(_load(args.config, args), args.out, args.nudge)
        _show({"image": str(args.out), "evidence": record["evidence"], **record["result"]})
    elif args.command == "gallery":
        from . import quality

        prompts = quality.read_prompts(args.prompts, args.rows)
        runner.run_gallery(_load(args.config, args), prompts, args.out, args.nudge)
    elif args.command == "score":
        import torch

        from . import quality

        torch.set_num_threads(args.threads)
        records = quality.score(args.folders, args.reference)
        args.out.write_text("".join(json.dumps(record) + "\n" for record in records))
    elif args.command == "error":
        candidates = [_load(path, args) for path in args.candidates]
        _show(runner.run_error(_load(args.reference, args), candidates, args.every))
    elif args.command in ("validate", "run"):
        experiments = [_load(path, args) for path in args.configs]
        if args.command == "run" and args.threads:
            experiments = [e.with_threads(t) for e in experiments for t in args.threads]
        names = [e.name for e in experiments]
        if len(set(names)) != len(names):
            raise config.ConfigError("config names must be unique within a run")
        if args.command == "validate":
            for e in experiments:
                print(f"ok  {e.name}  {e.config_hash}")
        else:
            print(runner.run(experiments, args.out, args.order_seed))
    elif args.command == "summarise":
        _show([report.summarise(g) for g in report.group(_read(args)).values()])
    elif args.command == "compare":
        records = _read(args)
        _show(report.compare(_select(records, args.baseline), _select(records, args.candidate)))
    else:
        from huggingface_hub import model_info

        print(model_info(args.model_id).sha)


def main() -> None:
    args = _parser().parse_args()
    from .ceilings import CeilingError
    from .quality import QualityError

    known = (config.ConfigError, report.ReportError, runner.WorkerError, CeilingError)
    expected = (*known, QualityError, OSError)
    try:
        _dispatch(args)
    except expected as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
