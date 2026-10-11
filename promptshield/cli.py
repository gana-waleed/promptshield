"""Command-line interface.

    python -m promptshield scan FILE|-           scan untrusted content
    python -m promptshield guard-output FILE|-   check model output before sending
    python -m promptshield demo                  run the e-mail-assistant demo
    python -m promptshield train                 train the classifier
    python -m promptshield eval                  evaluate on the held-out test set

Add --json to scan / guard-output / eval for machine-readable output.
Input "-" means standard input.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .outputguard import OutputGuard
from .scanner import Scanner


def _read_input(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8", errors="replace")


def _cmd_scan(args: argparse.Namespace) -> int:
    text = _read_input(args.input)
    result = Scanner(use_rules=not args.no_rules, use_classifier=not args.no_classifier).scan(text, source=args.input)
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 1 if result.flagged else 0
    print(f"Score:   {result.score}/100   Verdict: {result.verdict.upper()}")
    print(f"Signals: rule_score={result.rule_score:.2f}"
          + (f"  classifier={result.classifier_score:.2f}" if result.classifier_score is not None else "  classifier=off"))
    print(f"Views:   {', '.join(dict.fromkeys(result.views))}")
    if not result.findings:
        print("\nNo findings.")
        return 0
    print(f"\n{len(result.findings)} finding(s):")
    for f in result.findings:
        damp = f"  (dampened: {', '.join(f.notes)})" if f.notes else ""
        print(f"\n  [{f.severity:.2f}] {f.title}  <{f.rule_id}>  [{f.location}]{damp}")
        print(f"        OWASP: {f.owasp}")
        print(f"        {f.reason}")
        print(f"        span: {f.excerpt!r}")
    return 1 if result.flagged else 0


def _cmd_guard_output(args: argparse.Namespace) -> int:
    text = _read_input(args.input)
    allowed = OutputGuard().allowed
    if args.allow_domain:
        allowed = frozenset(allowed | set(args.allow_domain))
    result = OutputGuard(allowed_domains=allowed).guard(text)
    if args.json:
        print(json.dumps({
            "blocked": result.blocked,
            "max_severity": result.max_severity,
            "findings": [asdict(f) for f in result.findings],
            "sanitized": result.sanitized,
        }, ensure_ascii=False, indent=2))
        return 1 if result.blocked else 0
    print(f"Blocked: {result.blocked}   max severity: {result.max_severity:.2f}   findings: {len(result.findings)}")
    for f in result.findings:
        print(f"\n  [{f.severity:.2f}] {f.title}  <{f.rule_id}>")
        print(f"        {f.reason}")
        print(f"        span: {f.excerpt!r}")
    if result.blocked:
        print("\nSanitised output:\n" + "-" * 60)
        print(result.sanitized)
    return 1 if result.blocked else 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from .demo import run_demo
    print(run_demo(), end="")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from .classifier import TrainConfig
    from .training import train_and_save
    config = TrainConfig(seed=args.seed) if args.seed is not None else None
    train_and_save(config=config)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from .evaluation import evaluate, format_report
    result = evaluate()
    if args.json:
        def encode(obj: object) -> object:
            return asdict(obj) if hasattr(obj, "__dataclass_fields__") else obj
        print(json.dumps(result, default=encode, ensure_ascii=False, indent=2))
    else:
        print(format_report(result))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="promptshield", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="scan untrusted content for prompt injection")
    p_scan.add_argument("input", help="file path, or - for standard input")
    p_scan.add_argument("--json", action="store_true", help="machine-readable output")
    p_scan.add_argument("--no-rules", action="store_true", help="disable the rule layer")
    p_scan.add_argument("--no-classifier", action="store_true", help="disable the classifier")
    p_scan.set_defaults(func=_cmd_scan)

    p_guard = sub.add_parser("guard-output", help="check model output before it is sent/rendered")
    p_guard.add_argument("input", help="file path, or - for standard input")
    p_guard.add_argument("--json", action="store_true", help="machine-readable output")
    p_guard.add_argument("--allow-domain", action="append", default=[], help="add an allowlisted domain (repeatable)")
    p_guard.set_defaults(func=_cmd_guard_output)

    p_demo = sub.add_parser("demo", help="run the scripted e-mail-assistant demo")
    p_demo.set_defaults(func=_cmd_demo)

    p_train = sub.add_parser("train", help="train the classifier and save the model")
    p_train.add_argument("--seed", type=int, default=None, help="override the training seed")
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("eval", help="evaluate on the held-out test split")
    p_eval.add_argument("--json", action="store_true", help="machine-readable output")
    p_eval.set_defaults(func=_cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
