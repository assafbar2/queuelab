import argparse
import json
import platform
import sys
from pathlib import Path

from .backends import MODELS, load_backend, probe_falcon
from .simulator import DECISIONS, FACT, SOURCES, digest, episode, load_pilot, score


def load_fixture_file(path):
    contents = path.read_bytes()
    data = json.loads(contents)
    openings = data["openings"]
    ids = set()
    if not openings or len({item["id"] for item in openings}) != len(openings):
        raise ValueError("Fixture must have unique non-empty openings")
    for opening in openings:
        worlds = opening["worlds"]
        if len(worlds) < 2 or len({world["finding"] for world in worlds}) != len(worlds):
            raise ValueError(f"{opening['id']}: expected distinct sibling findings")
        for world in worlds:
            records = world["records"]
            if world["id"] in ids or not records.keys() <= {*SOURCES, FACT}:
                raise ValueError(f"Invalid fixture {world['id']}")
            ids.add(world["id"])
            if world["finding"] not in DECISIONS or not world["paths"]:
                raise ValueError(f"Missing grading rules for {world['id']}")
            if any(not path_req or not set(path_req) <= records.keys() for path_req in world["paths"]):
                raise ValueError(f"Unknown evidence in fixture {world['id']}")
    return data, digest(contents)


def run(args, pilot, fixture_hash):
    limit = args.limit_openings if args.limit_openings is not None else len(pilot["openings"])
    openings = pilot["openings"][:limit]
    choose, backend = load_backend(
        args.backend,
        args.device,
        args.offline,
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        temperature=args.temperature,
    )
    episodes = []
    for opening in openings:
        for world in opening["worlds"]:
            entry = episode(opening, world, choose)
            episodes.append(entry)
            print(f"{world['id']}: {entry['verdict']['outcome']}", file=sys.stderr)
    report = {
        "schema_version": 1,
        "split": pilot.get("split", "custom"),
        "provenance": pilot.get("provenance", "Custom fixture suite"),
        "fixture_sha256": fixture_hash,
        "opening_ids": [opening["id"] for opening in openings],
        "backend": backend,
        "environment": {"python": platform.python_version(), "system": platform.system(), "arch": platform.machine()},
        "episodes": episodes,
        "metrics": score(episodes),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    return report["metrics"]


def rescore(path, pilot, fixture_hash):
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["schema_version"] != 1 or report["fixture_sha256"] != fixture_hash:
        raise ValueError("Report schema or fixture hash does not match this checkout.")
    selected = report["opening_ids"]
    openings = [opening for opening in pilot["openings"] if opening["id"] in selected]
    if not openings or selected != [opening["id"] for opening in openings]:
        raise ValueError("Report has unknown, duplicate, or out-of-order openings.")
    expected = [(opening, world) for opening in openings for world in opening["worlds"]]
    if len(expected) != len(report["episodes"]):
        raise ValueError("Report is missing episodes or includes extra episodes.")

    rescored = []
    for (opening, world), saved in zip(expected, report["episodes"]):
        raw = iter(turn["raw"] for turn in saved["turns"])
        try:
            computed = episode(opening, world, lambda context, turns: next(raw))
        except StopIteration as error:
            raise ValueError(f"Incomplete action trace for {world['id']}.") from error
        if computed != saved:
            raise ValueError(f"Trace does not replay exactly for {world['id']}.")
        rescored.append(computed)
    metrics = score(rescored)
    if metrics != report["metrics"]:
        raise ValueError("Recomputed metrics do not match the report.")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Run or verify QueueLab investigations.")
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run", help="Generate traces in the read-only simulator")
    runner.add_argument("--backend", choices=["rules", "openai-compat", *MODELS], default="rules")
    runner.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    runner.add_argument("--offline", action="store_true", help="Use cached model files only")
    runner.add_argument("--fixtures", type=Path, default=None, help="Optional fixture JSON path (defaults to fixtures/pilot.json)")
    runner.add_argument("--limit-openings", type=int, default=None, help="Limit number of openings to evaluate")
    runner.add_argument("--model", default=None, help="Model name for --backend openai-compat")
    runner.add_argument("--base-url", default=None, help="Base URL for --backend openai-compat (OpenAI, OpenRouter, Ollama, vLLM)")
    runner.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding the API key for openai-compat")
    runner.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature for openai-compat (default 0.0)")
    runner.add_argument("--output", type=Path, required=True, help="New report path (will not overwrite)")
    audit = commands.add_parser("rescore", help="Verify a saved trace without loading a model")
    audit.add_argument("report", type=Path)
    audit.add_argument("--fixtures", type=Path, default=None, help="Optional fixture JSON path (defaults to fixtures/pilot.json)")
    probe = commands.add_parser("probe-falcon", help="Try one native Falcon tool call without executing it")
    probe.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    probe.add_argument("--offline", action="store_true", help="Use cached model files only")
    args = parser.parse_args()
    try:
        fixtures_arg = getattr(args, "fixtures", None)
        pilot, fixture_hash = load_fixture_file(fixtures_arg) if fixtures_arg else load_pilot()
        if args.command == "run" and args.output.exists():
            raise FileExistsError(f"Choose a new output path: {args.output}")
        if args.command == "probe-falcon":
            result = probe_falcon(pilot["openings"][0]["ticket"], args.device, args.offline)
        elif args.command == "run":
            result = run(args, pilot, fixture_hash)
        else:
            result = rescore(args.report, pilot, fixture_hash)
    except KeyboardInterrupt:
        parser.exit(130, "queuelab: interrupted; no completed scorecard.\n")
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as error:
        parser.exit(1, f"queuelab: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
