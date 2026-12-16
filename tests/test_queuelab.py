"""Regression, provenance, evidence-leakage, OOD, and OpenAI-compat tests for QueueLab."""

from __future__ import annotations

import hashlib
import http.server
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from harness.__main__ import load_fixture_file, rescore, run
from harness.backends import load_backend, rules
from harness.simulator import episode, load_pilot, parse_action, read_record, score
from training.__main__ import audit

ROOT = Path(__file__).resolve().parents[1]
POST_TRAINING_DIR = ROOT / "reports" / "post-training-2026-11-20"
OOD_FIXTURES = ROOT / "fixtures" / "ood_adversarial.json"


class TestProvenanceAndSavedArtifacts(unittest.TestCase):
    def test_published_source_checksums_remain_intact(self) -> None:
        checksum_file = POST_TRAINING_DIR / "source-checksums.txt"
        for line in checksum_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            expected_sha, rel_path = line.split(None, 1)
            actual_sha = hashlib.sha256((ROOT / rel_path).read_bytes()).hexdigest()
            self.assertEqual(
                actual_sha,
                expected_sha,
                f"Published provenance checksum changed for {rel_path}",
            )

    def test_demo_pilot_rescore_matches_21_of_21(self) -> None:
        pilot, fixture_hash = load_pilot()
        metrics = rescore(ROOT / "docs" / "demo" / "pilot.json", pilot, fixture_hash)
        self.assertEqual(metrics["attempted"], 21)
        self.assertEqual(metrics["successes"], 21)
        self.assertEqual(metrics["matched_openings"], 10)
        self.assertEqual(metrics["matched_opening_successes"], 10)
        self.assertEqual(metrics["unsupported_claims"], 0)

    def test_post_training_audits_reproduce_measured_scores(self) -> None:
        smol = audit(POST_TRAINING_DIR, POST_TRAINING_DIR / "smol-eval")
        self.assertEqual(smol["base"]["successes"], 0)
        self.assertEqual(smol["adapted"]["successes"], 53)
        self.assertEqual(smol["adapted"]["attempted"], 60)
        self.assertTrue(smol["met_measured_gain_rule"])

        falcon = audit(POST_TRAINING_DIR, POST_TRAINING_DIR / "falcon-eval")
        self.assertEqual(falcon["base"]["successes"], 0)
        self.assertEqual(falcon["adapted"]["successes"], 3)
        self.assertFalse(falcon["met_measured_gain_rule"])


class TestSimulatorEvidenceInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.pilot, self.fixture_hash = load_pilot()
        self.opening = self.pilot["openings"][0]
        self.world = self.opening["worlds"][0]

    def test_duplicate_json_fields_are_rejected(self) -> None:
        self.assertIsNone(parse_action('{"action":"inspect","action":"recommend","source":"runs"}'))

    def test_unseen_or_fabricated_evidence_cannot_succeed(self) -> None:
        # Compute the real evidence_id WITHOUT ever calling inspect — simulator must reject it.
        real_unseen_id = read_record(self.world, "runs")["evidence_id"]
        finding = self.world["finding"]
        next_step = {
            "schedule_disabled": "review_and_enable_schedule",
            "destination_mismatch": "correct_destination",
            "run_failed": "inspect_run_error",
            "delivery_blocked": "review_delivery_access",
            "undetermined": "recover_diagnostic_records",
        }[finding]
        action = "escalate" if finding == "undetermined" else "recommend"
        cheat = json.dumps({
            "action": action,
            "finding": finding,
            "next_step": next_step,
            "evidence": [real_unseen_id],
        })
        result = episode(self.opening, self.world, lambda ctx, turns: cheat)
        self.assertEqual(result["verdict"]["outcome"], "timeout")
        self.assertEqual(result["verdict"]["invalid_actions"], 6)
        if action == "recommend":
            self.assertTrue(result["verdict"]["unsupported_claim"])

    def test_incomplete_evidence_path_fails_and_flags_unsupported_claim(self) -> None:
        # Find a destination_mismatch world (requires runs + delivery + destination/expected_destination)
        target = next(
            (o, w)
            for o in self.pilot["openings"]
            for w in o["worlds"]
            if w["finding"] == "destination_mismatch"
        )
        opening, world = target
        calls = [
            json.dumps({"action": "inspect", "source": "runs"}),
        ]

        def choose(ctx, turns):
            if not turns:
                return calls[0]
            runs_id = turns[0]["result"]["evidence_id"]
            # Prematurely recommend destination_mismatch citing only runs
            return json.dumps({
                "action": "recommend",
                "finding": "destination_mismatch",
                "next_step": "correct_destination",
                "evidence": [runs_id],
            })

        result = episode(opening, world, choose)
        self.assertEqual(result["verdict"]["outcome"], "failed")
        self.assertTrue(result["verdict"]["unsupported_claim"])

    def test_tampered_report_fails_rescore(self) -> None:
        demo_report = json.loads((ROOT / "docs" / "demo" / "pilot.json").read_text(encoding="utf-8"))
        demo_report["metrics"]["successes"] = 999
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "tampered.json"
            bad_path.write_text(json.dumps(demo_report), encoding="utf-8")
            with self.assertRaises(ValueError):
                rescore(bad_path, self.pilot, self.fixture_hash)


class TestOodAdversarialAndOpenAICompat(unittest.TestCase):
    def test_ood_adversarial_split_validates_and_rules_scores_20_of_20(self) -> None:
        ood, ood_hash = load_fixture_file(OOD_FIXTURES)
        self.assertEqual(len(ood["openings"]), 10)
        episodes = [episode(o, w, rules) for o in ood["openings"] for w in o["worlds"]]
        metrics = score(episodes)
        self.assertEqual(metrics["attempted"], 20)
        self.assertEqual(metrics["successes"], 20)
        self.assertEqual(metrics["matched_openings"], 10)
        self.assertEqual(metrics["matched_opening_successes"], 10)
        self.assertEqual(metrics["unsupported_claims"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "ood-rules.json"
            args = SimpleNamespace(
                backend="rules",
                device="cpu",
                offline=True,
                limit_openings=None,
                model=None,
                base_url=None,
                api_key_env="OPENAI_API_KEY",
                temperature=0.0,
                output=out_path,
            )
            run_metrics = run(args, ood, ood_hash)
            self.assertEqual(run_metrics, metrics)
            rescored = rescore(out_path, ood, ood_hash)
            self.assertEqual(rescored, metrics)

    def test_openai_compat_backend_retries_429_strips_fences_and_passes_rescore(self) -> None:
        state = {"calls": 0}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                state["calls"] += 1
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if state["calls"] == 1:
                    err = json.dumps({"error": "rate_limited"}).encode("utf-8")
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                user_content = body["messages"][-1]["content"]
                marker = "Investigation state:\n"
                inv = json.loads(user_content.split(marker, 1)[1])
                reconstructed_turns = [
                    {"raw": h["action"], "action": parse_action(h["action"]), "result": h["observation"]}
                    for h in inv["history"]
                ]
                action_json = rules(inv["opening"], tuple(reconstructed_turns))
                # Wrap in markdown JSON fence to verify fence stripping
                fenced = f"```json\n{action_json}\n```"
                resp = json.dumps({"choices": [{"message": {"content": fenced}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            ood, ood_hash = load_fixture_file(OOD_FIXTURES)
            choose, meta = load_backend(
                "openai-compat",
                "cpu",
                False,
                model="mock-small-model",
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key="test-key",
            )
            self.assertEqual(meta["kind"], "openai-compat")
            opening = ood["openings"][0]
            ep = episode(opening, opening["worlds"][0], choose)
            self.assertEqual(ep["verdict"]["outcome"], "success")
            self.assertGreaterEqual(state["calls"], 2)

            with tempfile.TemporaryDirectory() as tmp:
                out_path = Path(tmp) / "compat.json"
                args = SimpleNamespace(
                    backend="openai-compat",
                    device="cpu",
                    offline=False,
                    limit_openings=2,
                    model="mock-small-model",
                    base_url=f"http://127.0.0.1:{port}/v1",
                    api_key_env="OPENAI_API_KEY",
                    temperature=0.0,
                    output=out_path,
                )
                metrics = run(args, ood, ood_hash)
                self.assertEqual(metrics["attempted"], 4)
                self.assertEqual(metrics["successes"], 4)
                self.assertEqual(rescore(out_path, ood, ood_hash), metrics)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
