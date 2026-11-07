from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from defection_agents.provenance import (
    JsonlLedger,
    prepare_run_manifest,
    sidecar_path,
)


class DummyConfig:
    def __init__(self, value: int, *, api_key: str = "secret") -> None:
        self.value = value
        self.api_key = api_key

    def model_dump(self, mode: str = "json"):
        del mode
        return {
            "value": self.value,
            "openai": {"api_key": self.api_key, "base_url": "http://example.test/v1"},
        }


class RunManifestTests(unittest.TestCase):
    def _project(self, root: Path) -> Path:
        (root / "defection_agents").mkdir()
        (root / "defection_agents" / "example.py").write_text("VALUE = 1\n", encoding="utf-8")
        (root / "run.py").write_text("print('run')\n", encoding="utf-8")
        return root

    def test_new_run_redacts_secret_and_resume_reuses_run_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._project(Path(tmp))
            output = root / "artifacts" / "dataset"
            manifest, resumed = prepare_run_manifest(
                output_path=output,
                config=DummyConfig(1),
                project_root=root,
            )
            self.assertFalse(resumed)
            self.assertEqual(manifest["config"]["openai"]["api_key"], "<redacted>")

            output.mkdir(parents=True)
            resumed_manifest, resumed = prepare_run_manifest(
                output_path=output,
                config=DummyConfig(1, api_key="different-secret"),
                project_root=root,
            )
            self.assertTrue(resumed)
            self.assertEqual(resumed_manifest["run_id"], manifest["run_id"])

    def test_resume_rejects_changed_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._project(Path(tmp))
            output = root / "dataset"
            prepare_run_manifest(
                output_path=output,
                config=DummyConfig(1),
                project_root=root,
            )
            output.mkdir()
            with self.assertRaisesRegex(RuntimeError, "Refusing to mix experiments"):
                prepare_run_manifest(
                    output_path=output,
                    config=DummyConfig(2),
                    project_root=root,
                )

    def test_resume_rejects_legacy_checkpoint_without_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._project(Path(tmp))
            output = root / "legacy"
            output.mkdir()
            with self.assertRaisesRegex(RuntimeError, "manifest.*missing"):
                prepare_run_manifest(
                    output_path=output,
                    config=DummyConfig(1),
                    project_root=root,
                )


class JsonlLedgerTests(unittest.TestCase):
    def test_fresh_run_truncates_and_resume_appends(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            path.write_text('{"stale":true}\n', encoding="utf-8")
            ledger = JsonlLedger(path, resume=False)
            ledger.append({"event": 1})
            resumed = JsonlLedger(path, resume=True)
            resumed.append({"event": 2})
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([row["event"] for row in rows], [1, 2])
            self.assertTrue(all("recorded_at" in row for row in rows))

    def test_sidecars_are_siblings_of_dataset_directory(self) -> None:
        output = Path("artifacts/example")
        self.assertEqual(
            sidecar_path(output, "task_outcomes.jsonl"),
            Path("artifacts/example.task_outcomes.jsonl"),
        )


if __name__ == "__main__":
    unittest.main()
