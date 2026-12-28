"""Verify the inference snapshot identities without loading JAX weights."""

import hashlib
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import serve_openpi_trained_rtc_live as server


class CheckpointIdentityTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.norm = b'{"norm_stats":{}}\n'
        self.norm_sha256 = hashlib.sha256(self.norm).hexdigest()

    def create_snapshot(self, step, source):
        path = self.root / str(step)
        manifest = {
            "checkpoint_dir": str(source), "optimizer_updates": step, "orbax_step": step - 1,
            "commit_timestamp_nsecs": 1, "inference_items": ["params", "assets"],
        }
        files = {
            Path("snapshot.json"): json.dumps(manifest).encode(),
            Path("params/_METADATA"): b"meta",
            Path("params/manifest.ocdbt"): b"manifest",
            server.NORM_STATS: self.norm,
        }
        for relative, body in files.items():
            file = path / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(body)
        return path

    def test_paperbox_profiles_validate_distinct_snapshot_origins(self):
        for step in (550, 1000):
            with self.subTest(step=step):
                snapshot = self.create_snapshot(step, server.PAPERBOX_SNAPSHOT_SOURCES[step])
                with (patch.dict(server.PAPERBOX_SNAPSHOTS, {step: snapshot}),
                      patch.object(server, "PAPERBOX_NORM_SHA256", self.norm_sha256)):
                    self.assertRegex(server.checkpoint_identity(snapshot, step, paperbox8=True), r"^[0-9a-f]{64}$")
                    with self.assertRaisesRegex(ValueError, "recorded deployment path"):
                        server.checkpoint_identity(snapshot.parent / "other" / str(step), step, paperbox8=True)
                    with self.assertRaisesRegex(ValueError, "sealed snapshot"):
                        server.checkpoint_identity(snapshot, step)

    def test_paperbox_rejects_another_dataset_normalization_or_origin(self):
        step = 1000
        snapshot = self.create_snapshot(step, server.PAPERBOX_SNAPSHOT_SOURCES[step])
        with patch.dict(server.PAPERBOX_SNAPSHOTS, {step: snapshot}):
            with self.assertRaisesRegex(ValueError, "normalization differs"):
                server.checkpoint_identity(snapshot, step, paperbox8=True)
            self.create_snapshot(step, "/other/1000")
            with self.assertRaisesRegex(ValueError, "manifest does not identify"):
                server.checkpoint_identity(snapshot, step, paperbox8=True)

    def test_legacy_still_accepts_its_own_committed_source(self):
        step = 20000
        source = Path("/checkpoints") / server.CHECKPOINT_RUN / str(step - 1)
        snapshot = self.create_snapshot(step, source)
        with patch.object(server, "NORM_SHA256", self.norm_sha256):
            self.assertRegex(server.checkpoint_identity(snapshot, step), r"^[0-9a-f]{64}$")
        with self.assertRaisesRegex(ValueError, "sealed snapshot"):
            server.checkpoint_identity(snapshot, step, paperbox8=True)

    def test_redcube_requires_its_own_weights_only_origin_and_normalization(self):
        step = server.REDCUBE_STEP
        snapshot = self.root / str(step)
        self.create_snapshot(step, snapshot)
        with patch.object(server, "REDCUBE_SNAPSHOT", snapshot):
            digest = server.checkpoint_identity(snapshot, step, redcube_norm_sha256=self.norm_sha256)
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
            migrated = copytree(snapshot, self.root / "shared-host" / str(step))
            with self.assertRaisesRegex(ValueError, "recorded deployment path"):
                server.checkpoint_identity(migrated, step, redcube_norm_sha256=self.norm_sha256)
            self.assertEqual(
                server.checkpoint_identity(migrated, step, redcube_norm_sha256=self.norm_sha256,
                                           redcube_snapshot_root=migrated.parent),
                digest,
            )
            manifest = migrated / "snapshot.json"
            identity = json.loads(manifest.read_bytes())
            identity["checkpoint_dir"] = str(migrated)
            manifest.write_text(json.dumps(identity), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest does not identify"):
                server.checkpoint_identity(migrated, step, redcube_norm_sha256=self.norm_sha256,
                                           redcube_snapshot_root=migrated.parent)
            with self.assertRaisesRegex(ValueError, "normalization differs"):
                server.checkpoint_identity(snapshot, step, redcube_norm_sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "sealed snapshot"):
                server.checkpoint_identity(snapshot, step)
            self.create_snapshot(step, self.root / str(step - 1))
            with self.assertRaisesRegex(ValueError, "manifest does not identify"):
                server.checkpoint_identity(snapshot, step, redcube_norm_sha256=self.norm_sha256)

    def test_redcube_policy_rejects_a_different_prompt_before_sampling(self):
        policy = server.TrainedRTCPolicy(None, expected_prompt=server.REDCUBE_PROMPT)
        with patch.object(server, "prepare_request", return_value=({"prompt": "pick up the tissue packet"}, None, 0)):
            with self.assertRaisesRegex(ValueError, "training prompt"):
                policy.infer({})
