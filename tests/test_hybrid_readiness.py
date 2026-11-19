"""Verify readiness gates reject missing, stale, altered and failed receipts without GPU access."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from latentmas_hybrid import readiness


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.receipt=self.root/'ready.json'
        self.artifact=self.root/'results.jsonl'
        self.artifact.write_text('original',encoding='utf-8')
        self.payload=dict(passed=True,fingerprint={'version':'a'},artifacts={'results.jsonl':readiness.file_hash(self.artifact)})
        self.patches=[patch.object(readiness,'ROOT',self.root),patch.object(readiness,'RECEIPT',self.receipt),patch.object(readiness,'fingerprint',return_value={'version':'a'})]
        for p in self.patches: p.start()
    def tearDown(self):
        for p in reversed(self.patches): p.stop()
        self.tmp.cleanup()
    def write(self): self.receipt.write_text(json.dumps(self.payload),encoding='utf-8')
    def test_missing_receipt(self):
        with self.assertRaises(RuntimeError): readiness.require_ready()
    def test_valid_receipt(self):
        self.write(); readiness.require_ready()
    def test_changed_environment(self):
        self.payload['fingerprint']={'version':'old'}; self.write()
        with self.assertRaises(RuntimeError): readiness.require_ready()
    def test_changed_artifact(self):
        self.write(); self.artifact.write_text('changed',encoding='utf-8')
        with self.assertRaises(RuntimeError): readiness.require_ready()
    def test_failed_check(self):
        self.payload['passed']=False; self.write()
        with self.assertRaises(RuntimeError): readiness.require_ready()
    def test_missing_artifact(self):
        self.payload['artifacts']={'missing.npz':'hash'}; self.write()
        with self.assertRaises(RuntimeError): readiness.require_ready()


if __name__=='__main__': unittest.main()
