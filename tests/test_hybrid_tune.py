"""Test performance ranking, subset fairness and stale profile rejection without GPU benchmarking."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from latentmas_hybrid.data import load, pilot_items
from latentmas_hybrid import tune


class TuneTests(unittest.TestCase):
    def test_only_valid_candidates_rank(self):
        rows=[dict(passed=True,median_seconds=10,final_limits=[1,1],engine_mode='eager',prefill_tokens=2048),
              dict(passed=True,median_seconds=5,final_limits=[2,0],engine_mode='graphs',prefill_tokens=2048),
              dict(passed=False,median_seconds=1,final_limits=[0],engine_mode='graphs',prefill_tokens=4096),
              dict(passed=True,median_seconds=8,final_limits=[1,0],engine_mode='graphs',prefill_tokens=4096)]
        self.assertEqual([r['median_seconds'] for r in tune.rank(rows,1)],[8,10])
    def test_identical_pilot_subset(self):
        smoke,_=load(Path('data/mixed600-v1.json'),True)
        picked=pilot_items(smoke,1)
        self.assertEqual(len(picked),3)
        self.assertEqual(len({x['benchmark'] for x in picked}),3)
        self.assertEqual(picked,pilot_items(list(reversed(smoke)),1))
    def test_rejects_unvalidated_flags(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'profile.json'
            path.write_text(json.dumps(dict(passed=True,fingerprint={'v':1},engine_mode='graphs',prefill_tokens=4096,artifacts={})),encoding='utf-8')
            with patch.object(tune,'SELECTED',path),patch.object(tune,'require_ready'),patch.object(tune,'fingerprint',return_value={'v':1}):
                self.assertEqual(tune.require_tuned('graphs',4096)['prefill_tokens'],4096)
                with self.assertRaises(RuntimeError): tune.require_tuned('eager',2048)
    def test_missing_selection_blocks_full(self):
        with tempfile.TemporaryDirectory() as td,patch.object(tune,'SELECTED',Path(td)/'missing.json'),patch.object(tune,'require_ready'):
            with self.assertRaises(RuntimeError): tune.require_tuned()


if __name__=='__main__': unittest.main()
