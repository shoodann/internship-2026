"""Reject masked answer keys and question mismatches; verify all frozen questions have published references."""

import unittest
from pathlib import Path

from latentmas_hybrid.references import load_references, unmasked


class ReferenceTests(unittest.TestCase):
    def test_published_keys_cover_every_question(self):
        answers,_=load_references()
        self.assertEqual(len(answers),609)
        zebra=[gold for key,gold in answers.items() if key.startswith('zebralogic:')]
        self.assertEqual(len(zebra),203)
        self.assertTrue(all(unmasked(gold) for gold in zebra))

    def test_masked_or_malformed_table_rejected(self):
        self.assertFalse(unmasked(dict(header=['House','Name'],rows=[['___','___']])))
        self.assertFalse(unmasked(dict(header=['House','Name'],rows=[['1']])))


if __name__=='__main__': unittest.main()
