from __future__ import annotations

import sys
import unittest
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from scripts import run_manifest_pipeline


class RunManifestPipelineProgressTests(unittest.TestCase):
    def test_tqdm_progress_updates_plain_bar_without_case_postfix(self):
        original = sys.modules.get("tqdm")
        FakeTqdm.instances = []
        sys.modules["tqdm"] = SimpleNamespace(tqdm=FakeTqdm)
        try:
            progress, close = run_manifest_pipeline._build_progress("tqdm")
            progress(1, 2, SimpleNamespace(case_id="case-a"), "succeeded")
            progress(2, 2, SimpleNamespace(case_id="case-b"), "failed")
            close()
        finally:
            if original is None:
                sys.modules.pop("tqdm", None)
            else:
                sys.modules["tqdm"] = original

        self.assertEqual(len(FakeTqdm.instances), 1)
        bar = FakeTqdm.instances[0]
        self.assertEqual(bar.updates, 2)
        self.assertEqual(bar.postfixes, [])
        self.assertTrue(bar.closed)

    def test_plain_progress_does_not_print_case_ids(self):
        progress, close = run_manifest_pipeline._build_progress("plain")
        stream = StringIO()

        with patch("scripts.run_manifest_pipeline.sys.stderr", stream):
            progress(1, 2, SimpleNamespace(case_id="case-a"), "succeeded")
            progress(2, 2, SimpleNamespace(case_id="case-b"), "failed")
            close()

        output = stream.getvalue()
        self.assertIn("pipeline 2/2", output)
        self.assertNotIn("case-a", output)
        self.assertNotIn("case-b", output)
        self.assertNotIn("succeeded", output)
        self.assertNotIn("failed", output)


class FakeTqdm:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.updates = 0
        self.postfixes = []
        self.closed = False
        self.instances.append(self)

    def set_postfix_str(self, value, refresh=True):
        self.postfixes.append(value)

    def update(self, value):
        self.updates += value

    def close(self):
        self.closed = True


if __name__ == "__main__":
    unittest.main()
