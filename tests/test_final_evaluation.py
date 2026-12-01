import tempfile
import unittest
from pathlib import Path

from abcml.training import final_evaluation


class OneShotTestAccess(unittest.TestCase):
    def test_second_run_is_refused_without_a_reason(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / final_evaluation.ACCESS_FILE).write_text("{}", encoding="utf-8")
            with self.assertRaises(PermissionError):
                final_evaluation.run_test(Path(folder), Path(folder), out, {}, {}, None, Path(folder))

    def test_checksum_is_stable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.txt"
            path.write_text("abc", encoding="utf-8")
            self.assertEqual(final_evaluation.checksum(path), final_evaluation.checksum(path))
            self.assertEqual(len(final_evaluation.checksum(path)), 64)


if __name__ == "__main__":
    unittest.main()
