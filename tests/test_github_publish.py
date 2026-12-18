"""Offline safety checks for the GitHub publishing tools."""
from pathlib import Path
import tempfile
import unittest

from scripts import github_publish as publish
from scripts import restore_snapshot as restore


class PublicCodeTests(unittest.TestCase):
    def test_allowed_project_sources(self):
        for name in ("src/data/load.py", "src/models/model.py", "function2/2.3/start.bat",
                     "上传代码到GitHub.bat", "config/config.yaml", "function1/baseline/examples.json"):
            with self.subTest(name=name):
                publish.check_name(name)

    def test_private_paths_even_if_force_added(self):
        for name in ("data/sample.py", "function2/2.3/models/file.md", "reviews.sqlite3",
                     ".env.py", "数据集/notes.md", "runtime/auth.js", "private.agekey",
                     "function1/.venv/Lib/code.py", "function2/2.2/data/README.md"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                publish.check_name(name)

    def test_private_contents_in_public_paths(self):
        publish.check_content("README.md", "中文说明".encode())
        for data in (b"AGE-SECRET-" + b"KEY-PQ-" + b"X" * 50,
                     b"ghp_" + b"x" * 36, b"binary\0data", b"x" * (4 * 1024**2 + 1)):
            with self.assertRaises(ValueError):
                publish.check_content("README.md", data)


class RestoreTests(unittest.TestCase):
    def test_reject_out_of_order_parts_and_path_traversal(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest"
            head = "0" * 64 + "  "
            path.write_text(head + restore.PREFIX + "001\n", encoding="ascii")
            self.assertEqual(len(restore.read_manifest(path)), 1)
            for name in (restore.PREFIX + "002", "../wrong"):
                path.write_text(head + name + "\n", encoding="ascii")
                with self.assertRaises(ValueError):
                    restore.read_manifest(path)

    def test_corrupt_part_does_not_pass_offline_check(self):
        with tempfile.TemporaryDirectory() as temp:
            part = Path(temp) / (restore.PREFIX + "001")
            part.write_bytes(b"sample")
            sha = restore.digest(part)
            self.assertEqual(restore.obtain(part.parent, part.name, sha, True), part)
            part.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                restore.obtain(part.parent, part.name, sha, True)


if __name__ == "__main__":
    unittest.main()
