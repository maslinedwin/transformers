# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for safe archive extraction utilities (tar-slip/zip-slip protection)."""

import os
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from transformers.utils.archive_utils import extract_tar_file, extract_zip_file


class TestArchiveUtils(unittest.TestCase):
    """Test cases for archive extraction security."""

    def setUp(self):
        """Create temporary directories for testing."""
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up temporary directories."""
        import shutil

        shutil.rmtree(self.test_dir)

    def test_safe_zip_extraction(self):
        """Test that safe zip extraction works for normal files."""
        # Create a normal zip file
        zip_path = os.path.join(self.test_dir, "test.zip")
        extract_dir = os.path.join(self.test_dir, "extracted_zip")
        os.makedirs(extract_dir)

        # Create a zip with normal files
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("file1.txt", "content1")
            zf.writestr("subdir/file2.txt", "content2")

        # Extract safely
        extract_zip_file(zip_path, extract_dir)

        # Verify files were extracted
        self.assertTrue(os.path.exists(os.path.join(extract_dir, "file1.txt")))
        self.assertTrue(os.path.exists(os.path.join(extract_dir, "subdir/file2.txt")))

    def test_safe_tar_extraction(self):
        """Test that safe tar extraction works for normal files."""
        # Create a normal tar file
        tar_path = os.path.join(self.test_dir, "test.tar")
        extract_dir = os.path.join(self.test_dir, "extracted_tar")
        os.makedirs(extract_dir)

        # Create a tar with normal files
        with tarfile.open(tar_path, "w") as tf:
            # Create a temporary file to add to tar
            temp_file = os.path.join(self.test_dir, "temp.txt")
            with open(temp_file, "w") as f:
                f.write("content1")
            tf.add(temp_file, arcname="file1.txt")

        # Extract safely
        extract_tar_file(tar_path, extract_dir)

        # Verify files were extracted
        self.assertTrue(os.path.exists(os.path.join(extract_dir, "file1.txt")))

    def test_zip_slip_detection_absolute_path(self):
        """Test that zip-slip with absolute paths is detected and blocked."""
        # Create a malicious zip file with an absolute path
        zip_path = os.path.join(self.test_dir, "malicious.zip")
        extract_dir = os.path.join(self.test_dir, "extracted_malicious")
        os.makedirs(extract_dir)

        # Create a zip with absolute path (zip-slip)
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("/etc/passwd", "malicious content")

        # Verify that extraction raises ValueError
        with self.assertRaises(ValueError) as context:
            extract_zip_file(zip_path, extract_dir)

        self.assertIn("unsafe path", str(context.exception).lower())

    def test_zip_slip_detection_parent_traversal(self):
        """Test that zip-slip with parent directory traversal is detected."""
        # Create a malicious zip file with .. traversal
        zip_path = os.path.join(self.test_dir, "malicious_parent.zip")
        extract_dir = os.path.join(self.test_dir, "extracted_malicious_parent")
        os.makedirs(extract_dir)

        # Create a zip with parent traversal (zip-slip)
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("../../etc/passwd", "malicious content")

        # Verify that extraction raises ValueError
        with self.assertRaises(ValueError) as context:
            extract_zip_file(zip_path, extract_dir)

        self.assertIn("unsafe path", str(context.exception).lower())

    def test_tar_slip_detection_absolute_path(self):
        """Test that tar-slip with absolute paths is detected and blocked."""
        # Create a malicious tar file with an absolute path
        tar_path = os.path.join(self.test_dir, "malicious.tar")
        extract_dir = os.path.join(self.test_dir, "extracted_tar_malicious")
        os.makedirs(extract_dir)

        # Create a tar with absolute path (tar-slip)
        with tarfile.open(tar_path, "w") as tf:
            import io

            content = io.BytesIO(b"malicious content")
            tarinfo = tarfile.TarInfo(name="/etc/passwd")
            tarinfo.size = len(content.getvalue())
            tf.addfile(tarinfo, content)

        # Verify that extraction raises ValueError
        with self.assertRaises(ValueError) as context:
            extract_tar_file(tar_path, extract_dir)

        self.assertIn("unsafe path", str(context.exception).lower())

    def test_tar_slip_detection_parent_traversal(self):
        """Test that tar-slip with parent directory traversal is detected."""
        # Create a malicious tar file with .. traversal
        tar_path = os.path.join(self.test_dir, "malicious_parent.tar")
        extract_dir = os.path.join(self.test_dir, "extracted_tar_malicious_parent")
        os.makedirs(extract_dir)

        # Create a tar with parent traversal (tar-slip)
        with tarfile.open(tar_path, "w") as tf:
            import io

            content = io.BytesIO(b"malicious content")
            tarinfo = tarfile.TarInfo(name="../../etc/passwd")
            tarinfo.size = len(content.getvalue())
            tf.addfile(tarinfo, content)

        # Verify that extraction raises ValueError
        with self.assertRaises(ValueError) as context:
            extract_tar_file(tar_path, extract_dir)

        self.assertIn("unsafe path", str(context.exception).lower())


if __name__ == "__main__":
    unittest.main()
