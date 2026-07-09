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

"""Utilities for safely extracting archive files (tar, zip) to prevent tar-slip/zip-slip attacks."""

import os
import tarfile
import tempfile
import zipfile
from pathlib import Path


def _is_safe_path(path: str, safe_dir: str) -> bool:
    """
    Check if a path is safe to extract (doesn't escape the target directory).

    Args:
        path: The path to check
        safe_dir: The safe directory path

    Returns:
        True if the path is safe, False otherwise
    """
    safe_dir_path = Path(safe_dir).resolve()
    extract_path = (safe_dir_path / path).resolve()

    # Check if the resolved path is within the safe directory
    try:
        extract_path.relative_to(safe_dir_path)
        return True
    except ValueError:
        return False


def extract_tar_file(tar_path: str, dest_dir: str) -> None:
    """
    Safely extract a tar archive to the destination directory.

    Protects against tar-slip attacks by validating that all extracted files
    stay within the destination directory.

    Args:
        tar_path: Path to the tar file
        dest_dir: Destination directory for extraction

    Raises:
        ValueError: If any file in the archive would escape the destination directory
        tarfile.TarError: If there's an error reading the tar file
    """
    dest_dir_path = Path(dest_dir).resolve()

    with tarfile.open(tar_path, "r", encoding="utf-8") as tar:
        for member in tar.getmembers():
            # Check for tar-slip: absolute paths or paths with ..
            if member.name.startswith("/") or ".." in member.name:
                raise ValueError(
                    f"Attempted to extract archive with unsafe path: {member.name}. "
                    "Archives must not contain absolute paths or '..' components."
                )

            # Resolve the full extraction path
            extract_path = (dest_dir_path / member.name).resolve()

            # Verify it stays within dest_dir
            try:
                extract_path.relative_to(dest_dir_path)
            except ValueError:
                raise ValueError(
                    f"Attempted to extract file outside destination directory: {member.name}"
                )

            # Extract the member safely
            tar.extract(member, path=dest_dir)


def extract_zip_file(zip_path: str, dest_dir: str) -> None:
    """
    Safely extract a zip archive to the destination directory.

    Protects against zip-slip attacks by validating that all extracted files
    stay within the destination directory.

    Args:
        zip_path: Path to the zip file
        dest_dir: Destination directory for extraction

    Raises:
        ValueError: If any file in the archive would escape the destination directory
        zipfile.BadZipFile: If there's an error reading the zip file
    """
    dest_dir_path = Path(dest_dir).resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            # Check for zip-slip: absolute paths or paths with ..
            if info.filename.startswith("/") or ".." in info.filename:
                raise ValueError(
                    f"Attempted to extract archive with unsafe path: {info.filename}. "
                    "Archives must not contain absolute paths or '..' components."
                )

            # Resolve the full extraction path
            extract_path = (dest_dir_path / info.filename).resolve()

            # Verify it stays within dest_dir
            try:
                extract_path.relative_to(dest_dir_path)
            except ValueError:
                raise ValueError(
                    f"Attempted to extract file outside destination directory: {info.filename}"
                )

            # Extract the member safely
            zf.extract(info, path=dest_dir)
