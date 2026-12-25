# SPDX-License-Identifier: Apache-2.0
"""Tests for omlx.utils.formatting module."""

from omlx.utils.formatting import format_bytes


class TestFormatBytes:
    """Test cases for format_bytes function."""

    def test_format_gigabytes_with_decimals(self):
        """Test formatting GB values with decimal places."""
        # 1.5 GB
        assert format_bytes(int(1.5 * 1024**3)) == "1.50 GB"
        # 2.75 GB
        assert format_bytes(int(2.75 * 1024**3)) == "2.75 GB"

    def test_format_megabytes_with_decimals(self):
        """Test formatting MB values with decimal places."""
        # 1.5 MB
        assert format_bytes(int(1.5 * 1024**2)) == "1.50 MB"
        # 100.25 MB
        assert format_bytes(int(100.25 * 1024**2)) == "100.25 MB"

    def test_format_kilobytes_with_decimals(self):
        """Test formatting KB values with decimal places."""
        # 1.5 KB
        assert format_bytes(int(1.5 * 1024)) == "1.50 KB"

    def test_format_bytes_small(self):
        """Test formatting values in bytes range (< 1 KB)."""
        assert format_bytes(0) == "0 B"
        assert format_bytes(1) == "1 B"
        assert format_bytes(512) == "512 B"
        assert format_bytes(1023) == "1023 B"

    def test_boundary_values(self):
        """Test boundary values between units."""
        # Just under 1 KB
        assert format_bytes(1023) == "1023 B"
        # Exactly 1 KB
        assert format_bytes(1024) == "1.00 KB"

        # Just under 1 MB
        assert format_bytes(1024**2 - 1) == "1024.00 KB"
        # Exactly 1 MB
        assert format_bytes(1024**2) == "1.00 MB"

        # Just under 1 GB
        assert format_bytes(1024**3 - 1) == "1024.00 MB"
        # Exactly 1 GB
        assert format_bytes(1024**3) == "1.00 GB"

    def test_large_values(self):
        """Test very large values (TB+ range)."""
        # 1 TB in bytes - should still show as GB
        assert format_bytes(1024**4) == "1024.00 GB"
        # 2 TB
        assert format_bytes(2 * 1024**4) == "2048.00 GB"
