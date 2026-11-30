"""Portable tests for TT-Metal qualification fixture generation."""

from __future__ import annotations

import array
import importlib.util
import json
import struct
import sys
import tempfile
from pathlib import Path


def load_module():
    path = Path(__file__).resolve().parents[1] / "tools" / "qualify_tt_metal.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("qualify_tt_metal", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> None:
    qualification = load_module()
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        fixture = root / "adversarial"
        qualification.write_adversarial_fixture(fixture)
        assert qualification.bank_entries(fixture / "bank.bin") == 3
        expected = json.loads((fixture / "expected.json").read_text())
        assert expected["threshold"] == 1.0
        assert expected["results"][0]["top1_id"] == 0
        assert expected["results"][0]["accepted"] is True
        assert expected["results"][3]["accepted"] is False

        source = root / "queries.f32"
        destination = root / "scaled.f32"
        values = [1.0] * (4 * qualification.TEXT_DIMENSION)
        source.write_bytes(struct.pack(f"<{len(values)}f", *values))
        qualification.scale_queries(source, destination)
        scaled = array.array("f")
        scaled.frombytes(destination.read_bytes())
        assert scaled[0] == 0.125
        assert scaled[qualification.TEXT_DIMENSION] == 0.5
        assert scaled[2 * qualification.TEXT_DIMENSION] == 2.0
        assert scaled[3 * qualification.TEXT_DIMENSION] == 8.0


if __name__ == "__main__":
    main()
