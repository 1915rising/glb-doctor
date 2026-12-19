"""Tests for glb_doctor. Run with: python3 -m unittest discover -s tests -v"""

import json
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import glb_doctor
from glb_doctor import GlbError, check_glb, parse_glb


def pad4(data):
    return data + b"\x00" * (-len(data) % 4)


def make_glb(gltf, bin_bytes=b"", version=2, magic=glb_doctor.GLB_MAGIC,
             json_bytes=None):
    if json_bytes is None:
        raw = json.dumps(gltf).encode("utf-8")
        json_bytes = raw + b" " * (-len(raw) % 4)  # JSON chunks are space padded
    chunks = struct.pack("<II", len(json_bytes), glb_doctor.CHUNK_JSON) + json_bytes
    if bin_bytes:
        chunks += struct.pack("<II", len(bin_bytes), glb_doctor.CHUNK_BIN) + bin_bytes
    total = 12 + len(chunks)
    return struct.pack("<III", magic, version, total) + chunks


def triangle_glb():
    """A minimal valid GLB: one triangle, positions plus indices."""
    positions = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    indices = struct.pack("<3H", 0, 1, 2) + b"\x00\x00"
    bin_bytes = positions + indices
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(bin_bytes)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 6},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "type": "VEC3", "count": 3,
             "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5123, "type": "SCALAR", "count": 3},
        ],
    }
    return gltf, bin_bytes


class GlbDoctorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write_glb(self, gltf, bin_bytes=b"", name="model.glb", **kwargs):
        path = os.path.join(self.tmp.name, name)
        with open(path, "wb") as handle:
            handle.write(make_glb(gltf, bin_bytes, **kwargs))
        return path

    def check(self, gltf, bin_bytes=b"", **kwargs):
        return check_glb(self.write_glb(gltf, bin_bytes, **kwargs))

    # Container level

    def test_valid_triangle_passes(self):
        gltf, bin_bytes = triangle_glb()
        report = self.check(gltf, bin_bytes)
        self.assertTrue(report.ok, report.errors)
        self.assertEqual(report.stats["triangles_estimate"], 1)
        self.assertEqual(report.stats["meshes"], 1)

    def test_bad_magic_rejected(self):
        gltf, bin_bytes = triangle_glb()
        path = self.write_glb(gltf, bin_bytes, magic=0x12345678)
        with self.assertRaises(GlbError):
            check_glb(path)

    def test_wrong_version_rejected(self):
        gltf, bin_bytes = triangle_glb()
        path = self.write_glb(gltf, bin_bytes, version=1)
        with self.assertRaises(GlbError):
            check_glb(path)

    def test_truncated_file_rejected(self):
        gltf, bin_bytes = triangle_glb()
        path = self.write_glb(gltf, bin_bytes)
        with open(path, "r+b") as handle:
            handle.truncate(20)
        with self.assertRaises(GlbError):
            check_glb(path)

    def test_invalid_json_rejected(self):
        path = os.path.join(self.tmp.name, "bad.glb")
        with open(path, "wb") as handle:
            handle.write(make_glb({}, b"", json_bytes=b"{not json "))
        with self.assertRaises(GlbError):
            check_glb(path)

    def test_missing_file_rejected(self):
        with self.assertRaises(GlbError):
            check_glb(os.path.join(self.tmp.name, "nope.glb"))

    def test_parse_glb_roundtrip(self):
        gltf, bin_bytes = triangle_glb()
        parsed, bin_chunk = parse_glb(make_glb(gltf, bin_bytes))
        self.assertEqual(parsed["asset"]["version"], "2.0")
        self.assertEqual(bin_chunk, bin_bytes)

    # Header and asset

    def test_wrong_asset_version_fails(self):
        gltf, bin_bytes = triangle_glb()
        gltf["asset"]["version"] = "1.0"
        report = self.check(gltf, bin_bytes)
        self.assertFalse(report.ok)
        self.assertTrue(any("asset.version" in e for e in report.errors))

    # Buffers and views

    def test_buffer_longer_than_bin_fails(self):
        gltf, bin_bytes = triangle_glb()
        gltf["buffers"][0]["byteLength"] = len(bin_bytes) + 100
        report = self.check(gltf, bin_bytes)
        self.assertTrue(any("exceeds BIN chunk" in e for e in report.errors))

    def test_buffer_view_overrun_fails(self):
        gltf, bin_bytes = triangle_glb()
        gltf["bufferViews"][0]["byteLength"] = 9999
        report = self.check(gltf, bin_bytes)
        self.assertTrue(any("bufferView 0" in e for e in report.errors))

    def test_accessor_overruns_view_fails(self):
        gltf, bin_bytes = triangle_glb()
        gltf["accessors"][0]["count"] = 30
        report = self.check(gltf, bin_bytes)
        self.assertTrue(any("accessor 0 needs" in e for e in report.errors))

    def test_external_buffer_missing_fails(self):
        gltf, _ = triangle_glb()
        gltf["buffers"] = [{"uri": "geom.bin", "byteLength": 42}]
        report = self.check(gltf)
        self.assertTrue(any("does not exist" in e for e in report.errors))

    def test_external_buffer_present_passes(self):
        gltf, bin_bytes = triangle_glb()
        with open(os.path.join(self.tmp.name, "geom.bin"), "wb") as handle:
            handle.write(bin_bytes)
        gltf["buffers"] = [{"uri": "geom.bin", "byteLength": len(bin_bytes)}]
        report = self.check(gltf)
        self.assertTrue(report.ok, report.errors)

    # Accessor min/max verification

    def test_wrong_min_fails(self):
        gltf, bin_bytes = triangle_glb()
        gltf["accessors"][0]["min"] = [0, 0, -5]
        report = self.check(gltf, bin_bytes)
        self.assertTrue(any("min[2]" in e for e in report.errors))

    def test_wrong_max_fails(self):
        gltf, bin_bytes = triangle_glb()
        gltf["accessors"][0]["max"] = [1, 2, 0]
        report = self.check(gltf, bin_bytes)
        self.assertTrue(any("max[1]" in e for e in report.errors))

    def test_min_max_wrong_length_fails(self):
        gltf, bin_bytes = triangle_glb()
        gltf["accessors"][0]["min"] = [0, 0]
        report = self.check(gltf, bin_bytes)
        self.assertTrue(any("must have 3 components" in e for e in report.errors))

    def test_interleaved_accessor_minmax_passes(self):
        # position (VEC3) and normal (VEC3) interleaved, stride 24
        verts = []
        for pos, nrm in [((0, 0, 0), (0, 0, 1)), ((2, 0, 0), (0, 0, 1)),
                         ((0, 3, 0), (0, 0, 1))]:
            verts.extend(pos)
            verts.extend(nrm)
        bin_bytes = struct.pack("<18f", *verts)
        gltf = {
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}}]}],
            "buffers": [{"byteLength": len(bin_bytes)}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0,
                             "byteLength": len(bin_bytes), "byteStride": 24}],
            "accessors": [
                {"bufferView": 0, "byteOffset": 0, "componentType": 5126,
                 "type": "VEC3", "count": 3, "min": [0, 0, 0], "max": [2, 3, 0]},
                {"bufferView": 0, "byteOffset": 12, "componentType": 5126,
                 "type": "VEC3", "count": 3, "min": [0, 0, 1], "max": [0, 0, 1]},
            ],
        }
        report = self.check(gltf, bin_bytes)
        self.assertTrue(report.ok, report.errors)

    # Meshes

    def test_missing_position_fails(self):
        gltf, bin_bytes = triangle_glb()
        gltf["meshes"][0]["primitives"][0]["attributes"] = {"NORMAL": 0}
        report = self.check(gltf, bin_bytes)
        self.assertTrue(any("no POSITION" in e for e in report.errors))

    def test_float_indices_fail(self):
        gltf, bin_bytes = triangle_glb()
        gltf["accessors"][1]["componentType"] = 5126
        report = self.check(gltf, bin_bytes)
        self.assertTrue(any("not an index type" in e for e in report.errors))

    def test_material_index_out_of_range_fails(self):
        gltf, bin_bytes = triangle_glb()
        gltf["meshes"][0]["primitives"][0]["material"] = 4
        report = self.check(gltf, bin_bytes)
        self.assertTrue(any("material" in e for e in report.errors))

    # Nodes and scenes

    def test_node_mesh_out_of_range_fails(self):
        gltf, bin_bytes = triangle_glb()
        gltf["nodes"][0]["mesh"] = 9
        report = self.check(gltf, bin_bytes)
        self.assertTrue(any("node 0 mesh" in e for e in report.errors))

    def test_node_cycle_fails(self):
        gltf, bin_bytes = triangle_glb()
        gltf["nodes"] = [{"children": [1]}, {"children": [0]}]
        gltf["scenes"] = [{"nodes": [0]}]
        report = self.check(gltf, bin_bytes)
        self.assertTrue(any("cycle" in e for e in report.errors))

    def test_scene_index_out_of_range_fails(self):
        gltf, bin_bytes = triangle_glb()
        gltf["scene"] = 7
        report = self.check(gltf, bin_bytes)
        self.assertTrue(any("scene index" in e or "scene " in e for e in report.errors))

    # Images

    def test_image_buffer_view_without_mimetype_fails(self):
        gltf, bin_bytes = triangle_glb()
        gltf["images"] = [{"bufferView": 0}]
        report = self.check(gltf, bin_bytes)
        self.assertTrue(any("mimeType" in e for e in report.errors))

    def test_image_uri_missing_file_fails(self):
        gltf, bin_bytes = triangle_glb()
        gltf["images"] = [{"uri": "texture.png"}]
        report = self.check(gltf, bin_bytes)
        self.assertTrue(any("texture.png" in e for e in report.errors))

    def test_image_embedded_buffer_view_passes(self):
        gltf, bin_bytes = triangle_glb()
        gltf["images"] = [{"bufferView": 0, "mimeType": "image/png"}]
        gltf["textures"] = [{"source": 0}]
        gltf["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
        report = self.check(gltf, bin_bytes)
        self.assertTrue(report.ok, report.errors)

    # Skins

    def _skin_glb(self, ibm_count):
        gltf, bin_bytes = triangle_glb()
        joints_bin = struct.pack("<16f", *([1.0] + [0.0] * 15)) * ibm_count
        bin2 = bin_bytes + pad4(joints_bin)
        gltf["buffers"][0]["byteLength"] = len(bin2)
        gltf["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(bin_bytes), "byteLength": len(pad4(joints_bin))})
        gltf["accessors"].append(
            {"bufferView": 2, "componentType": 5126, "type": "MAT4", "count": ibm_count})
        gltf["nodes"].append({"skin": 0})
        gltf["skins"] = [{"joints": [0, 1], "inverseBindMatrices": 2}]
        return gltf, bin2

    def test_skin_ibm_count_mismatch_fails(self):
        gltf, bin_bytes = self._skin_glb(1)
        report = self.check(gltf, bin_bytes)
        self.assertTrue(any("inverseBindMatrices count" in e for e in report.errors))

    def test_skin_valid_passes(self):
        gltf, bin_bytes = self._skin_glb(2)
        report = self.check(gltf, bin_bytes)
        self.assertTrue(report.ok, report.errors)

    # Animations

    def _anim_glb(self, out_count, interpolation=None):
        gltf, bin_bytes = triangle_glb()
        times = struct.pack("<2f", 0.0, 1.0) + b"\x00" * 4
        values = struct.pack("<%df" % (4 * out_count), *([0.0] * (4 * out_count)))
        bin2 = bin_bytes + times + values
        gltf["buffers"][0]["byteLength"] = len(bin2)
        gltf["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(bin_bytes), "byteLength": 8})
        gltf["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(bin_bytes) + 12,
             "byteLength": 16 * out_count})
        gltf["accessors"].append(
            {"bufferView": 2, "componentType": 5126, "type": "SCALAR", "count": 2})
        gltf["accessors"].append(
            {"bufferView": 3, "componentType": 5126, "type": "VEC4", "count": out_count})
        sampler = {"input": 2, "output": 3}
        if interpolation:
            sampler["interpolation"] = interpolation
        gltf["animations"] = [{
            "samplers": [sampler],
            "channels": [{"sampler": 0,
                          "target": {"node": 0, "path": "rotation"}}],
        }]
        return gltf, bin2

    def test_animation_count_mismatch_fails(self):
        gltf, bin_bytes = self._anim_glb(3)
        report = self.check(gltf, bin_bytes)
        self.assertTrue(any("output count" in e for e in report.errors))

    def test_animation_valid_passes(self):
        gltf, bin_bytes = self._anim_glb(2)
        report = self.check(gltf, bin_bytes)
        self.assertTrue(report.ok, report.errors)

    def test_animation_cubic_spline_factor_passes(self):
        gltf, bin_bytes = self._anim_glb(6, interpolation="CUBICSPLINE")
        report = self.check(gltf, bin_bytes)
        self.assertTrue(report.ok, report.errors)

    # CLI behaviour

    def test_cli_exit_codes(self):
        gltf, bin_bytes = triangle_glb()
        good = self.write_glb(gltf, bin_bytes, name="good.glb")
        self.assertEqual(glb_doctor.main([good]), 0)
        gltf["accessors"][0]["min"] = [9, 9, 9]
        bad = self.write_glb(gltf, bin_bytes, name="bad.glb")
        self.assertEqual(glb_doctor.main([bad]), 1)
        junk = os.path.join(self.tmp.name, "junk.glb")
        with open(junk, "wb") as handle:
            handle.write(b"not a glb at all........")
        self.assertEqual(glb_doctor.main([junk]), 2)

    def test_cli_json_output(self):
        gltf, bin_bytes = triangle_glb()
        good = self.write_glb(gltf, bin_bytes)
        out = os.path.join(self.tmp.name, "report.json")
        self.assertEqual(glb_doctor.main([good, "-o", out]), 0)
        with open(out, encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertEqual(payload["summary"], {"total": 1, "ok": 1, "failed": 0})

    def test_cli_folder_scan(self):
        gltf, bin_bytes = triangle_glb()
        self.write_glb(gltf, bin_bytes, name="a.glb")
        self.write_glb(gltf, bin_bytes, name="b.glb")
        with open(os.path.join(self.tmp.name, "notes.txt"), "w") as handle:
            handle.write("ignored")
        self.assertEqual(glb_doctor.main([self.tmp.name]), 0)
        paths = glb_doctor.collect_paths([self.tmp.name], recursive=False)
        self.assertEqual(len(paths), 2)


if __name__ == "__main__":
    unittest.main()
