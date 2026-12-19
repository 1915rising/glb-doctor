#!/usr/bin/env python3
"""glb-doctor: a small command-line health check for GLB (binary glTF) files.

Point it at one file, a list of files, or a folder, and it validates the
GLB container and the glTF scene graph inside it: chunk layout, buffer
and accessor bounds, declared min/max against the actual data, index
references between nodes, meshes, skins, images and animations.

Standard library only. Exit code 0 when every file passes, 1 when any
file fails a check, 2 on usage or load errors, so it drops into scripts
and CI.

Usage:
    python3 glb_doctor.py model.glb
    python3 glb_doctor.py a.glb b.glb
    python3 glb_doctor.py ./models/ [-r]
    python3 glb_doctor.py --json model.glb
    python3 glb_doctor.py ./models/ -o report.json
"""

import argparse
import json
import math
import os
import struct
import sys

GLB_MAGIC = 0x46546C67  # "glTF"
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A  # "JSON"
CHUNK_BIN = 0x004E4942  # "BIN\0"

COMPONENT_SIZES = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
COMPONENT_FORMATS = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
TYPE_COUNTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4,
               "MAT2": 4, "MAT3": 9, "MAT4": 16}
INDEX_COMPONENT_TYPES = (5121, 5123, 5125)


class GlbError(Exception):
    """Raised when a file cannot be parsed as a GLB at all."""


def parse_glb(data):
    """Split raw bytes into (gltf_dict, bin_bytes_or_None).

    Raises GlbError on any container-level problem.
    """
    if len(data) < 12:
        raise GlbError("file is shorter than the 12 byte GLB header")
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        raise GlbError("bad magic: not a GLB file (expected 'glTF')")
    if version != GLB_VERSION:
        raise GlbError("unsupported GLB version %d (expected 2)" % version)
    if length != len(data):
        raise GlbError(
            "header length %d does not match file size %d" % (length, len(data)))

    offset = 12
    gltf = None
    bin_chunk = None
    chunk_index = 0
    while offset < len(data):
        if offset + 8 > len(data):
            raise GlbError("truncated chunk header at byte %d" % offset)
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        if chunk_length % 4 != 0:
            raise GlbError(
                "chunk %d length %d is not a multiple of 4" % (chunk_index, chunk_length))
        start = offset + 8
        end = start + chunk_length
        if end > len(data):
            raise GlbError("chunk %d overruns the end of the file" % chunk_index)
        payload = data[start:end]
        if chunk_index == 0 and chunk_type != CHUNK_JSON:
            raise GlbError("first chunk must be the JSON chunk")
        if chunk_type == CHUNK_JSON:
            if gltf is not None:
                raise GlbError("more than one JSON chunk")
            try:
                gltf = json.loads(payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise GlbError("JSON chunk does not parse: %s" % exc)
        elif chunk_type == CHUNK_BIN:
            if bin_chunk is not None:
                raise GlbError("more than one BIN chunk")
            bin_chunk = payload
        offset = end
        chunk_index += 1
    if gltf is None:
        raise GlbError("no JSON chunk found")
    if not isinstance(gltf, dict):
        raise GlbError("JSON chunk is not an object")
    return gltf, bin_chunk


def accessor_element_size(accessor):
    ctype = accessor.get("componentType")
    atype = accessor.get("type")
    if ctype not in COMPONENT_SIZES or atype not in TYPE_COUNTS:
        return None
    return COMPONENT_SIZES[ctype] * TYPE_COUNTS[atype]


def read_accessor_values(gltf, bin_chunk, accessor):
    """Return a flat list of numbers for a non-sparse accessor, or None
    when the data cannot be read (missing buffer, external buffer, or
    the accessor is sparse). Bounds problems raise ValueError."""
    if "sparse" in accessor:
        return None
    view_index = accessor.get("bufferView")
    if view_index is None:
        return None  # zero-filled accessor, nothing stored
    views = gltf.get("bufferViews", [])
    if not (0 <= view_index < len(views)):
        return None
    view = views[view_index]
    buffers = gltf.get("buffers", [])
    buffer_index = view.get("buffer", 0)
    if not (0 <= buffer_index < len(buffers)):
        return None
    if buffer_index != 0 or bin_chunk is None:
        return None  # external buffer: values not available locally
    ctype = accessor.get("componentType")
    atype = accessor.get("type")
    if ctype not in COMPONENT_FORMATS or atype not in TYPE_COUNTS:
        return None
    ncomp = TYPE_COUNTS[atype]
    count = accessor.get("count", 0)
    elem = COMPONENT_SIZES[ctype] * ncomp
    stride = view.get("byteStride") or elem
    base = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    fmt = "<" + COMPONENT_FORMATS[ctype] * ncomp
    values = []
    for i in range(count):
        pos = base + i * stride
        if pos + elem > len(bin_chunk):
            raise ValueError("accessor data overruns the BIN chunk")
        values.extend(struct.unpack_from(fmt, bin_chunk, pos))
    return values


class Report:
    def __init__(self, path):
        self.path = path
        self.errors = []
        self.warnings = []
        self.stats = {}

    @property
    def ok(self):
        return not self.errors

    def error(self, message):
        self.errors.append(message)

    def warn(self, message):
        self.warnings.append(message)


def _valid_index(report, kind, index, count):
    if not isinstance(index, int) or not (0 <= index < count):
        report.error("%s index %r is out of range (count %d)" % (kind, index, count))
        return False
    return True


def check_glb(path):
    """Validate one GLB file and return a Report."""
    report = Report(path)
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as exc:
        raise GlbError("cannot read file: %s" % exc)
    gltf, bin_chunk = parse_glb(data)
    base_dir = os.path.dirname(os.path.abspath(path))

    asset = gltf.get("asset", {})
    if asset.get("version") != "2.0":
        report.error("asset.version is %r, expected '2.0'" % asset.get("version"))

    buffers = gltf.get("buffers", [])
    views = gltf.get("bufferViews", [])
    accessors = gltf.get("accessors", [])
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])
    materials = gltf.get("materials", [])
    images = gltf.get("images", [])
    textures = gltf.get("textures", [])
    skins = gltf.get("skins", [])
    animations = gltf.get("animations", [])
    samplers = gltf.get("samplers", [])

    # Buffers
    if not buffers and bin_chunk is not None:
        report.warn("file has a BIN chunk but declares no buffers")
    for i, buf in enumerate(buffers):
        byte_length = buf.get("byteLength")
        if not isinstance(byte_length, int) or byte_length < 0:
            report.error("buffer %d has an invalid byteLength %r" % (i, byte_length))
            continue
        uri = buf.get("uri")
        if uri is None:
            if i != 0:
                report.error("buffer %d has no uri; only buffer 0 may use the BIN chunk" % i)
            elif bin_chunk is None:
                report.error("buffer 0 has no uri but the file has no BIN chunk")
            elif byte_length > len(bin_chunk):
                report.error(
                    "buffer 0 byteLength %d exceeds BIN chunk size %d"
                    % (byte_length, len(bin_chunk)))
        elif uri.startswith("data:"):
            pass  # embedded data URI: nothing on disk to check
        else:
            if os.path.isabs(uri) or ".." in uri.replace("\\", "/").split("/"):
                report.warn("buffer %d uri %r is not a plain relative path" % (i, uri))
            target = os.path.join(base_dir, uri)
            if not os.path.isfile(target):
                report.error("buffer %d uri %r does not exist next to the GLB" % (i, uri))
            elif os.path.getsize(target) < byte_length:
                report.error(
                    "buffer %d file %r is smaller than its byteLength %d"
                    % (i, uri, byte_length))

    # Buffer views
    for i, view in enumerate(views):
        buffer_index = view.get("buffer", 0)
        if not _valid_index(report, "bufferView %d buffer" % i, buffer_index, len(buffers)):
            continue
        start = view.get("byteOffset", 0)
        length = view.get("byteLength")
        limit = buffers[buffer_index].get("byteLength", 0)
        if not isinstance(length, int) or length < 0:
            report.error("bufferView %d has an invalid byteLength %r" % (i, length))
        elif start + length > limit:
            report.error(
                "bufferView %d range [%d, %d) exceeds buffer %d byteLength %d"
                % (i, start, start + length, buffer_index, limit))
        stride = view.get("byteStride")
        if stride is not None and not (4 <= stride <= 252 and stride % 4 == 0):
            report.error("bufferView %d byteStride %r is invalid" % (i, stride))

    # Accessors
    for i, acc in enumerate(accessors):
        ctype = acc.get("componentType")
        atype = acc.get("type")
        if ctype not in COMPONENT_SIZES:
            report.error("accessor %d has invalid componentType %r" % (i, ctype))
        if atype not in TYPE_COUNTS:
            report.error("accessor %d has invalid type %r" % (i, atype))
        count = acc.get("count")
        if not isinstance(count, int) or count < 0:
            report.error("accessor %d has an invalid count %r" % (i, count))
            continue
        for key in ("min", "max"):
            if key in acc:
                want = TYPE_COUNTS.get(atype, 0)
                if not isinstance(acc[key], list) or len(acc[key]) != want:
                    report.error(
                        "accessor %d %s must have %d components" % (i, key, want))
        if "sparse" in acc:
            continue
        view_index = acc.get("bufferView")
        if view_index is None:
            continue
        if not _valid_index(report, "accessor %d bufferView" % i, view_index, len(views)):
            continue
        elem = accessor_element_size(acc)
        if elem is None:
            continue
        view = views[view_index]
        stride = view.get("byteStride") or elem
        needed = acc.get("byteOffset", 0) + (stride * (count - 1) + elem if count else 0)
        if needed > view.get("byteLength", 0):
            report.error(
                "accessor %d needs %d bytes but bufferView %d is %d bytes"
                % (i, needed, view_index, view.get("byteLength", 0)))
        # Declared min/max against the actual stored values (float data only).
        if ctype == 5126 and ("min" in acc or "max" in acc):
            try:
                values = read_accessor_values(gltf, bin_chunk, acc)
            except ValueError as exc:
                report.error("accessor %d: %s" % (i, exc))
                values = None
            if values:
                ncomp = TYPE_COUNTS[atype]
                for c in range(ncomp):
                    column = values[c::ncomp]
                    actual_min, actual_max = min(column), max(column)
                    if "min" in acc and isinstance(acc["min"], list) and len(acc["min"]) == ncomp:
                        if not math.isclose(actual_min, acc["min"][c], rel_tol=1e-5, abs_tol=1e-6):
                            report.error(
                                "accessor %d min[%d] is %r but the data minimum is %r"
                                % (i, c, acc["min"][c], actual_min))
                    if "max" in acc and isinstance(acc["max"], list) and len(acc["max"]) == ncomp:
                        if not math.isclose(actual_max, acc["max"][c], rel_tol=1e-5, abs_tol=1e-6):
                            report.error(
                                "accessor %d max[%d] is %r but the data maximum is %r"
                                % (i, c, acc["max"][c], actual_max))

    # Meshes
    triangles = 0
    for i, mesh in enumerate(meshes):
        for j, prim in enumerate(mesh.get("primitives", [])):
            attributes = prim.get("attributes", {})
            if "POSITION" not in attributes:
                report.error("mesh %d primitive %d has no POSITION attribute" % (i, j))
            for name, acc_index in attributes.items():
                if _valid_index(report, "mesh %d primitive %d attribute %s" % (i, j, name),
                                acc_index, len(accessors)):
                    if name == "POSITION" and "indices" not in prim:
                        triangles += accessors[acc_index].get("count", 0) // 3
            if "indices" in prim:
                idx = prim["indices"]
                if _valid_index(report, "mesh %d primitive %d indices" % (i, j),
                                idx, len(accessors)):
                    acc = accessors[idx]
                    if acc.get("componentType") not in INDEX_COMPONENT_TYPES:
                        report.error(
                            "mesh %d primitive %d indices componentType %r is not an index type"
                            % (i, j, acc.get("componentType")))
                    if acc.get("type") != "SCALAR":
                        report.error(
                            "mesh %d primitive %d indices accessor type is %r, expected SCALAR"
                            % (i, j, acc.get("type")))
                    triangles += acc.get("count", 0) // 3
            if "material" in prim:
                _valid_index(report, "mesh %d primitive %d material" % (i, j),
                             prim["material"], len(materials))
            if "targets" in prim:
                for k, target in enumerate(prim["targets"]):
                    for name, acc_index in target.items():
                        _valid_index(
                            report,
                            "mesh %d primitive %d target %d attribute %s" % (i, j, k, name),
                            acc_index, len(accessors))

    # Nodes and scene graph
    for i, node in enumerate(nodes):
        if "mesh" in node:
            _valid_index(report, "node %d mesh" % i, node["mesh"], len(meshes))
        if "skin" in node:
            _valid_index(report, "node %d skin" % i, node["skin"], len(skins))
        if "camera" in node:
            _valid_index(report, "node %d camera" % i, node["camera"],
                         len(gltf.get("cameras", [])))
        for child in node.get("children", []):
            _valid_index(report, "node %d child" % i, child, len(nodes))
    scene_index = gltf.get("scene", 0)
    if scenes:
        _valid_index(report, "scene", scene_index, len(scenes))
    for i, scene in enumerate(scenes):
        for node_index in scene.get("nodes", []):
            _valid_index(report, "scene %d node" % i, node_index, len(nodes))
    cycle = _find_cycle(nodes)
    if cycle is not None:
        report.error("node graph has a cycle through node %d" % cycle)

    # Images and textures
    for i, image in enumerate(images):
        if "bufferView" in image:
            _valid_index(report, "image %d bufferView" % i, image["bufferView"], len(views))
            if "mimeType" not in image:
                report.error("image %d uses a bufferView but has no mimeType" % i)
        elif "uri" in image:
            uri = image["uri"]
            if not uri.startswith("data:"):
                target = os.path.join(base_dir, uri)
                if not os.path.isfile(target):
                    report.error("image %d uri %r does not exist next to the GLB" % (i, uri))
        else:
            report.error("image %d has neither uri nor bufferView" % i)
    for i, texture in enumerate(textures):
        if "source" in texture:
            _valid_index(report, "texture %d source" % i, texture["source"], len(images))
        if "sampler" in texture:
            _valid_index(report, "texture %d sampler" % i, texture["sampler"], len(samplers))
    for i, material in enumerate(materials):
        pbr = material.get("pbrMetallicRoughness", {})
        for key in ("baseColorTexture", "metallicRoughnessTexture"):
            if key in pbr:
                _valid_index(report, "material %d %s" % (i, key),
                             pbr[key].get("index"), len(textures))
        for key in ("normalTexture", "occlusionTexture", "emissiveTexture"):
            if key in material:
                _valid_index(report, "material %d %s" % (i, key),
                             material[key].get("index"), len(textures))

    # Skins
    for i, skin in enumerate(skins):
        joints = skin.get("joints", [])
        for joint in joints:
            _valid_index(report, "skin %d joint" % i, joint, len(nodes))
        if "inverseBindMatrices" in skin:
            ibm = skin["inverseBindMatrices"]
            if _valid_index(report, "skin %d inverseBindMatrices" % i, ibm, len(accessors)):
                if accessors[ibm].get("count") != len(joints):
                    report.error(
                        "skin %d inverseBindMatrices count %d does not match %d joints"
                        % (i, accessors[ibm].get("count"), len(joints)))
                if accessors[ibm].get("type") != "MAT4":
                    report.error("skin %d inverseBindMatrices type is not MAT4" % i)
        if "skeleton" in skin:
            _valid_index(report, "skin %d skeleton" % i, skin["skeleton"], len(nodes))

    # Animations
    for i, animation in enumerate(animations):
        anim_samplers = animation.get("samplers", [])
        for j, sampler in enumerate(anim_samplers):
            for key in ("input", "output"):
                _valid_index(report, "animation %d sampler %d %s" % (i, j, key),
                             sampler.get(key), len(accessors))
            inp, out = sampler.get("input"), sampler.get("output")
            if (isinstance(inp, int) and isinstance(out, int)
                    and 0 <= inp < len(accessors) and 0 <= out < len(accessors)):
                factor = 3 if sampler.get("interpolation") == "CUBICSPLINE" else 1
                if accessors[out].get("count") != accessors[inp].get("count", 0) * factor:
                    report.error(
                        "animation %d sampler %d output count %d does not match input count %d"
                        % (i, j, accessors[out].get("count"),
                           accessors[inp].get("count")))
        for j, channel in enumerate(animation.get("channels", [])):
            sampler_index = channel.get("sampler")
            _valid_index(report, "animation %d channel %d sampler" % (i, j),
                         sampler_index, len(anim_samplers))
            target_node = channel.get("target", {}).get("node")
            if target_node is not None:
                _valid_index(report, "animation %d channel %d target node" % (i, j),
                             target_node, len(nodes))

    report.stats = {
        "meshes": len(meshes),
        "nodes": len(nodes),
        "accessors": len(accessors),
        "buffers": len(buffers),
        "images": len(images),
        "skins": len(skins),
        "animations": len(animations),
        "triangles_estimate": triangles,
        "file_bytes": len(data),
    }
    return report


def _find_cycle(nodes):
    """Return a node index that participates in a children cycle, or None."""
    WHITE, GRAY, BLACK = 0, 1, 2
    color = [WHITE] * len(nodes)

    def visit(index):
        color[index] = GRAY
        for child in nodes[index].get("children", []):
            if not isinstance(child, int) or not (0 <= child < len(nodes)):
                continue
            if color[child] == GRAY:
                return child
            if color[child] == WHITE:
                found = visit(child)
                if found is not None:
                    return found
        color[index] = BLACK
        return None

    sys.setrecursionlimit(max(1000, len(nodes) * 4 + 100))
    for i in range(len(nodes)):
        if color[i] == WHITE:
            found = visit(i)
            if found is not None:
                return found
    return None


def collect_paths(inputs, recursive):
    paths = []
    for item in inputs:
        if os.path.isdir(item):
            if recursive:
                for root, _dirs, files in os.walk(item):
                    for name in sorted(files):
                        if name.lower().endswith(".glb"):
                            paths.append(os.path.join(root, name))
            else:
                for name in sorted(os.listdir(item)):
                    full = os.path.join(item, name)
                    if os.path.isfile(full) and name.lower().endswith(".glb"):
                        paths.append(full)
        else:
            paths.append(item)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Health check for GLB (binary glTF) files.")
    parser.add_argument("paths", nargs="+", help="GLB files or folders of GLB files")
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="recurse into subfolders")
    parser.add_argument("--json", action="store_true",
                        help="print the report as JSON")
    parser.add_argument("-o", "--output", help="write the JSON report to this file")
    args = parser.parse_args(argv)

    paths = collect_paths(args.paths, args.recursive)
    if not paths:
        print("no GLB files found", file=sys.stderr)
        return 2

    results = []
    any_fail = False
    any_error = False
    for path in paths:
        try:
            report = check_glb(path)
        except GlbError as exc:
            any_error = True
            results.append({"path": path, "ok": False, "fatal": str(exc),
                            "errors": [str(exc)], "warnings": [], "stats": {}})
            if not args.json and not args.output:
                print("[FAIL] %s" % path)
                print("       ! %s" % exc)
            continue
        if not report.ok:
            any_fail = True
        results.append({"path": path, "ok": report.ok, "errors": report.errors,
                        "warnings": report.warnings, "stats": report.stats})
        if not args.json and not args.output:
            status = "OK  " if report.ok else "FAIL"
            print("[%s] %s" % (status, path))
            s = report.stats
            print("       meshes=%d nodes=%d accessors=%d skins=%d animations=%d "
                  "triangles~%d size=%d bytes"
                  % (s["meshes"], s["nodes"], s["accessors"], s["skins"],
                     s["animations"], s["triangles_estimate"], s["file_bytes"]))
            for warning in report.warnings:
                print("       ~ %s" % warning)
            for error in report.errors:
                print("       ! %s" % error)

    if args.json or args.output:
        payload = {"files": results,
                   "summary": {"total": len(results),
                               "ok": sum(1 for r in results if r["ok"]),
                               "failed": sum(1 for r in results if not r["ok"])}}
        text = json.dumps(payload, indent=2)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as handle:
                handle.write(text + "\n")
        else:
            print(text)
    if any_error:
        return 2
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
