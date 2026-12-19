# glb-doctor

A small command-line health check for GLB (binary glTF) files. Point it
at one file, a list of files, or a whole folder, and it validates the
GLB container and the scene graph inside it, before your engine, viewer,
or marketplace upload finds the problems the hard way.

Standard library only. No dependencies, nothing to install.

## What it checks

Container level (a failure here means the file is not a readable GLB):

- header magic, version, and declared length against the real file size
- chunk layout: JSON chunk first, chunk lengths a multiple of 4, no
  chunk overrunning the end of the file, at most one BIN chunk
- the JSON chunk actually parses, and `asset.version` is `2.0`

Buffers and data:

- buffer 0 fits inside the BIN chunk; external buffer files exist next
  to the GLB and are at least as large as their declared `byteLength`
- every bufferView range stays inside its buffer, `byteStride` is sane
- every accessor fits inside its bufferView, accounting for stride
- declared accessor `min`/`max` match the values actually stored in the
  file, for float accessors whose data lives in the BIN chunk
  (interleaved attributes included)

Scene graph references:

- meshes: every primitive has a POSITION attribute, index accessors use
  an index component type, material and morph target indices are valid
- nodes, scenes: mesh, skin, camera, child, and scene node indices are
  in range, and the node graph has no cycles
- images: bufferView images carry a `mimeType`, external image files
  exist next to the GLB; texture, sampler, and material texture indices
  are in range
- skins: joint indices are valid, and the inverse bind matrices accessor
  count matches the joint count
- animations: sampler input/output indices are valid, and output counts
  match input counts (times 3 for CUBICSPLINE)

It also prints a summary per file: mesh, node, accessor, skin, and
animation counts, an estimated triangle count, and the file size.

A file **fails** if any check fails. The exit code is `0` when
everything passes, `1` when any file fails a check, and `2` on usage or
load errors, so it drops straight into scripts and CI.

## Usage

```bash
# one file, human-readable summary
python3 glb_doctor.py model.glb

# several files
python3 glb_doctor.py avatar.glb prop.glb scene.glb

# a whole folder (add -r to recurse into subfolders)
python3 glb_doctor.py ./models/
python3 glb_doctor.py -r ./models/

# machine-readable output
python3 glb_doctor.py --json model.glb
python3 glb_doctor.py ./models/ -o report.json
```

Example output:

```text
[OK  ] avatar.glb
       meshes=3 nodes=12 accessors=18 skins=1 animations=2 triangles~48210 size=1832204 bytes
[FAIL] prop.glb
       meshes=1 nodes=2 accessors=4 skins=0 animations=0 triangles~812 size=40211 bytes
       ! accessor 2 min[1] is 0.0 but the data minimum is -0.25
       ! skin 0 inverseBindMatrices count 17 does not match 18 joints
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

34 tests, all passing. The suite builds small synthetic GLB files in
memory (a valid one-triangle model, a skinned model, an animated model,
an interleaved-attribute model) and then breaks them one way at a time:
bad magic, truncation, buffer and accessor overruns, wrong min/max,
float indices, node cycles, missing external files, skin and animation
count mismatches, and the CLI exit codes and JSON output.

## Tested envelope

- Python 3.10 or newer, standard library only
- GLB format version 2 with glTF 2.0 JSON, single or multi mesh,
  skinned and animated files
- min/max verification covers float accessors stored in the BIN chunk;
  accessors in external buffers, sparse accessors, and integer
  accessors are bounds-checked but their values are not re-read
- This is a structural validator, not a renderer: it does not check
  that normals are correct, that weights sum to 1, that textures decode
  as images, or that a file passes the official glTF validator. It
  catches the container and bookkeeping errors that make loaders fail
  or silently misread a model.

## License

MIT. See LICENSE.
