"""Write the small demo/test models used by the web API test and the gallery:
web/public/models/blocks.gltf (+ blocks.bin, external buffer) and blocks.glb (same scene).
A white floor, a red box, a gold metal box and a glossy blue box. Run from anywhere."""
import json, os, struct

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../web/public/models")


def box(cx, cy, cz, sx, sy, sz):
    p, n, idx = [], [], []
    faces = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
             ((0, 1, 0), (0, 0, 1), (1, 0, 0)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
             ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (0, 1, 0), (1, 0, 0))]
    for nn, u, v in faces:
        base = len(p)
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            q = [nn[i] + a * u[i] + b * v[i] for i in range(3)]
            p.append((cx + q[0] * sx, cy + q[1] * sy, cz + q[2] * sz))
            n.append(nn)
        # counter-clockwise seen from outside
        cr = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        if sum(cr[i] * nn[i] for i in range(3)) > 0:
            idx += [base, base + 1, base + 2, base, base + 2, base + 3]
        else:
            idx += [base, base + 2, base + 1, base, base + 3, base + 2]
    return p, n, idx


meshes = [
    (box(0, -0.05, 0, 3, 0.05, 3), 0),        # floor
    (box(-0.9, 0.4, 0.2, 0.4, 0.4, 0.4), 1),  # red diffuse
    (box(0.1, 0.3, -0.4, 0.3, 0.3, 0.3), 2),  # gold metal
    (box(0.9, 0.25, 0.4, 0.25, 0.25, 0.25), 3),  # blue glossy
]
materials = [
    {"name": "floor", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.8, 0.8, 1], "metallicFactor": 0, "roughnessFactor": 0.9}},
    {"name": "red", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.1, 0.08, 1], "metallicFactor": 0, "roughnessFactor": 0.8}},
    {"name": "gold", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 0.77, 0.34, 1], "metallicFactor": 1, "roughnessFactor": 0.25}},
    {"name": "blue", "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.25, 0.8, 1], "metallicFactor": 0, "roughnessFactor": 0.15}},
]
bin_, views, accs, gmeshes = bytearray(), [], [], []
for (p, n, idx), mat in meshes:
    prim = {}
    for name, data, fmt, kind in (("POSITION", p, "3f", "VEC3"), ("NORMAL", n, "3f", "VEC3")):
        off = len(bin_)
        for v in data:
            bin_ += struct.pack("<" + fmt, *v)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(bin_) - off})
        acc = {"bufferView": len(views) - 1, "componentType": 5126, "count": len(data), "type": kind}
        if name == "POSITION":
            acc["min"] = [min(v[i] for v in data) for i in range(3)]
            acc["max"] = [max(v[i] for v in data) for i in range(3)]
        accs.append(acc)
        prim.setdefault("attributes", {})[name] = len(accs) - 1
    off = len(bin_)
    bin_ += struct.pack("<%dI" % len(idx), *idx)
    views.append({"buffer": 0, "byteOffset": off, "byteLength": len(bin_) - off})
    accs.append({"bufferView": len(views) - 1, "componentType": 5125, "count": len(idx), "type": "SCALAR"})
    prim["indices"] = len(accs) - 1
    prim["material"] = mat
    gmeshes.append({"primitives": [prim]})

doc = {
    "asset": {"version": "2.0", "generator": "glint make_demo_models.py"},
    "scene": 0, "scenes": [{"nodes": list(range(len(gmeshes)))}],
    "nodes": [{"mesh": i} for i in range(len(gmeshes))],
    "meshes": gmeshes, "materials": materials, "accessors": accs, "bufferViews": views,
    "buffers": [{"uri": "blocks.bin", "byteLength": len(bin_)}],
}
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "blocks.bin"), "wb").write(bin_)
open(os.path.join(OUT, "blocks.gltf"), "w").write(json.dumps(doc, indent=1))
# GLB: same document, buffer embedded.
doc["buffers"] = [{"byteLength": len(bin_)}]
j = json.dumps(doc, separators=(",", ":")).encode()
j += b" " * ((4 - len(j) % 4) % 4)
b = bytes(bin_) + b"\0" * ((4 - len(bin_) % 4) % 4)
glb = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(j) + 8 + len(b)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(b), 0x004E4942) + b
open(os.path.join(OUT, "blocks.glb"), "wb").write(glb)
print("wrote", OUT, len(bin_), "bytes of geometry")
