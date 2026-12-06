// common/trace.wgsl
// Scene buffers and ray/scene intersection: a two-level BVH (TLAS over instances,
// BLAS per prototype, static geometry is instance 0) and spheres. CPU twins:
// glint_core::intersect and glint_core::scene::Scene::to_gpu (checked by GPU tests).
//
// Inputs (group 0): @1 camera, @2 BVH nodes, @3 triangles, @4 aux (spheres, instances),
//   @5 materials; @0 PathParams is declared by the including kernel.
// Outputs: `Hit` records. Invariants:
//   * BVH layout: interior node => children `left_first`, `left_first + 1`;
//     leaf (count > 0) => triangles left_first ..< left_first + count.
//   * Traversal stack depth is TRACE_STACK_SIZE; builders must keep the tree
//     shallower (SAH trees over 10^6 triangles are ~40 deep).
// PathParams is 80 bytes (glint_core::gpu_types::PathParams).
// Sources: Möller & Trumbore, JGT 1997 (triangles); slab test, Kay & Kajiya 1986.

const T_MIN: f32 = 1e-5;
const T_MAX: f32 = 1e30;
const TRACE_STACK_SIZE: u32 = 64u;
// Must equal glint_core::settings::TEXTURE_SIZE_PX (checked by a test in glint-shaders).
const TEXTURE_SIZE: u32 = 1024u;
const KIND_MISS: u32 = 0u;
const KIND_TRIANGLE: u32 = 1u;
const KIND_SPHERE: u32 = 2u;
const NO_INSTANCE: u32 = 0xffffffffu;

struct CameraUniforms {
    origin: vec3<f32>,
    tan_half_fov: f32,
    right: vec3<f32>,
    aspect: f32,
    up: vec3<f32>,
    lens_radius: f32,
    forward: vec3<f32>,
    focus_dist: f32,
}

// A camera ray: origin and unit direction.
struct CameraRay {
    org: vec3<f32>,
    dir: vec3<f32>,
}

// Camera ray through the image point `ndc` (-1..1 on both axes). `lens` is a uniform 2D sample:
// a pinhole ignores it; a thin lens (lens_radius > 0) leaves from a point on the aperture disk
// and aims at the matching point of the focal plane, so only that plane is sharp.
fn camera_ray(camera: CameraUniforms, ndc: vec2<f32>, lens: vec2<f32>) -> CameraRay {
    let pinhole = normalize(
        camera.forward
        + camera.right * (ndc.x * camera.aspect * camera.tan_half_fov)
        + camera.up * (ndc.y * camera.tan_half_fov),
    );
    if (camera.lens_radius <= 0.0) {
        return CameraRay(camera.origin, pinhole);
    }
    // The point on the focal plane that the pinhole ray meets (its depth is focus_dist).
    let focus = camera.origin + pinhole * (camera.focus_dist / dot(pinhole, camera.forward));
    // A uniform point on the aperture disk.
    let r = camera.lens_radius * sqrt(lens.x);
    let a = 6.283185307 * lens.y;
    let org = camera.origin + (camera.right * cos(a) + camera.up * sin(a)) * r;
    return CameraRay(org, normalize(focus - org));
}

struct GpuBvhNode {
    bmin: vec3<f32>,
    left_first: u32,
    bmax: vec3<f32>,
    count: u32,
}

struct GpuTriangle {
    v0: vec3<f32>,
    material: u32,
    e1: vec3<f32>,
    _p0: u32,
    e2: vec3<f32>,
    _p1: u32,
}

// Principled material; CPU twin glint_core::gpu_types::GpuMaterial (48 bytes).
// base_tex / mr_tex are layers of the base-colour / metallic-roughness arrays, -1 = none.
struct GpuMaterial {
    albedo: vec3<f32>,
    metallic: f32,
    emission: vec3<f32>,
    roughness: f32,
    specular: f32,
    base_tex: i32,
    mr_tex: i32,
    normal_tex: i32,
    emissive_tex: i32,
    ior: f32,
    transmission: f32,
    cauchy_b: f32,
}

// Per-corner vertex attributes (3 per triangle); CPU twin glint_core::gpu_types::VertexAttr (32 bytes).
struct VertexAttr {
    n: vec3<f32>,
    u: f32,
    v: vec2<f32>,
    _p: vec2<f32>,
    tan: vec4<f32>,
}

struct PathParams {
    width: u32,
    height: u32,
    frame_index: u32,
    seed: u32,
    tile_x: u32,
    tile_y: u32,
    tile_w: u32,
    tile_h: u32,
    max_bounces: u32,
    rr_start_bounce: u32,
    sphere_count: u32,
    tri_count: u32,
    env: vec3<f32>,
    flags: u32,
    emitter_count: u32,
    light_area: f32,
    env_prob: f32,
    _p1: u32,
}

const FLAG_USE_BVH: u32 = 1u;
const FLAG_NEE: u32 = 2u;
const FLAG_SOBOL: u32 = 4u;
const FLAG_ENVMAP: u32 = 8u;
const FLAG_SPECTRAL: u32 = 16u;
const FLAG_MNEE: u32 = 32u;

@group(0) @binding(0) var<uniform> params: PathParams;
@group(0) @binding(1) var<uniform> camera: CameraUniforms;
@group(0) @binding(2) var<storage, read> bvh_nodes: array<GpuBvhNode>;
@group(0) @binding(3) var<storage, read> triangles: array<GpuTriangle>;
// Spheres and instance records (see glint_core::scene::Scene::to_gpu for the layout).
@group(0) @binding(4) var<storage, read> aux: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> materials: array<GpuMaterial>;
@group(0) @binding(8) var<storage, read> vattr: array<VertexAttr>;
@group(0) @binding(9) var base_tex: texture_2d_array<f32>;
@group(0) @binding(10) var mr_tex: texture_2d_array<f32>;
@group(0) @binding(11) var tex_sampler: sampler;
@group(0) @binding(12) var normal_tex: texture_2d_array<f32>;
@group(0) @binding(14) var emissive_tex: texture_2d_array<f32>;
// Multiple-scattering tables (glint-core/src/ms.rs), 1056 floats in vec4 entries.
@group(0) @binding(13) var<uniform> ms_table: array<vec4<f32>, 264>;
// Environment map floats (EnvMap::to_floats); a 1-element dummy without a map.
@group(0) @binding(16) var<storage, read> envmap: array<vec4<f32>>;

struct Hit {
    t: f32,
    kind: u32,
    index: u32,
    material: u32,
    // Instance index of a triangle hit (NO_INSTANCE = identity, used by the brute-force path and spheres).
    inst: u32,
}

// Distance to the triangle, or T_MAX on miss. Two-sided.
fn intersect_triangle(o: vec3<f32>, d: vec3<f32>, tri: GpuTriangle, tmax: f32) -> f32 {
    let p = cross(d, tri.e2);
    let det = dot(tri.e1, p);
    if (abs(det) < 1e-12) {
        return T_MAX;
    }
    let inv = 1.0 / det;
    let s = o - tri.v0;
    let u = dot(s, p) * inv;
    if (u < 0.0 || u > 1.0) {
        return T_MAX;
    }
    let q = cross(s, tri.e1);
    let v = dot(d, q) * inv;
    if (v < 0.0 || u + v > 1.0) {
        return T_MAX;
    }
    let t = dot(tri.e2, q) * inv;
    if (t > T_MIN && t < tmax) {
        return t;
    }
    return T_MAX;
}

// Nearest hit distance in (T_MIN, tmax), or T_MAX; works from inside.
fn intersect_sphere(o: vec3<f32>, d: vec3<f32>, center: vec3<f32>, radius: f32, tmax: f32) -> f32 {
    let oc = o - center;
    let b = dot(oc, d);
    let c = dot(oc, oc) - radius * radius;
    let disc = b * b - c;
    if (disc < 0.0) {
        return T_MAX;
    }
    let sq = sqrt(disc);
    var t = -b - sq;
    if (t <= T_MIN) {
        t = -b + sq;
    }
    if (t > T_MIN && t < tmax) {
        return t;
    }
    return T_MAX;
}

// Slab test: entry distance (>= 0) if the box is hit before tmax, else T_MAX.
fn intersect_aabb(o: vec3<f32>, inv_d: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, tmax: f32) -> f32 {
    let a = (bmin - o) * inv_d;
    let b = (bmax - o) * inv_d;
    let tnear = max(max(min(a.x, b.x), min(a.y, b.y)), max(min(a.z, b.z), 0.0));
    let tfar = min(min(max(a.x, b.x), max(a.y, b.y)), min(max(a.z, b.z), tmax));
    if (tnear <= tfar) {
        return tnear;
    }
    return T_MAX;
}

// Closest hit with distance < tmax; `kind == KIND_MISS` if none.
fn intersect_scene(o: vec3<f32>, d: vec3<f32>, tmax: f32) -> Hit {
    var hit: Hit;
    hit.t = tmax;
    hit.kind = KIND_MISS;
    hit.index = 0u;
    hit.material = 0u;
    hit.inst = NO_INSTANCE;

    for (var i = 0u; i < params.sphere_count; i++) {
        let c = aux[1u + 2u * i];
        let t = intersect_sphere(o, d, c.xyz, c.w, hit.t);
        if (t < hit.t) {
            hit.t = t;
            hit.kind = KIND_SPHERE;
            hit.index = i;
            hit.material = u32(aux[2u + 2u * i].x);
        }
    }

    if (params.tri_count == 0u) {
        return hit;
    }
    if ((params.flags & FLAG_USE_BVH) == 0u) {
        // Validation path: every triangle at identity transform (not valid with instances).
        for (var i = 0u; i < params.tri_count; i++) {
            let t = intersect_triangle(o, d, triangles[i], hit.t);
            if (t < hit.t) {
                hit.t = t;
                hit.kind = KIND_TRIANGLE;
                hit.index = i;
                hit.material = triangles[i].material;
            }
        }
        return hit;
    }
    return intersect_tlas(o, d, hit);
}

// ---- Two-level traversal: TLAS over instances, BLAS per prototype -----------------------
// Instance i: base = 1 + 2·sphere_count + 7·i in aux. Rows 0..2 of the inverse transform
// (row r = (inv[0][r], inv[1][r], inv[2][r], inv[3][r])), columns 0..2 of the forward 3×3
// (for normals and tangents), and the prototype's BLAS root in .x of entry 6.

fn inst_base(i: u32) -> u32 {
    return 1u + 2u * params.sphere_count + 7u * i;
}

fn inst_root(i: u32) -> u32 {
    return u32(aux[inst_base(i) + 6u].x);
}

fn inst_to_local_point(i: u32, p: vec3<f32>) -> vec3<f32> {
    let b = inst_base(i);
    let r0 = aux[b];
    let r1 = aux[b + 1u];
    let r2 = aux[b + 2u];
    return vec3<f32>(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}

fn inst_to_local_dir(i: u32, d: vec3<f32>) -> vec3<f32> {
    let b = inst_base(i);
    return vec3<f32>(dot(aux[b].xyz, d), dot(aux[b + 1u].xyz, d), dot(aux[b + 2u].xyz, d));
}

// Forward 3×3 applied to a direction (not normalised).
fn inst_to_world_dir(i: u32, v: vec3<f32>) -> vec3<f32> {
    let b = inst_base(i);
    return aux[b + 3u].xyz * v.x + aux[b + 4u].xyz * v.y + aux[b + 5u].xyz * v.z;
}

// Normal transform: cofactor of the forward 3×3 (equals det·M⁻ᵀ). Not normalised.
fn inst_to_world_normal(i: u32, n: vec3<f32>) -> vec3<f32> {
    let b = inst_base(i);
    let a = aux[b + 3u].xyz;
    let c1 = aux[b + 4u].xyz;
    let c2 = aux[b + 5u].xyz;
    return cross(c1, c2) * n.x + cross(c2, a) * n.y + cross(a, c1) * n.z;
}

fn hit_to_local_point(hit: Hit, p: vec3<f32>) -> vec3<f32> {
    if (hit.inst == NO_INSTANCE) {
        return p;
    }
    return inst_to_local_point(hit.inst, p);
}

fn hit_to_world_dir(hit: Hit, v: vec3<f32>) -> vec3<f32> {
    if (hit.inst == NO_INSTANCE) {
        return v;
    }
    return inst_to_world_dir(hit.inst, v);
}

fn hit_to_world_normal(hit: Hit, n: vec3<f32>) -> vec3<f32> {
    if (hit.inst == NO_INSTANCE) {
        return n;
    }
    return inst_to_world_normal(hit.inst, n);
}

// Closest triangle hit in one prototype's BLAS, for a ray given in its local frame.
fn intersect_blas(root: u32, o: vec3<f32>, d: vec3<f32>, inst: u32, hit_in: Hit) -> Hit {
    var hit = hit_in;
    let safe_d = select(d, vec3<f32>(1e-30), abs(d) < vec3<f32>(1e-30));
    let inv_d = 1.0 / safe_d;
    var stack: array<u32, TRACE_STACK_SIZE>;
    var sp = 1u;
    stack[0] = root;
    while (sp > 0u) {
        sp = sp - 1u;
        let node = bvh_nodes[stack[sp]];
        if (node.count > 0u) {
            for (var k = 0u; k < node.count; k++) {
                let idx = node.left_first + k;
                let t = intersect_triangle(o, d, triangles[idx], hit.t);
                if (t < hit.t) {
                    hit.t = t;
                    hit.kind = KIND_TRIANGLE;
                    hit.index = idx;
                    hit.material = triangles[idx].material;
                    hit.inst = inst;
                }
            }
        } else {
            let l = node.left_first;
            let ln = bvh_nodes[l];
            let rn = bvh_nodes[l + 1u];
            let tl = intersect_aabb(o, inv_d, ln.bmin, ln.bmax, hit.t);
            let tr = intersect_aabb(o, inv_d, rn.bmin, rn.bmax, hit.t);
            // Push far first so the near child is popped first.
            if (tl <= tr) {
                if (tr < T_MAX) { stack[sp] = l + 1u; sp = sp + 1u; }
                if (tl < T_MAX) { stack[sp] = l; sp = sp + 1u; }
            } else {
                if (tl < T_MAX) { stack[sp] = l; sp = sp + 1u; }
                if (tr < T_MAX) { stack[sp] = l + 1u; sp = sp + 1u; }
            }
        }
    }
    return hit;
}

// Closest triangle hit over all instances (TLAS leaves hold one instance each).
fn intersect_tlas(o: vec3<f32>, d: vec3<f32>, hit_in: Hit) -> Hit {
    var hit = hit_in;
    if (u32(aux[0].y) == 0u) {
        return hit;
    }
    let safe_d = select(d, vec3<f32>(1e-30), abs(d) < vec3<f32>(1e-30));
    let inv_d = 1.0 / safe_d;
    var stack: array<u32, TRACE_STACK_SIZE>;
    var sp = 1u;
    stack[0] = u32(aux[0].x);
    while (sp > 0u) {
        sp = sp - 1u;
        let node = bvh_nodes[stack[sp]];
        if (node.count > 0u) {
            let inst = node.left_first;
            hit = intersect_blas(inst_root(inst), inst_to_local_point(inst, o), inst_to_local_dir(inst, d), inst, hit);
        } else {
            let l = node.left_first;
            let ln = bvh_nodes[l];
            let rn = bvh_nodes[l + 1u];
            let tl = intersect_aabb(o, inv_d, ln.bmin, ln.bmax, hit.t);
            let tr = intersect_aabb(o, inv_d, rn.bmin, rn.bmax, hit.t);
            if (tl <= tr) {
                if (tr < T_MAX) { stack[sp] = l + 1u; sp = sp + 1u; }
                if (tl < T_MAX) { stack[sp] = l; sp = sp + 1u; }
            } else {
                if (tl < T_MAX) { stack[sp] = l; sp = sp + 1u; }
                if (tr < T_MAX) { stack[sp] = l + 1u; sp = sp + 1u; }
            }
        }
    }
    return hit;
}

// Geometric unit normal at the hit point `p` (triangle: front side by winding).
fn hit_normal(hit: Hit, p: vec3<f32>) -> vec3<f32> {
    if (hit.kind == KIND_SPHERE) {
        let s = aux[1u + 2u * hit.index];
        return (p - s.xyz) / s.w;
    }
    let tri = triangles[hit.index];
    return normalize(hit_to_world_normal(hit, cross(tri.e1, tri.e2)));
}

// Barycentric coordinates (1 - b1 - b2, b1, b2) of point p on triangle hit.index.
fn triangle_barycentrics(hit: Hit, p: vec3<f32>) -> vec3<f32> {
    let tri = triangles[hit.index];
    let w = hit_to_local_point(hit, p) - tri.v0;
    let d00 = dot(tri.e1, tri.e1);
    let d01 = dot(tri.e1, tri.e2);
    let d11 = dot(tri.e2, tri.e2);
    let d20 = dot(w, tri.e1);
    let d21 = dot(w, tri.e2);
    let denom = d00 * d11 - d01 * d01;
    let b1 = (d11 * d20 - d01 * d21) / denom;
    let b2 = (d00 * d21 - d01 * d20) / denom;
    return vec3<f32>(1.0 - b1 - b2, b1, b2);
}

// Interpolated shading normal, on the same side as the geometric normal `ng`.
// Spheres and degenerate interpolations return `ng`.
fn shading_normal(hit: Hit, p: vec3<f32>, ng: vec3<f32>) -> vec3<f32> {
    if (hit.kind != KIND_TRIANGLE) {
        return ng;
    }
    let b = triangle_barycentrics(hit, p);
    let a0 = vattr[3u * hit.index];
    let a1 = vattr[3u * hit.index + 1u];
    let a2 = vattr[3u * hit.index + 2u];
    let ns = hit_to_world_normal(hit, b.x * a0.n + b.y * a1.n + b.z * a2.n);
    if (dot(ns, ns) < 1e-20) {
        return ng;
    }
    let n = normalize(ns);
    return select(-n, n, dot(n, ng) >= 0.0);
}

// Texture coordinates interpolated at p (zero for spheres and untextured triangles).
fn surface_uv(hit: Hit, p: vec3<f32>) -> vec2<f32> {
    if (hit.kind != KIND_TRIANGLE) {
        return vec2<f32>(0.0);
    }
    let b = triangle_barycentrics(hit, p);
    let a0 = vattr[3u * hit.index];
    let a1 = vattr[3u * hit.index + 1u];
    let a2 = vattr[3u * hit.index + 2u];
    return b.x * vec2<f32>(a0.u, a0.v.x) + b.y * vec2<f32>(a1.u, a1.v.x) + b.z * vec2<f32>(a2.u, a2.v.x);
}

// Material with its textures applied: base colour multiplies the factor;
// metallic-roughness: G = roughness, B = metallic (both multiply the factors).
// Mip level for a hit: texels per world unit (from the triangle's UV and world areas)
// times the pixel footprint at the hit distance. Compute shaders have no screen
// derivatives, so this stands in for them. Emission never uses it (see material_at).
fn texture_lod(hit: Hit, p: vec3<f32>, ng: vec3<f32>, dir: vec3<f32>) -> f32 {
    if (hit.kind != KIND_TRIANGLE) {
        return 0.0;
    }
    let tri = triangles[hit.index];
    let a0 = vattr[3u * hit.index];
    let a1 = vattr[3u * hit.index + 1u];
    let a2 = vattr[3u * hit.index + 2u];
    let uv0 = vec2<f32>(a0.u, a0.v.x);
    let duv1 = vec2<f32>(a1.u, a1.v.x) - uv0;
    let duv2 = vec2<f32>(a2.u, a2.v.x) - uv0;
    let uv_area = 0.5 * abs(duv1.x * duv2.y - duv2.x * duv1.y);
    // World-space edges (exact for affine instances): their cross product is the world area.
    let w1 = hit_to_world_dir(hit, tri.e1);
    let w2 = hit_to_world_dir(hit, tri.e2);
    let world_area = 0.5 * length(cross(w1, w2));
    if (uv_area <= 0.0 || world_area <= 0.0) {
        return 0.0;
    }
    let t = f32(TEXTURE_SIZE);
    let density = sqrt(uv_area * t * t / world_area);
    let pixel_angle = 2.0 * camera.tan_half_fov / f32(params.height);
    let footprint = hit.t * pixel_angle / max(abs(dot(ng, dir)), 0.2);
    return max(log2(max(density * footprint, 1.0)), 0.0);
}

fn material_at(hit: Hit, p: vec3<f32>, lod: f32) -> GpuMaterial {
    var m = materials[hit.material];
    if (hit.kind != KIND_TRIANGLE) {
        return m;
    }
    let uv = surface_uv(hit, p);
    if (m.base_tex >= 0) {
        m.albedo = m.albedo * textureSampleLevel(base_tex, tex_sampler, uv, m.base_tex, lod).rgb;
    }
    if (m.mr_tex >= 0) {
        let mr = textureSampleLevel(mr_tex, tex_sampler, uv, m.mr_tex, lod);
        m.roughness = m.roughness * mr.g;
        m.metallic = m.metallic * mr.b;
    }
    // Emission is always read at full resolution, so that NEE and BSDF hits on the
    // same emitter see the same radiance (an unbiased MIS estimator needs that).
    if (m.emissive_tex >= 0) {
        m.emission = m.emission * textureSampleLevel(emissive_tex, tex_sampler, uv, m.emissive_tex, 0.0).rgb;
    }
    return m;
}

// Emitted radiance at barycentric point w (weights of triangle `index`'s corners):
// the material emission, multiplied by the emissive texture at the interpolated uv.
fn emission_at_bary(index: u32, w: vec3<f32>, material: u32) -> vec3<f32> {
    var m = materials[material];
    if (m.emissive_tex >= 0) {
        let a0 = vattr[3u * index];
        let a1 = vattr[3u * index + 1u];
        let a2 = vattr[3u * index + 2u];
        let uv = w.x * vec2<f32>(a0.u, a0.v.x) + w.y * vec2<f32>(a1.u, a1.v.x) + w.z * vec2<f32>(a2.u, a2.v.x);
        m.emission = m.emission * textureSampleLevel(emissive_tex, tex_sampler, uv, m.emissive_tex, 0.0).rgb;
    }
    return m.emission;
}

// Tangent-space normal mapping (glTF convention: +y is "up" in the map, tangent
// from the UV gradient of the triangle). `ns` is the interpolated shading normal.
// Tangent frame is per triangle (flat); normal maps are applied only to triangles.
fn normal_mapped(hit: Hit, p: vec3<f32>, ns: vec3<f32>, mat: GpuMaterial, lod: f32) -> vec3<f32> {
    if (mat.normal_tex < 0 || hit.kind != KIND_TRIANGLE) {
        return ns;
    }
    let tri = triangles[hit.index];
    let a0 = vattr[3u * hit.index];
    let a1 = vattr[3u * hit.index + 1u];
    let a2 = vattr[3u * hit.index + 2u];
    var t: vec3<f32>;
    var b: vec3<f32>;
    if (a0.tan.w != 0.0) {
        // glTF TANGENT: interpolated tangent, bitangent = N × T scaled by the handedness.
        let bc = triangle_barycentrics(hit, p);
        let tl = bc.x * a0.tan.xyz + bc.y * a1.tan.xyz + bc.z * a2.tan.xyz;
        t = normalize(hit_to_world_dir(hit, tl) - ns * dot(ns, hit_to_world_dir(hit, tl)));
        b = cross(ns, t) * a0.tan.w;
    } else {
        // No tangent supplied: derive the frame from the UV gradient of the triangle.
        let uv0 = vec2<f32>(a0.u, a0.v.x);
        let duv1 = vec2<f32>(a1.u, a1.v.x) - uv0;
        let duv2 = vec2<f32>(a2.u, a2.v.x) - uv0;
        let det = duv1.x * duv2.y - duv2.x * duv1.y;
        if (abs(det) < 1e-12) {
            return ns;
        }
        let r = 1.0 / det;
        t = hit_to_world_dir(hit, (tri.e1 * duv2.y - tri.e2 * duv1.y) * r);
        b = hit_to_world_dir(hit, (tri.e2 * duv1.x - tri.e1 * duv2.x) * r);
        t = normalize(t - ns * dot(ns, t));
        b = normalize(b - ns * dot(ns, b) - t * dot(t, b));
    }
    let uv = surface_uv(hit, p);
    let c = textureSampleLevel(normal_tex, tex_sampler, uv, mat.normal_tex, lod).rgb * 2.0 - 1.0;
    return normalize(t * c.x + b * c.y + ns * c.z);
}

// ---- Environment map (glint_core::envmap; flat layout from EnvMap::to_floats) ----
// Header floats: [W, H, cdf_base, F]; texel k (k = j*W + i) at float 4 + 4k = (r, g, b, lum);
// marginal CDF at cdf_base (H+1 entries); conditional CDFs (W+1 per row) after it.
const PI_F: f32 = 3.14159265358979;

fn env_f(i: u32) -> f32 {
    return envmap[i >> 2u][i & 3u];
}

// Largest k < len-1 with cdf[base + k] <= u; mirrors glint_core::envmap::search.
fn env_search(base: u32, len: u32, u: f32) -> u32 {
    var lo = 0u;
    var hi = len - 1u;
    while (lo + 1u < hi) {
        let mid = (lo + hi) / 2u;
        if (env_f(base + mid) <= u) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn env_remap(u: f32, lo: f32, hi: f32) -> f32 {
    if (hi > lo) {
        return clamp((u - lo) / (hi - lo), 0.0, 0.999999);
    }
    return 0.0;
}

// Texel (i, j) containing direction d.
fn env_texel(d: vec3<f32>) -> vec2<u32> {
    let v = acos(clamp(d.y, -1.0, 1.0)) / PI_F;
    var u = atan2(d.z, d.x) / (2.0 * PI_F);
    if (u < 0.0) {
        u = u + 1.0;
    }
    u = min(u, 0.999999);
    let w = u32(env_f(0u));
    let h = u32(env_f(1u));
    return vec2<u32>(min(u32(u * f32(w)), w - 1u), min(u32(v * f32(h)), h - 1u));
}

fn env_radiance_at(i: u32, j: u32) -> vec3<f32> {
    let w = u32(env_f(0u));
    let k = 4u + 4u * (j * w + i);
    return vec3<f32>(env_f(k), env_f(k + 1u), env_f(k + 2u));
}

// Solid-angle density of env_sample in direction d.
fn env_pdf(d: vec3<f32>) -> f32 {
    let t = env_texel(d);
    let w = u32(env_f(0u));
    let lum = env_f(4u + 4u * (t.y * w + t.x) + 3u);
    return lum / (env_f(3u) * 2.0 * PI_F * PI_F);
}

fn env_dir_from_uv(u: f32, v: f32) -> vec3<f32> {
    let phi = 2.0 * PI_F * u;
    let theta = PI_F * v;
    let s = sin(theta);
    return vec3<f32>(s * cos(phi), cos(theta), s * sin(phi));
}

struct EnvSample {
    dir: vec3<f32>,
    pdf: f32,
    rgb: vec3<f32>,
}

// Importance-sample the map (piecewise constant over texels, weighted by lum·sinθ).
fn env_sample(u1: f32, u2: f32) -> EnvSample {
    let w = u32(env_f(0u));
    let h = u32(env_f(1u));
    let cdf = u32(env_f(2u));
    let j = min(env_search(cdf, h + 1u, u1), h - 1u);
    let eta = env_remap(u1, env_f(cdf + j), env_f(cdf + j + 1u));
    let row = cdf + (h + 1u) + j * (w + 1u);
    let i = min(env_search(row, w + 1u, u2), w - 1u);
    let xi = env_remap(u2, env_f(row + i), env_f(row + i + 1u));
    let u = (f32(i) + xi) / f32(w);
    let v = (f32(j) + eta) / f32(h);
    var out: EnvSample;
    out.dir = env_dir_from_uv(u, v);
    out.pdf = env_pdf(out.dir);
    out.rgb = env_radiance_at(i, j);
    return out;
}

