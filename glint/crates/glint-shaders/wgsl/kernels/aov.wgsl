// kernels/aov.wgsl
// M5 auxiliary buffers: one primary-visibility ray per pixel (pixel centre, no jitter, so the
// guides align with the accumulation grid). Per pixel it writes
//   aov_albedo[i] = (albedo.rgb, 1 on a hit, 0 on a miss)
//   aov_normal[i] = (shading normal.xyz, hit distance; 1e4 on a miss)
// Smooth glass is followed through, so the guides describe what the pixel actually sees behind it:
// the primary ray is traced through up to MAX_GLASS_BOUNCES glass interfaces (deterministic: the
// dominant Fresnel branch, refraction below 0.5, reflection otherwise and on total internal
// reflection), and the guides come from the first non-glass surface. Depth is the total path
// length. Scenes without glass are unchanged.
// The accumulation buffer is not touched. Guides follow Schied et al. 2017 (SVGF, §3).
// Inputs: common/trace.wgsl bindings 0..5, 8..12, 14, 16 (scene, textures, sampler);
//         @6 aov_albedo and @7 aov_normal (read-write).

#include "common/trace.wgsl"

@group(0) @binding(6) var<storage, read_write> aov_albedo: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> aov_normal: array<vec4<f32>>;

// Guide configuration (binding 17). glass != 0 traces the guides through smooth glass.
struct AovConfig {
    glass: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}
@group(0) @binding(17) var<uniform> aov_cfg: AovConfig;

const MAX_GLASS_BOUNCES: u32 = 8u;
const GUIDE_EPS: f32 = 1e-4;

struct Guide {
    albedo: vec3<f32>,
    normal: vec3<f32>,
    depth: f32,
}

// Guides for the surface seen along a primary ray, looking through smooth glass.
fn trace_guide(origin: vec3<f32>, dir0: vec3<f32>) -> Guide {
    var o = origin;
    var d = dir0;
    var travelled = 0.0;
    var hit = intersect_scene(o, d, T_MAX);
    let max_bounces = select(0u, MAX_GLASS_BOUNCES, aov_cfg.glass != 0u);
    for (var b = 0u; b <= MAX_GLASS_BOUNCES; b++) {
        if (hit.kind == KIND_MISS) {
            return Guide(vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), 1e4);
        }
        let p = o + d * hit.t;
        let ng = hit_normal(hit, p);
        let lod = texture_lod(hit, p, ng, d);
        let mat = material_at(hit, p, lod);
        if (mat.transmission <= 0.5 || b == max_bounces) {
            return Guide(mat.albedo, shading_normal(hit, p, ng), travelled + hit.t);
        }
        // Glass interface. n faces against the incoming ray; eta = n_incident / n_transmitted.
        let front = dot(ng, d) < 0.0;
        let n = select(-ng, ng, front);
        let eta = select(mat.ior, 1.0 / mat.ior, front);
        let cos_i = clamp(-dot(d, n), 0.0, 1.0);
        let r = (mat.ior - 1.0) / (mat.ior + 1.0);
        let r0 = r * r;
        let fresnel = r0 + (1.0 - r0) * pow(1.0 - cos_i, 5.0);
        var nd = reflect(d, n);
        if (fresnel < 0.5) {
            let rr = refract(d, n, eta);
            if (dot(rr, rr) > 0.5) {
                nd = rr;
            }
        }
        travelled += hit.t;
        let side = select(-ng, ng, dot(nd, ng) > 0.0);
        o = p + side * GUIDE_EPS;
        d = normalize(nd);
        hit = intersect_scene(o, d, T_MAX);
    }
    // Unreachable: the loop returns on its last iteration.
    return Guide(vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), 1e4);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let pixel = gid.y * params.width + gid.x;
    let ndc = vec2<f32>(
        (f32(gid.x) + 0.5) / f32(params.width) * 2.0 - 1.0,
        1.0 - (f32(gid.y) + 0.5) / f32(params.height) * 2.0,
    );
    let dir = normalize(
        camera.forward
        + camera.right * (ndc.x * camera.aspect * camera.tan_half_fov)
        + camera.up * (ndc.y * camera.tan_half_fov),
    );
    let g = trace_guide(camera.origin, dir);
    let hit_flag = select(0.0, 1.0, g.depth < 1e4);
    aov_albedo[pixel] = vec4<f32>(g.albedo, hit_flag);
    aov_normal[pixel] = vec4<f32>(g.normal, g.depth);
}
