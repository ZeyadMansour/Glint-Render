// kernels/wavefront.wgsl
// Wavefront path tracer (M2): the same estimator as kernels/pathtrace.wgsl, split into
// passes over a queue of live paths. Each pass handles one bounce for every live path:
//   wf_init:      one camera path per pixel, queue A filled.
//   wf_prepare:   one thread; reads the live count and writes the indirect dispatch size.
//   wf_intersect: closest hit for each live path (indirect dispatch).
//   wf_shade:     emission, NEE (area and environment), BSDF sampling, Russian roulette
//                 (indirect dispatch). A surviving path is appended to the next queue with
//                 an atomic counter (compaction); a finished path adds its sample to accum.
// Path state lives in one structure per path (PathState); queues hold path indices.
// The operations and sampler-dimension order match pathtrace.wgsl exactly, so the two
// kernels must produce identical images (tests/validation.rs checks this).
//
// Bindings: 0..16 as in common/trace.wgsl (6 accum, 7 emitters), 17 paths, 18 queues,
// 19 counts (two live counters, then the indirect dispatch arguments at 4..6), 28 selector.

#include "common/rng.wgsl"
#include "common/trace.wgsl"
#include "common/bsdf.wgsl"
#include "common/spectral.wgsl"

struct GpuEmitter {
    tri: u32,
    area: f32,
    cdf: f32,
    _p0: u32,
}

struct PathState {
    org: vec3<f32>,
    bounce: u32,
    dir: vec3<f32>,
    pixel: u32,
    thr: vec3<f32>,
    dim: u32,
    rad: vec3<f32>,
    prev_pdf: f32,
    prev_pos: vec3<f32>,
    hit_t: f32,
    hit_kind: u32,
    hit_index: u32,
    hit_material: u32,
    hit_inst: u32,
    // Spectral state (FLAG_SPECTRAL); see pathtrace.wgsl for the meaning of each field.
    lam: vec4<f32>,
    tp: vec4<f32>,
    pre: vec4<f32>,
    post: vec4<f32>,
    wl: vec4<f32>,
    disp: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

struct Selector {
    cur: u32,
    next: u32,
    count: u32,
    _p: u32,
}

@group(0) @binding(6) var<storage, read_write> accum: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> emitters: array<GpuEmitter>;
@group(0) @binding(17) var<storage, read_write> paths: array<PathState>;
@group(0) @binding(18) var<storage, read_write> queues: array<u32>;
@group(0) @binding(19) var<storage, read_write> counts: array<atomic<u32>, 8>;
@group(0) @binding(28) var<uniform> sel: Selector;

const PI: f32 = 3.14159265358979;
// Must equal glint_core::settings::RAY_EPSILON.
const RAY_EPS: f32 = 1e-4;
const RR_MIN_PROB: f32 = 0.05;
const SHADOW_EPS: f32 = 1e-3;

fn mis_power(p: f32, q: f32) -> f32 {
    let p2 = p * p;
    return p2 / max(p2 + q * q, 1e-30);
}

fn tangent_of(n: vec3<f32>) -> vec3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
}

fn pick_emitter(u: f32, count: u32) -> u32 {
    var lo = 0u;
    var hi = count - 1u;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (emitters[mid].cdf < u) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn env_radiance_dir(d: vec3<f32>) -> vec3<f32> {
    let t = env_texel(d);
    return env_radiance_at(t.x, t.y);
}

@compute @workgroup_size(LINEAR_WORKGROUP_SIZE)
fn wf_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pixel = gid.x;
    if (pixel >= params.width * params.height) {
        return;
    }
    let px = pixel % params.width;
    let py = pixel / params.width;
    var rng = rng_init(pixel, params.frame_index, params.seed, (params.flags & FLAG_SOBOL) != 0u);
    let jx = rng_next(&rng);
    let jy = rng_next(&rng);
    let ndc = vec2<f32>(
        (f32(px) + jx) / f32(params.width) * 2.0 - 1.0,
        1.0 - (f32(py) + jy) / f32(params.height) * 2.0,
    );
    var s: PathState;
    s.lam = vec4<f32>(550.0);
    if ((params.flags & FLAG_SPECTRAL) != 0u) {
        s.lam = hero_wavelengths(rng_next(&rng));
    }
    s.tp = vec4<f32>(1.0);
    s.pre = vec4<f32>(0.0);
    s.post = vec4<f32>(0.0);
    s.wl = vec4<f32>(1.0);
    s.disp = 0u;
    var lens = vec2<f32>(0.5, 0.5);
    if (camera.lens_radius > 0.0) {
        lens = vec2<f32>(rng_next(&rng), rng_next(&rng));
    }
    let cam = camera_ray(camera, ndc, lens);
    s.dir = cam.dir;
    s.org = cam.org;
    s.bounce = 0u;
    s.pixel = pixel;
    s.dim = rng.dim;
    s.thr = vec3<f32>(1.0);
    s.rad = vec3<f32>(0.0);
    s.prev_pdf = 0.0;
    s.prev_pos = vec3<f32>(0.0);
    paths[pixel] = s;
    queues[pixel] = pixel;
    if (pixel == 0u) {
        atomicStore(&counts[0], params.width * params.height);
        atomicStore(&counts[1], 0u);
    }
}

@compute @workgroup_size(1)
fn wf_prepare() {
    let n = atomicLoad(&counts[sel.cur]);
    atomicStore(&counts[4], (n + LINEAR_WORKGROUP_SIZE - 1u) / LINEAR_WORKGROUP_SIZE);
    atomicStore(&counts[5], 1u);
    atomicStore(&counts[6], 1u);
}

@compute @workgroup_size(LINEAR_WORKGROUP_SIZE)
fn wf_intersect(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= atomicLoad(&counts[sel.cur])) {
        return;
    }
    let p = queues[sel.cur * params.width * params.height + gid.x];
    var s = paths[p];
    let hit = intersect_scene(s.org, s.dir, T_MAX);
    s.hit_t = hit.t;
    s.hit_kind = hit.kind;
    s.hit_index = hit.index;
    s.hit_material = hit.material;
    s.hit_inst = hit.inst;
    paths[p] = s;
}

// Route one radiance contribution (grey c, per-wavelength vertex factor m) to the path's
// spectral accumulators; see spec_add in pathtrace.wgsl.
fn spec_add_w(s: ptr<function, PathState>, c: f32, m: vec4<f32>) {
    let v = vec4<f32>(c) * (*s).tp * m;
    if ((*s).disp != 0u) {
        (*s).post += v * (*s).wl;
    } else {
        (*s).pre += v;
    }
}

// One bounce for one path. Returns true if the path continues.
fn shade_path(p: u32) -> bool {
    var s = paths[p];
    var rng = rng_init(s.pixel, params.frame_index, params.seed, (params.flags & FLAG_SOBOL) != 0u);
    rng.dim = s.dim;

    var hit: Hit;
    hit.t = s.hit_t;
    hit.kind = s.hit_kind;
    hit.index = s.hit_index;
    hit.material = s.hit_material;
    hit.inst = s.hit_inst;

    let nee_on = (params.flags & FLAG_NEE) != 0u;
    let env_map = (params.flags & FLAG_ENVMAP) != 0u;
    let spectral = (params.flags & FLAG_SPECTRAL) != 0u;
    let env_prob = params.env_prob;
    let area_on = nee_on && params.emitter_count > 0u && env_prob < 1.0;
    let env_on = nee_on && env_map && env_prob > 0.0;
    let bounce = s.bounce;
    var alive = true;

    if (hit.kind == KIND_MISS) {
        if (env_map) {
            var w = 1.0;
            if (env_on && bounce > 0u) {
                w = mis_power(s.prev_pdf, env_prob * env_pdf(s.dir));
            }
            s.rad += s.thr * env_radiance_dir(s.dir) * w;
            spec_add_w(&s, s.thr.x * env_radiance_dir(s.dir).x * w, vec4<f32>(1.0));
        } else {
            s.rad += s.thr * params.env;
            spec_add_w(&s, s.thr.x * params.env.x, vec4<f32>(1.0));
        }
        alive = false;
    } else {
        let p_hit = s.org + s.dir * hit.t;
        let ng = hit_normal(hit, p_hit);
        let lod = texture_lod(hit, p_hit, ng, s.dir);
        let mat_in = material_at(hit, p_hit, lod);
        var mat = mat_in;
        let front = dot(ng, s.dir) < 0.0;
        // Smooth glass is specular: no light sampling at this vertex.
        let glass = mat_in.transmission > 0.5;
        // Spectral mode: the albedo colour is applied per wavelength (af); the BSDF uses white.
        var af = vec4<f32>(1.0);
        if (spectral && !glass) {
            af = spec_factor(ratio_lookup(mat_in.albedo), s.lam);
            mat.albedo = vec3<f32>(1.0);
        }

        if (front && any(mat.emission > vec3<f32>(0.0))) {
            var w = 1.0;
            if (nee_on && bounce > 0u && hit.kind == KIND_TRIANGLE) {
                let d = p_hit - s.prev_pos;
                let dist2 = dot(d, d);
                let cos_l = max(abs(dot(ng, s.dir)), 1e-8);
                let p_light = (1.0 - env_prob) * dist2 / (cos_l * params.light_area);
                w = mis_power(s.prev_pdf, p_light);
            }
            s.rad += s.thr * mat.emission * w;
            spec_add_w(&s, s.thr.x * mat.emission.x * w, vec4<f32>(1.0));
        }

        if (bounce == params.max_bounces) {
            alive = false;
        } else {
            let ns = normal_mapped(hit, p_hit, shading_normal(hit, p_hit, ng), mat, lod);
            let n = select(-ns, ns, front);
            let t = tangent_of(n);
            let b = cross(n, t);
            let wo = vec3<f32>(dot(-s.dir, t), dot(-s.dir, b), dot(-s.dir, n));

            if (area_on && !glass) {
                let u = rng_next(&rng) * params.light_area;
                let ei = pick_emitter(u, params.emitter_count);
                let tri = triangles[emitters[ei].tri];
                let r1 = rng_next(&rng);
                let r2 = rng_next(&rng);
                let sq = sqrt(r1);
                let pl = tri.v0 + tri.e1 * (sq * (1.0 - r2)) + tri.e2 * (sq * r2);
                let nl = normalize(cross(tri.e1, tri.e2));
                let d = pl - p_hit;
                let dist2 = dot(d, d);
                let dist = sqrt(dist2);
                let wi_w = d / dist;
                let cos_l = dot(nl, -wi_w);
                let cos_s = dot(n, wi_w);
                if (cos_l > 0.0 && cos_s > 0.0 && dist > RAY_EPS) {
                    let sh = intersect_scene(p_hit + n * RAY_EPS, wi_w, dist * (1.0 - SHADOW_EPS));
                    if (sh.kind == KIND_MISS) {
                        let le = emission_at_bary(emitters[ei].tri, vec3<f32>(1.0 - sq, sq * (1.0 - r2), sq * r2), tri.material);
                        let wi = vec3<f32>(dot(wi_w, t), dot(wi_w, b), dot(wi_w, n));
                        let f = bsdf_eval(mat, wo, wi);
                        let p_light = (1.0 - env_prob) * dist2 / (cos_l * params.light_area);
                        let p_bsdf = bsdf_pdf(mat, wo, wi);
                        let c = s.thr * f * cos_s * le * mis_power(p_light, p_bsdf) / p_light;
                        s.rad += c;
                        spec_add_w(&s, s.thr.x * f.x * cos_s * le.x * mis_power(p_light, p_bsdf) / p_light, af);
                    }
                }
            }

            if (env_on && !glass) {
                let e1 = rng_next(&rng);
                let e2 = rng_next(&rng);
                let es = env_sample(e1, e2);
                let p_env = env_prob * es.pdf;
                let cos_s = dot(n, es.dir);
                if (p_env > 0.0 && cos_s > 0.0) {
                    let sh = intersect_scene(p_hit + n * RAY_EPS, es.dir, T_MAX);
                    if (sh.kind == KIND_MISS) {
                        let wi = vec3<f32>(dot(es.dir, t), dot(es.dir, b), dot(es.dir, n));
                        let f = bsdf_eval(mat, wo, wi);
                        let p_bsdf = bsdf_pdf(mat, wo, wi);
                        s.rad += s.thr * f * cos_s * es.rgb * mis_power(p_env, p_bsdf) / p_env;
                        spec_add_w(&s, s.thr.x * f.x * cos_s * es.rgb.x * mis_power(p_env, p_bsdf) / p_env, af);
                    }
                }
            }

            let u1 = rng_next(&rng);
            let u2 = rng_next(&rng);
            let uc = rng_next(&rng);
            var bs: BsdfSample;
            if (glass) {
                // Dispersion: the Cauchy index at the hero wavelength (spectral mode only).
                let dispersive = spectral && mat.cauchy_b > 0.0;
                let ior_eff = select(mat.ior, cauchy_ior(mat.ior, mat.cauchy_b, s.lam.x), dispersive);
                let eta = select(1.0 / ior_eff, ior_eff, front);
                bs = glass_sample(wo, eta, u1);
                // The first dispersive interaction keeps the hero wavelength only.
                if (dispersive && s.disp == 0u) {
                    s.disp = 1u;
                    s.wl = vec4<f32>(1.0, 0.0, 0.0, 0.0);
                }
            } else {
                bs = bsdf_sample(mat, wo, u1, u2, uc);
            }
            if (!bs.valid) {
                alive = false;
            } else {
                s.thr = s.thr * bs.f * abs(bs.wi.z) / bs.pdf;
                s.tp = s.tp * af;
                s.prev_pdf = select(bs.pdf, 1e15, glass);
                s.prev_pos = p_hit;
                s.dir = bs.wi.x * t + bs.wi.y * b + bs.wi.z * n;
                s.org = p_hit + select(n, -n, bs.wi.z < 0.0) * RAY_EPS;
                let peak = max(s.thr.x, max(s.thr.y, s.thr.z));
                if (peak <= 0.0) {
                    alive = false;
                } else if (bounce >= params.rr_start_bounce) {
                    let q = clamp(peak, RR_MIN_PROB, 1.0);
                    if (rng_next(&rng) >= q) {
                        alive = false;
                    } else {
                        // The path weight is throughput × tp; dividing the grey part once is enough.
                        s.thr = s.thr / q;
                    }
                }
            }
        }
    }

    s.dim = rng.dim;
    s.bounce = bounce + 1u;
    paths[p] = s;
    return alive;
}

fn wf_accumulate(s: PathState) {
    var rgb = s.rad;
    if ((params.flags & FLAG_SPECTRAL) != 0u) {
        // Hero-wavelength estimate of XYZ, as in the megakernel's final step.
        let range = LAMBDA_MAX - LAMBDA_MIN;
        var xyz = vec3<f32>(0.0);
        for (var i = 0u; i < 4u; i++) {
            let w_post = select(0.25, 1.0, s.disp != 0u);
            xyz += cie_xyz(s.lam[i]) * (s.pre[i] * 0.25 + s.post[i] * w_post);
        }
        rgb = spectral_xyz_to_rgb(xyz * range / CMF_NORM_Y);
    }
    var acc = accum[s.pixel];
    if (params.frame_index == 0u) {
        acc = vec4<f32>(0.0);
    }
    if (all(rgb == rgb)) {
        acc += vec4<f32>(rgb, 1.0);
    } else {
        acc += vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    accum[s.pixel] = acc;
}

@compute @workgroup_size(LINEAR_WORKGROUP_SIZE)
fn wf_shade(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= atomicLoad(&counts[sel.cur])) {
        return;
    }
    let p = queues[sel.cur * params.width * params.height + gid.x];
    if (shade_path(p)) {
        let slot = atomicAdd(&counts[sel.next], 1u);
        queues[sel.next * params.width * params.height + slot] = p;
    } else {
        wf_accumulate(paths[p]);
    }
}
