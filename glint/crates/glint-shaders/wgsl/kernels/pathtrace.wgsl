// kernels/pathtrace.wgsl
// M2 path tracer: unidirectional path tracing with next-event estimation (NEE)
// to area emitters and to an optional environment map, multiple importance
// sampling (power heuristic) against BSDF sampling, principled GGX/Lambert BSDF
// with multiple-scattering compensation (common/bsdf.wgsl), Russian roulette.
// One invocation = one pixel of one tile = one progressive sample.
//
// Light selection. With an environment map, NEE picks the map with probability
// env_prob and an emitter with probability (1 - env_prob) (PathParams). Densities
// per strategy, all solid-angle:
//   area:  p_a = (1 - env_prob) · dist² / (cosθ_l · A)     (A = total emitter area)
//   env:   p_e = env_prob · env_pdf(dir)                    (common/trace.wgsl)
//   BSDF:  p_b = bsdf pdf of the sampled direction
// NEE adds β·f·cosθ·L·w/p with w = p²/(p² + q²) against the BSDF density q; a
// BSDF-sampled ray that hits an emitter (or escapes to the map) adds its radiance
// with the complementary weight. Camera-visible emitters, spheres, and the constant
// environment use weight 1.
//
// Sampler dimensions per bounce, in fixed order (each branch is static per
// dispatch, so the sequence is deterministic): area NEE (3, if area sampling runs),
// environment NEE (2, if map sampling runs), BSDF (3), Russian roulette (1).
//
// Inputs:  common/trace.wgsl bindings 0..5, 8..16 (see there); @6 accum (read-write);
//          @7 emitters; @17 ray_counts (GLINT_COUNT_RAYS builds); @18 guide (GLINT_GUIDING
//          builds, common/guide.wgsl). MNEE (FLAG_MNEE) uses common/mnee.wgsl.
// Outputs: accum[pixel] = (frame_index == 0 ? 0 : accum[pixel]) + (L, 1).
// Invariants: each invocation writes only its own pixel; a dispatch covers at most one tile.
// Sources: Veach & Guibas 1995 (MIS, power heuristic); Shirley et al. 1996 (area
// sampling); Pharr et al. PBR 4th ed. §13 (environment sampling); Heitz 2018 and
// Walter et al. 2007 (BSDF).

#include "common/rng.wgsl"
#include "common/trace.wgsl"
#include "common/bsdf.wgsl"
#include "common/spectral.wgsl"
#include "common/mnee.wgsl"
#include "common/guide.wgsl"

struct GpuEmitter {
    tri: u32,
    area: f32,
    cdf: f32,
    _p0: u32,
}

@group(0) @binding(6) var<storage, read_write> accum: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> emitters: array<GpuEmitter>;
// Ray counts per pixel (GLINT_COUNT_RAYS builds only): one per scene intersection query.
#ifdef GLINT_COUNT_RAYS
@group(0) @binding(17) var<storage, read_write> ray_counts: array<u32>;
#endif

const PI: f32 = 3.14159265358979;
// Must equal glint_core::settings::RAY_EPSILON.
const RAY_EPS: f32 = 1e-4;
const RR_MIN_PROB: f32 = 0.05;
// Shadow rays stop this fraction short of the sampled light point.
const SHADOW_EPS: f32 = 1e-3;

// Spectral state for the current sample (FLAG_SPECTRAL). Before the first dispersive
// interaction every hero wavelength follows the same path, so radiance is kept in
// SPEC_PRE (wavelength-independent). After it, only the hero wavelength survives
// (SPEC_WL = (1, 0, 0, 0)) and radiance goes to SPEC_POST[i] per wavelength.
var<private> SPEC_LAMBDA: vec4<f32>;
var<private> SPEC_WL: vec4<f32>;
var<private> SPEC_PRE: vec4<f32>;
var<private> SPEC_POST: vec4<f32>;
var<private> SPEC_DISP: bool;
// Per-wavelength albedo factor of the path so far (spectral mode).
var<private> SPEC_TP: vec4<f32>;

// Route one radiance contribution (grey c, per-wavelength vertex factor m) to the
// spectral accumulators.
fn spec_add(c: f32, m: vec4<f32>) {
    let v = vec4<f32>(c) * SPEC_TP * m;
    if (SPEC_DISP) {
        SPEC_POST += v * SPEC_WL;
    } else {
        SPEC_PRE += v;
    }
}

// Power heuristic (Veach & Guibas 1995) for strategy densities p (ours) and q (other).
fn mis_power(p: f32, q: f32) -> f32 {
    let p2 = p * p;
    return p2 / max(p2 + q * q, 1e-30);
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Density of the continuation sampler at a vertex: the BSDF, or with path guiding the
// BSDF/guide mixture. wi is local, wi_w the same direction in world space.
fn cont_pdf(m: GpuMaterial, wo: vec3<f32>, wi: vec3<f32>, wi_w: vec3<f32>, cell: u32, guided: bool) -> f32 {
    let pb = bsdf_pdf(m, wo, wi);
#ifdef GLINT_GUIDING
    if (guided) {
        return GUIDE_ALPHA * pb + (1.0 - GUIDE_ALPHA) * guide_pdf(cell, wi_w);
    }
#endif
    return pb;
}

// Orthonormal tangent for unit normal n (Duff et al., JCGT 2017).
fn tangent_of(n: vec3<f32>) -> vec3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
}

// Index of the first emitter whose cumulative area reaches u (binary search).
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

// Environment radiance along a direction (texel lookup, as used by env_pdf).
fn env_radiance_dir(d: vec3<f32>) -> vec3<f32> {
    let t = env_texel(d);
    return env_radiance_at(t.x, t.y);
}

@compute @workgroup_size(IMAGE_WORKGROUP_SIZE, IMAGE_WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.tile_w || gid.y >= params.tile_h) {
        return;
    }
    let px = params.tile_x + gid.x;
    let py = params.tile_y + gid.y;
    if (px >= params.width || py >= params.height) {
        return;
    }
    let pixel = py * params.width + px;
    var rng = rng_init(pixel, params.frame_index, params.seed, (params.flags & FLAG_SOBOL) != 0u);
    let spectral = (params.flags & FLAG_SPECTRAL) != 0u;
    SPEC_PRE = vec4<f32>(0.0);
    SPEC_TP = vec4<f32>(1.0);
    SPEC_POST = vec4<f32>(0.0);
    SPEC_WL = vec4<f32>(1.0);
    SPEC_DISP = false;
    SPEC_LAMBDA = vec4<f32>(550.0);
    if (spectral) {
        SPEC_LAMBDA = hero_wavelengths(rng_next(&rng));
    }

    // Camera ray through a jittered point in the pixel (box reconstruction filter).
    let jx = rng_next(&rng);
    let jy = rng_next(&rng);
    let ndc = vec2<f32>(
        (f32(px) + jx) / f32(params.width) * 2.0 - 1.0,
        1.0 - (f32(py) + jy) / f32(params.height) * 2.0,
    );
    // The lens sample is drawn only with a lens, so pinhole renders keep their random sequence.
    var lens = vec2<f32>(0.5, 0.5);
    if (camera.lens_radius > 0.0) {
        lens = vec2<f32>(rng_next(&rng), rng_next(&rng));
    }
    let cam = camera_ray(camera, ndc, lens);
    var dir = cam.dir;
    var org = cam.org;

    let nee_on = (params.flags & FLAG_NEE) != 0u;
    let env_map = (params.flags & FLAG_ENVMAP) != 0u;
    let env_prob = params.env_prob;
    // Static per dispatch: these decide which random numbers are drawn.
    let area_on = nee_on && params.emitter_count > 0u && env_prob < 1.0;
    let env_on = nee_on && env_map && env_prob > 0.0;
    // Manifold NEE through glass spheres (M6; common/mnee.wgsl). Not with dispersion.
    let mnee_on = (params.flags & FLAG_MNEE) != 0u && params.emitter_count > 0u
        && params.sphere_count > 0u && !spectral;

    var rays = 0u;
    var throughput = vec3<f32>(1.0);
    var radiance = vec3<f32>(0.0);
    // The previous BSDF-sampled vertex and that sample's density, for MIS on hits.
    var prev_pos = vec3<f32>(0.0);
    var prev_pdf = 0.0;
    // MNEE partition state for BSDF-sampled chains x1 -> glass sphere -> emitter:
    // 0 none, 1 left a diffuse vertex x1, 2 entered sphere ch_sphere at ch_x2, 3 left it.
    var ch_state = 0u;
    // MNEE runs at the first non-glass vertex of the path only (the visible surface, or the one
    // seen through glass): that is where caustics are seen. Deeper vertices keep BSDF-only
    // caustics with weight 1, so the partition stays exact.
    var mnee_left = mnee_on;
#ifdef GLINT_GUIDING
    // Training records for the guided vertices of this path: cell, bin of the sampled
    // direction, luminance of the radiance so far and of the throughput after the vertex, and
    // the sampling density. At the end, the radiance found behind each vertex is deposited.
    var g_n = 0u;
    var g_cell: array<u32, 4>;
    var g_bin: array<u32, 4>;
    var g_r0: array<f32, 4>;
    var g_tp: array<f32, 4>;
    var g_pdf: array<f32, 4>;
#endif
    var ch_x1 = vec3<f32>(0.0);
    var ch_pb = 0.0;
    var ch_sphere = 0u;
    var ch_x2 = vec3<f32>(0.0);

    for (var bounce = 0u; bounce <= params.max_bounces; bounce++) {
        let hit = intersect_scene(org, dir, T_MAX);
        rays += 1u;
        if (hit.kind == KIND_MISS) {
            if (env_map) {
                var w = 1.0;
                if (env_on && bounce > 0u) {
                    w = mis_power(prev_pdf, env_prob * env_pdf(dir));
                }
                radiance += throughput * env_radiance_dir(dir) * w;
                spec_add(throughput.x * env_radiance_dir(dir).x * w, vec4<f32>(1.0));
            } else {
                radiance += throughput * params.env;
                spec_add(throughput.x * params.env.x, vec4<f32>(1.0));
            }
            break;
        }
        let p = org + dir * hit.t;
        let ng = hit_normal(hit, p);
        let lod = texture_lod(hit, p, ng, dir);
        let mat_in = material_at(hit, p, lod);
        var mat = mat_in;
        // Spectral mode: the albedo colour is applied per wavelength (af); the BSDF uses white.
        var af = vec4<f32>(1.0);
        if (spectral && mat_in.transmission < 0.5) {
            af = spec_factor(ratio_lookup(mat_in.albedo), SPEC_LAMBDA);
            mat.albedo = vec3<f32>(1.0);
        }
        let front = dot(ng, dir) < 0.0;
        // Advance the chain state machine with this hit.
        let chain_prev = ch_state;
        ch_state = 0u;
        if (mnee_on && hit.kind == KIND_SPHERE && mat_in.transmission > 0.5) {
            if (chain_prev == 1u && front) {
                ch_state = 2u;
                ch_sphere = hit.index;
                ch_x2 = p;
            } else if (chain_prev == 2u && !front && hit.index == ch_sphere) {
                ch_state = 3u;
            }
        }

        // Emission from the front side, MIS-weighted against area NEE when reached by BSDF sampling.
        if (front && any(mat.emission > vec3<f32>(0.0))) {
            var w = 1.0;
            if (nee_on && bounce > 0u && hit.kind == KIND_TRIANGLE) {
                let d = p - prev_pos;
                let dist2 = dot(d, d);
                let cos_l = max(abs(dot(ng, dir)), 1e-8);
                let p_light = (1.0 - env_prob) * dist2 / (cos_l * params.light_area);
                w = mis_power(prev_pdf, p_light);
            }
            // A transmission chain through a sphere that MNEE also samples: MIS against MNEE.
            if (chain_prev == 3u && hit.kind == KIND_TRIANGLE) {
                w = mnee_bsdf_weight(ch_x1, ch_pb, ch_x2, ch_sphere, p, ng);
            }
            radiance += throughput * mat.emission * w;
            spec_add(throughput.x * mat.emission.x * w, vec4<f32>(1.0));
        }
        if (bounce == params.max_bounces) {
            break;
        }

        // Shading frame facing the incoming ray; interpolated and mapped normals.
        let ns = normal_mapped(hit, p, shading_normal(hit, p, ng), mat, lod);
        let n = select(-ns, ns, front);
        let t = tangent_of(n);
        let b = cross(n, t);
        let wo = vec3<f32>(dot(-dir, t), dot(-dir, b), dot(-dir, n));

        // Area NEE (dims: 3).
        // Smooth glass is specular: no light sampling at this vertex.
        let glass = mat.transmission > 0.5;
        var guided = false;
        var gcell = 0u;
#ifdef GLINT_GUIDING
        guided = !glass && !spectral;
        if (guided) {
            gcell = guide_cell(p);
        }
#endif
        if (area_on && !glass) {
            let u = rng_next(&rng) * params.light_area;
            let ei = pick_emitter(u, params.emitter_count);
            let tri = triangles[emitters[ei].tri];
            let r1 = rng_next(&rng);
            let r2 = rng_next(&rng);
            let s = sqrt(r1);
            let pl = tri.v0 + tri.e1 * (s * (1.0 - r2)) + tri.e2 * (s * r2);
            let nl = normalize(cross(tri.e1, tri.e2));
            let d = pl - p;
            let dist2 = dot(d, d);
            let dist = sqrt(dist2);
            let wi_w = d / dist;
            let cos_l = dot(nl, -wi_w);
            let cos_s = dot(n, wi_w);
            if (cos_l > 0.0 && cos_s > 0.0 && dist > RAY_EPS) {
                let sh = intersect_scene(p + n * RAY_EPS, wi_w, dist * (1.0 - SHADOW_EPS));
                rays += 1u;
                if (sh.kind == KIND_MISS) {
                    let le = emission_at_bary(emitters[ei].tri, vec3<f32>(1.0 - s, s * (1.0 - r2), s * r2), tri.material);
                    let wi = vec3<f32>(dot(wi_w, t), dot(wi_w, b), dot(wi_w, n));
                    let f = bsdf_eval(mat, wo, wi);
                    let p_light = (1.0 - env_prob) * dist2 / (cos_l * params.light_area);
                    let p_bsdf = cont_pdf(mat, wo, wi, wi_w, gcell, guided);
                    radiance += throughput * f * cos_s * le * mis_power(p_light, p_bsdf) / p_light;
                    spec_add(throughput.x * f.x * cos_s * le.x * mis_power(p_light, p_bsdf) / p_light, af);
                }
            }
        }

        // Manifold NEE (dims: 3): a light point y, then every refractive chain to it through
        // each glass sphere, found by the planar solver.
        let mnee_here = mnee_left && !glass && bounce + 3u <= params.max_bounces;
        if (!glass) {
            mnee_left = false;
        }
        if (mnee_here) {
            let u = rng_next(&rng) * params.light_area;
            let ei = pick_emitter(u, params.emitter_count);
            let tri = triangles[emitters[ei].tri];
            let r1 = rng_next(&rng);
            let r2 = rng_next(&rng);
            let s = sqrt(r1);
            let y = tri.v0 + tri.e1 * (s * (1.0 - r2)) + tri.e2 * (s * r2);
            let nl = normalize(cross(tri.e1, tri.e2));
            let le = emission_at_bary(emitters[ei].tri, vec3<f32>(1.0 - s, s * (1.0 - r2), s * r2), tri.material);
            let p_area = 1.0 / params.light_area;
            for (var si = 0u; si < params.sphere_count; si++) {
                let sc = aux[1u + 2u * si];
                let smat = materials[u32(aux[2u + 2u * si].x)];
                if (smat.transmission < 0.5) {
                    continue;
                }
                let pl = mnee_plane(p, y, sc.xyz, sc.w);
                if (!pl.ok) {
                    continue;
                }
                let roots = mnee_solve(p, y, sc.xyz, sc.w, smat.ior, pl);
                for (var k = 0u; k < roots.n; k++) {
                    let w1 = mnee_dir(pl, roots.phi[k]);
                    let cos_s = dot(n, w1);
                    if (cos_s <= 0.0) {
                        continue;
                    }
                    let ch = mnee_trace(p, w1, sc.xyz, sc.w, smat.ior);
                    if (!ch.ok) {
                        continue;
                    }
                    let to_y = y - ch.x3;
                    let dist_y = length(to_y);
                    let d3y = to_y / dist_y;
                    if (dot(nl, -d3y) <= 0.0) {
                        continue;
                    }
                    // Visibility of the three segments: x1 -> x2 and x2 -> x3 must hit this
                    // sphere where the chain says; x3 -> y must be clear.
                    let h1 = intersect_scene(p + n * RAY_EPS, w1, T_MAX);
                    let d2 = normalize(ch.x3 - ch.x2);
                    let n2 = (ch.x2 - sc.xyz) / sc.w;
                    let h2 = intersect_scene(ch.x2 - n2 * RAY_EPS, d2, T_MAX);
                    let n3 = (ch.x3 - sc.xyz) / sc.w;
                    let h3 = intersect_scene(ch.x3 + n3 * RAY_EPS, d3y, dist_y * (1.0 - SHADOW_EPS));
                    rays += 3u;
                    let tol = 1e-3 * sc.w + 4.0 * RAY_EPS;
                    if (h1.kind != KIND_SPHERE || h1.index != si
                        || abs(h1.t - length(ch.x2 - p)) > tol) {
                        continue;
                    }
                    if (h2.kind != KIND_SPHERE || h2.index != si
                        || abs(h2.t - length(ch.x3 - ch.x2)) > tol) {
                        continue;
                    }
                    if (h3.kind != KIND_MISS) {
                        continue;
                    }
                    let jac = mnee_jacobian(p, w1, sc.xyz, sc.w, smat.ior, y, nl);
                    if (!mnee_in_domain(jac)) {
                        continue;
                    }
                    let tr = mnee_transmittance(w1, ch, sc.xyz, sc.w, smat.ior);
                    let wi = vec3<f32>(dot(w1, t), dot(w1, b), dot(w1, n));
                    let f = bsdf_eval(mat, wo, wi);
                    let p_m = p_area / jac;
                    let p_bc = cont_pdf(mat, wo, wi, w1, gcell, guided) * tr;
                    let c = f * cos_s * tr * le * mis_power(p_m, p_bc) / p_m;
                    radiance += throughput * c;
                }
            }
        }

        // Environment NEE (dims: 2).
        if (env_on && !glass) {
            let e1 = rng_next(&rng);
            let e2 = rng_next(&rng);
            let es = env_sample(e1, e2);
            let p_env = env_prob * es.pdf;
            let cos_s = dot(n, es.dir);
            if (p_env > 0.0 && cos_s > 0.0) {
                let sh = intersect_scene(p + n * RAY_EPS, es.dir, T_MAX);
                rays += 1u;
                if (sh.kind == KIND_MISS) {
                    let wi = vec3<f32>(dot(es.dir, t), dot(es.dir, b), dot(es.dir, n));
                    let f = bsdf_eval(mat, wo, wi);
                    let p_bsdf = cont_pdf(mat, wo, wi, es.dir, gcell, guided);
                    radiance += throughput * f * cos_s * es.rgb * mis_power(p_env, p_bsdf) / p_env;
                    spec_add(throughput.x * f.x * cos_s * es.rgb.x * mis_power(p_env, p_bsdf) / p_env, af);
                }
            }
        }

        // BSDF sampling for the continuation ray (dims: 3).
        let u1 = rng_next(&rng);
        let u2 = rng_next(&rng);
        let uc = rng_next(&rng);
        var bs: BsdfSample;
        if (glass) {
            // Entering glass when the ray comes from outside (front); eta = n_t / n_i.
            // Dispersion: the Cauchy index at the hero wavelength (spectral mode only).
            let dispersive = spectral && mat.cauchy_b > 0.0;
            let ior_eff = select(mat.ior, cauchy_ior(mat.ior, mat.cauchy_b, SPEC_LAMBDA.x), dispersive);
            let eta = select(1.0 / ior_eff, ior_eff, front);
            bs = glass_sample(wo, eta, u1);
            // The first dispersive interaction splits the wavelengths: keep the hero only.
            if (dispersive && !SPEC_DISP) {
                SPEC_DISP = true;
                SPEC_WL = vec4<f32>(1.0, 0.0, 0.0, 0.0);
            }
        } else {
#ifdef GLINT_GUIDING
            if (guided) {
                // One-sample mixture: the guide with probability 1 - GUIDE_ALPHA, else the BSDF;
                // either way the density is the mixture's.
                if (rng_next(&rng) >= GUIDE_ALPHA) {
                    let dw = guide_sample(gcell, u1, u2, uc);
                    bs.wi = vec3<f32>(dot(dw, t), dot(dw, b), dot(dw, n));
                    bs.valid = bs.wi.z > 0.0 && wo.z > 0.0;
                    if (bs.valid) {
                        bs.f = bsdf_eval(mat, wo, bs.wi);
                    }
                } else {
                    bs = bsdf_sample(mat, wo, u1, u2, uc);
                }
                if (bs.valid) {
                    let dw = bs.wi.x * t + bs.wi.y * b + bs.wi.z * n;
                    bs.pdf = cont_pdf(mat, wo, bs.wi, dw, gcell, true);
                    bs.valid = bs.pdf > 0.0;
                }
            } else {
                bs = bsdf_sample(mat, wo, u1, u2, uc);
            }
#else
            bs = bsdf_sample(mat, wo, u1, u2, uc);
#endif
        }
        if (!bs.valid) {
            break;
        }
        throughput *= bs.f * abs(bs.wi.z) / bs.pdf;
        SPEC_TP *= af;
        // A specular bounce gets full emission weight: the light was not sampled here.
        prev_pdf = select(bs.pdf, 1e15, glass);
        if (mnee_here && bs.wi.z > 0.0) {
            ch_state = 1u;
            ch_x1 = p;
            ch_pb = bs.pdf;
        } else if (!glass) {
            ch_state = 0u;
        }
        prev_pos = p;
        dir = bs.wi.x * t + bs.wi.y * b + bs.wi.z * n;
        // Refracted rays start on the far side of the surface.
        org = p + select(n, -n, bs.wi.z < 0.0) * RAY_EPS;

        // Russian roulette (dims: 1).
        let peak = max(throughput.x, max(throughput.y, throughput.z));
        if (peak <= 0.0) {
            break;
        }
        if (bounce >= params.rr_start_bounce) {
            let q = clamp(peak, RR_MIN_PROB, 1.0);
            if (rng_next(&rng) >= q) {
                break;
            }
            // The path weight is throughput × SPEC_TP; dividing the grey part once is enough.
            throughput /= q;
        }
#ifdef GLINT_GUIDING
        if (guided && g_n < 4u) {
            g_cell[g_n] = gcell;
            g_bin[g_n] = guide_bin(dir);
            g_r0[g_n] = luminance(radiance);
            g_tp[g_n] = luminance(throughput);
            g_pdf[g_n] = bs.pdf;
            g_n += 1u;
        }
#endif
    }

#ifdef GLINT_GUIDING
    // Deposit, for each guided vertex, the radiance found behind it over the sampling density.
    let r_end = luminance(radiance);
    for (var i = 0u; i < g_n; i++) {
        let l = (r_end - g_r0[i]) / max(g_tp[i], 1e-8);
        guide_deposit(g_cell[i], g_bin[i], l / g_pdf[i], rng_next(&rng));
    }
#endif
    if (spectral) {
        // Hero-wavelength estimate of XYZ. Undispersed radiance is averaged over the four
        // wavelengths; after a dispersive split only the hero's term is kept, with weight 1.
        let range = LAMBDA_MAX - LAMBDA_MIN;
        var xyz = vec3<f32>(0.0);
        for (var i = 0u; i < 4u; i++) {
            let w_post = select(0.25, 1.0, SPEC_DISP);
            xyz += cie_xyz(SPEC_LAMBDA[i]) * (SPEC_PRE[i] * 0.25 + SPEC_POST[i] * w_post);
        }
        radiance = spectral_xyz_to_rgb(xyz * range / CMF_NORM_Y);
    }
    var acc = accum[pixel];
    if (params.frame_index == 0u) {
        acc = vec4<f32>(0.0);
    }
    // Drop non-finite samples rather than poisoning the pixel forever.
    if (all(radiance == radiance)) {
        acc += vec4<f32>(radiance, 1.0);
    } else {
        acc += vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    accum[pixel] = acc;
#ifdef GLINT_COUNT_RAYS
    ray_counts[pixel] += rays;
#endif
}
