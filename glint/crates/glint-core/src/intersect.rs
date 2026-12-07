//! CPU reference ray/primitive intersection. The WGSL in
//! `wgsl/common/trace.wgsl` implements the same routines; these exist for
//! BVH validation and as the oracle for GPU tests.

use crate::{
    gpu_types::GpuBvhNode,
    math::*,
    scene::{Sphere, Triangle},
    settings::T_MIN,
};

/// Möller–Trumbore ray/triangle test (both sides). Returns the hit distance
/// in `(T_MIN, tmax)`.
///
/// Deviation from the brief's "Woop/Möller-style": the plain Möller–Trumbore
/// form is used for M1 (it is what the GPU kernel runs); a watertight variant
/// is a candidate for the M4 triangle-storage benchmark.
/// Source: T. Möller, B. Trumbore, "Fast, Minimum Storage Ray-Triangle
/// Intersection", JGT 2(1), 1997.
pub fn ray_triangle(o: Vec3, d: Vec3, tri: &Triangle, tmax: f32) -> Option<f32> {
    let e1 = sub(tri.v[1], tri.v[0]);
    let e2 = sub(tri.v[2], tri.v[0]);
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let s = sub(o, tri.v[0]);
    let u = dot(s, p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(s, e1);
    let v = dot(d, q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot(e2, q) * inv;
    (t > T_MIN && t < tmax).then_some(t)
}

/// Ray/sphere test returning the nearest hit in `(T_MIN, tmax)`; works from
/// inside (returns the far root).
pub fn ray_sphere(o: Vec3, d: Vec3, s: &Sphere, tmax: f32) -> Option<f32> {
    let oc = sub(o, s.center);
    let b = dot(oc, d);
    let c = dot(oc, oc) - s.radius * s.radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sq = disc.sqrt();
    let mut t = -b - sq;
    if t <= T_MIN {
        t = -b + sq;
    }
    (t > T_MIN && t < tmax).then_some(t)
}

/// Slab test; returns the entry distance (clamped to 0) if the box is hit
/// before `tmax`.
pub fn ray_aabb(o: Vec3, inv_d: Vec3, min: Vec3, max: Vec3, tmax: f32) -> Option<f32> {
    let (mut t0, mut t1) = (0.0f32, tmax);
    for i in 0..3 {
        let a = (min[i] - o[i]) * inv_d[i];
        let b = (max[i] - o[i]) * inv_d[i];
        t0 = t0.max(a.min(b));
        t1 = t1.min(a.max(b));
    }
    (t0 <= t1).then_some(t0)
}

/// Closest triangle hit by testing every triangle. Returns `(index, t)`.
pub fn closest_triangle_brute(
    tris: &[Triangle],
    o: Vec3,
    d: Vec3,
    tmax: f32,
) -> Option<(usize, f32)> {
    let mut best: Option<(usize, f32)> = None;
    for (i, t) in tris.iter().enumerate() {
        if let Some(h) = ray_triangle(o, d, t, best.map_or(tmax, |b| b.1)) {
            best = Some((i, h));
        }
    }
    best
}

/// The nearest static surface along a ray (triangles and spheres; instanced prototypes are
/// not pickable yet).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// Ray parameter of the hit.
    pub t: f32,
    /// World-space hit point.
    pub point: Vec3,
    /// Unit normal, flipped to face the ray origin.
    pub normal: Vec3,
    /// Index into [`Scene::materials`].
    pub material: u32,
    /// Index into [`Scene::instances`] when the hit is on an instanced object.
    pub instance: Option<u32>,
}

/// Brute-force closest hit over the scene's triangles and spheres (a picking query, not a
/// render path: it is linear in the primitive count).
pub fn closest_hit(scene: &crate::Scene, o: Vec3, d: Vec3) -> Option<Hit> {
    let mut best: Option<Hit> = None;
    let mut tmax = f32::INFINITY;
    for tri in &scene.triangles {
        if let Some(t) = ray_triangle(o, d, tri, tmax) {
            tmax = t;
            let n = normalize(cross(sub(tri.v[1], tri.v[0]), sub(tri.v[2], tri.v[0])));
            best = Some(Hit {
                t,
                point: add(o, scale(d, t)),
                normal: face(n, d),
                material: tri.material,
                instance: None,
            });
        }
    }
    // Instanced prototypes: move the ray into the instance's local space (t is unchanged
    // because the direction is not normalised) and test the prototype's triangles there.
    for (idx, inst) in scene.instances.iter().enumerate() {
        let inv = crate::scene::affine_inverse(&inst.transform);
        let lo = apply_point(&inv, o);
        let ld = apply_dir(&inv, d);
        for tri in &scene.prototypes[inst.prototype as usize] {
            if let Some(t) = ray_triangle(lo, ld, tri, tmax) {
                tmax = t;
                let v = tri.v.map(|p| apply_point(&inst.transform, p));
                let n = normalize(cross(sub(v[1], v[0]), sub(v[2], v[0])));
                best = Some(Hit {
                    t,
                    point: add(o, scale(d, t)),
                    normal: face(n, d),
                    material: tri.material,
                    instance: Some(idx as u32),
                });
            }
        }
    }
    for sph in &scene.spheres {
        if let Some(t) = ray_sphere(o, d, sph, tmax) {
            tmax = t;
            let p = add(o, scale(d, t));
            let n = normalize(sub(p, sph.center));
            best = Some(Hit {
                t,
                point: p,
                normal: face(n, d),
                material: sph.material,
                instance: None,
            });
        }
    }
    best
}

/// Point transform by a column-major affine matrix.
fn apply_point(m: &[[f32; 4]; 4], p: Vec3) -> Vec3 {
    [
        m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
        m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
        m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
    ]
}

/// Direction transform (no translation) by a column-major affine matrix.
fn apply_dir(m: &[[f32; 4]; 4], d: Vec3) -> Vec3 {
    [
        m[0][0] * d[0] + m[1][0] * d[1] + m[2][0] * d[2],
        m[0][1] * d[0] + m[1][1] * d[1] + m[2][1] * d[2],
        m[0][2] * d[0] + m[1][2] * d[1] + m[2][2] * d[2],
    ]
}

/// `n` flipped if needed so that it opposes the ray direction `d`.
fn face(n: Vec3, d: Vec3) -> Vec3 {
    if dot(n, d) > 0.0 { scale(n, -1.0) } else { n }
}

/// Closest triangle hit via BVH traversal (near child first).
pub fn closest_triangle_bvh(
    nodes: &[GpuBvhNode],
    tris: &[Triangle],
    o: Vec3,
    d: Vec3,
    tmax: f32,
) -> Option<(usize, f32)> {
    if nodes.is_empty() {
        return None;
    }
    let inv = [1.0 / d[0], 1.0 / d[1], 1.0 / d[2]];
    let mut best: Option<(usize, f32)> = None;
    let mut stack = vec![0usize];
    while let Some(i) = stack.pop() {
        let n = &nodes[i];
        let limit = best.map_or(tmax, |b| b.1);
        if ray_aabb(o, inv, n.bmin, n.bmax, limit).is_none() {
            continue;
        }
        if n.count > 0 {
            for k in n.left_first..n.left_first + n.count {
                if let Some(t) = ray_triangle(o, d, &tris[k as usize], best.map_or(tmax, |b| b.1)) {
                    best = Some((k as usize, t));
                }
            }
        } else {
            let (l, r) = (n.left_first as usize, n.left_first as usize + 1);
            let tl = ray_aabb(o, inv, nodes[l].bmin, nodes[l].bmax, limit);
            let tr = ray_aabb(o, inv, nodes[r].bmin, nodes[r].bmax, limit);
            match (tl, tr) {
                (Some(a), Some(b)) => {
                    let (near, far) = if a <= b { (l, r) } else { (r, l) };
                    stack.push(far);
                    stack.push(near);
                }
                (Some(_), None) => stack.push(l),
                (None, Some(_)) => stack.push(r),
                (None, None) => {}
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri() -> Triangle {
        Triangle {
            tan: None,
            n: None,
            uv: None,
            v: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            material: 0,
        }
    }

    #[test]
    fn triangle_hit_miss_and_backface() {
        let t = tri();
        let h = ray_triangle([0.25, 0.25, 1.0], [0.0, 0.0, -1.0], &t, f32::INFINITY).unwrap();
        assert!((h - 1.0).abs() < 1e-6);
        // Back side hit too (two-sided).
        assert!(ray_triangle([0.25, 0.25, -1.0], [0.0, 0.0, 1.0], &t, f32::INFINITY).is_some());
        assert!(ray_triangle([0.9, 0.9, 1.0], [0.0, 0.0, -1.0], &t, f32::INFINITY).is_none());
        // Parallel to the plane.
        assert!(ray_triangle([0.2, 0.2, 1.0], [1.0, 0.0, 0.0], &t, f32::INFINITY).is_none());
        // tmax respected.
        assert!(ray_triangle([0.25, 0.25, 1.0], [0.0, 0.0, -1.0], &t, 0.5).is_none());
    }

    #[test]
    fn quad_has_no_cracks_along_shared_diagonal() {
        let q = [
            Triangle {
                tan: None,
                n: None,
                uv: None,
                v: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
                material: 0,
            },
            Triangle {
                tan: None,
                n: None,
                uv: None,
                v: [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
                material: 0,
            },
        ];
        let mut misses = 0;
        for i in 0..100_000 {
            let s = (i as f32 + 0.5) / 100_000.0;
            if closest_triangle_brute(&q, [s, s, 1.0], [0.0, 0.0, -1.0], f32::INFINITY).is_none() {
                misses += 1;
            }
        }
        assert_eq!(
            misses, 0,
            "rays through the shared edge must hit one of the triangles"
        );
    }

    #[test]
    fn sphere_from_outside_and_inside() {
        let s = Sphere {
            center: [0.0; 3],
            radius: 1.0,
            material: 0,
        };
        let out = ray_sphere([0.0, 0.0, 5.0], [0.0, 0.0, -1.0], &s, f32::INFINITY).unwrap();
        assert!((out - 4.0).abs() < 1e-5);
        let inn = ray_sphere([0.0; 3], [0.0, 0.0, -1.0], &s, f32::INFINITY).unwrap();
        assert!((inn - 1.0).abs() < 1e-5);
        assert!(ray_sphere([0.0, 2.0, 5.0], [0.0, 0.0, -1.0], &s, f32::INFINITY).is_none());
    }
}

#[cfg(test)]
mod pick_tests {
    use super::*;
    use crate::{Camera, Scene};

    #[test]
    fn closest_hit_finds_an_instance_and_follows_its_transform() {
        let cam = || Camera {
            origin: [0.0, 1.0, 5.0],
            target: [0.0, 1.0, 0.0],
            up: [0.0, 1.0, 0.0],
            vfov_deg: 40.0,
        };
        // A unit floor quad at y = 0, stored once as a prototype.
        let mut proto = Scene::new(cam());
        let m = proto.add_material([0.5; 3], [0.0; 3]);
        proto.add_quad(
            [-0.5, 0.0, -0.5],
            [0.5, 0.0, -0.5],
            [0.5, 0.0, 0.5],
            [-0.5, 0.0, 0.5],
            m,
        );
        let mut scene = Scene::new(cam());
        scene.add_material([0.5; 3], [0.0; 3]);
        let id = scene
            .add_prototype(std::mem::take(&mut proto.triangles))
            .unwrap();
        let at = |x: f32| {
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [x, 0.0, 0.0, 1.0],
            ]
        };
        let inst = scene.add_instance(id, at(2.0));

        // Straight down onto the quad moved to x = 2: the hit is at (2, 0, 0) with normal +y.
        let hit = closest_hit(&scene, [2.0, 3.0, 0.0], [0.0, -1.0, 0.0]).expect("instance hit");
        assert!((hit.t - 3.0).abs() < 1e-4, "t = {}", hit.t);
        assert!(
            (hit.normal[1] - 1.0).abs() < 1e-4,
            "normal = {:?}",
            hit.normal
        );
        // The same ray misses once the instance moves away.
        scene.set_instance_transform(inst, at(-4.0)).unwrap();
        assert!(closest_hit(&scene, [2.0, 3.0, 0.0], [0.0, -1.0, 0.0]).is_none());
        // Its new place is hit at x = -4.
        assert!(closest_hit(&scene, [-4.0, 3.0, 0.0], [0.0, -1.0, 0.0]).is_some());
    }

    #[test]
    fn closest_hit_finds_the_nearest_surface_and_faces_the_ray() {
        let mut scene = Scene::new(Camera {
            origin: [0.0, 1.0, 5.0],
            target: [0.0, 1.0, 0.0],
            up: [0.0, 1.0, 0.0],
            vfov_deg: 40.0,
        });
        let m = scene.add_material([0.5; 3], [0.0; 3]);
        // A floor quad at y = 0 and a sphere of radius 1 above it at y = 3.
        scene.add_quad(
            [-5.0, 0.0, -5.0],
            [5.0, 0.0, -5.0],
            [5.0, 0.0, 5.0],
            [-5.0, 0.0, 5.0],
            m,
        );
        scene.add_sphere([0.0, 3.0, 0.0], 1.0, m);
        // Looking straight down from above: the sphere's top is nearer than the floor.
        let h = closest_hit(&scene, [0.0, 10.0, 0.0], [0.0, -1.0, 0.0]).unwrap();
        assert!((h.t - 6.0).abs() < 1e-4, "t = {}", h.t);
        assert!((h.normal[1] - 1.0).abs() < 1e-4, "normal {:?}", h.normal);
        // Looking up from below the floor: the normal is flipped to face the ray.
        let h = closest_hit(&scene, [0.0, -2.0, 0.0], [0.0, 1.0, 0.0]).unwrap();
        assert!((h.normal[1] + 1.0).abs() < 1e-4, "normal {:?}", h.normal);
        assert!(closest_hit(&scene, [0.0, 10.0, 0.0], [0.0, 1.0, 0.0]).is_none());
    }

    #[test]
    fn softbox_emits_from_its_facing_side_only() {
        let mut scene = Scene::new(Camera {
            origin: [0.0, 1.0, 5.0],
            target: [0.0, 1.0, 0.0],
            up: [0.0, 1.0, 0.0],
            vfov_deg: 40.0,
        });
        // A 2 x 1 softbox at height 4, facing down (towards the floor).
        scene
            .add_softbox([0.0, 4.0, 0.0], [0.0, -1.0, 0.0], 2.0, 1.0, [3.0, 2.0, 1.0])
            .unwrap();
        // Hit from below: the front (emitting) side faces down, so the ray from underneath
        // sees the back of the box, whose normal faces up.
        let below = closest_hit(&scene, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]).unwrap();
        assert!((below.t - 4.0).abs() < 1e-4 && below.normal[1] < -0.99);
        let mat = scene.materials[below.material as usize];
        assert_eq!(mat.emission, [3.0, 2.0, 1.0]);
        // The box lies in the plane y = 4: width 2 along z, height 1 along x.
        let up = [0.0, 1.0, 0.0];
        assert!((closest_hit(&scene, [0.0, 0.0, 0.9], up).unwrap().point[1] - 4.0).abs() < 1e-4);
        assert!(closest_hit(&scene, [0.0, 0.0, 1.2], up).is_none());
        assert!(closest_hit(&scene, [0.4, 0.0, 0.0], up).is_some());
        assert!(closest_hit(&scene, [0.6, 0.0, 0.0], up).is_none());
        assert!(
            scene
                .add_softbox([0.0; 3], [0.0; 3], 1.0, 1.0, [1.0; 3])
                .is_err()
        );
        assert!(
            scene
                .add_softbox([0.0; 3], [0.0, 1.0, 0.0], 0.0, 1.0, [1.0; 3])
                .is_err()
        );
    }
}
