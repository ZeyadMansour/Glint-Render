//! CPU scene description: triangles, spheres, diffuse/emissive materials,
//! a pinhole camera and a constant environment. Builders for the validation
//! scenes (Cornell box, white-furnace scenes) live here so the GPU renderer,
//! CPU reference code and the Mitsuba exporter all consume identical data.

use crate::{
    bvh,
    gpu_types::{CameraUniforms, GpuBvhNode, GpuEmitter, GpuMaterial, GpuTriangle, VertexAttr},
    math::*,
};

/// Lambertian reflectance plus optional one-sided emission.
///
/// Emission is radiance (W·sr⁻¹·m⁻²) leaving the *front* side (the side the
/// triangle's geometric normal `cross(v1-v0, v2-v0)` points to); spheres emit
/// outward. Surfaces scatter on both sides.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Material {
    /// Base colour in `[0, 1]` per RGB channel (diffuse albedo, or F0 for metals).
    pub albedo: Vec3,
    /// Emitted radiance per RGB channel.
    pub emission: Vec3,
    /// 0 = dielectric, 1 = conductor.
    pub metallic: f32,
    /// GGX roughness in `[0, 1]`.
    pub roughness: f32,
    /// Dielectric specular strength (0 = pure Lambertian, the M1 model).
    pub specular: f32,
    /// Smooth dielectric transmission (glass) when > 0.5; the path is specular there.
    pub transmission: f32,
    /// Index of refraction used for transmission (the Cauchy A coefficient when dispersive).
    pub ior: f32,
    /// Cauchy B coefficient in µm² (n = A + B / λ²); 0 means no dispersion.
    pub cauchy_b: f32,
    /// Index into [`Scene::base_textures`], if any.
    pub base_tex: Option<u32>,
    /// Index into [`Scene::mr_textures`], if any.
    pub mr_tex: Option<u32>,
    /// Index into [`Scene::normal_textures`] (tangent-space normal map), if any.
    pub normal_tex: Option<u32>,
    /// Index into [`Scene::emissive_textures`] (sRGB), if any; multiplies `emission`.
    pub emissive_tex: Option<u32>,
}

impl Material {
    /// Pure Lambertian material (the M1 model).
    pub fn diffuse(albedo: Vec3, emission: Vec3) -> Self {
        Self {
            albedo,
            emission,
            metallic: 0.0,
            roughness: 0.5,
            specular: 0.0,
            transmission: 0.0,
            ior: 1.5,
            cauchy_b: 0.0,
            base_tex: None,
            mr_tex: None,
            normal_tex: None,
            emissive_tex: None,
        }
    }
}

/// A triangle referencing a [`Material`] by index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Triangle {
    /// Vertices.
    pub v: [Vec3; 3],
    /// Index into [`Scene::materials`].
    pub material: u32,
    /// Per-vertex shading normals (smooth shading); `None` for flat shading.
    pub n: Option<[Vec3; 3]>,
    /// Per-vertex texture coordinates; `None` if the triangle is untextured.
    pub uv: Option<[[f32; 2]; 3]>,
    /// Per-vertex tangents (xyz, handedness w); `None` to derive them from the UVs.
    pub tan: Option<[[f32; 4]; 3]>,
}

/// A sphere referencing a [`Material`] by index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sphere {
    /// Centre.
    pub center: Vec3,
    /// Radius.
    pub radius: f32,
    /// Index into [`Scene::materials`].
    pub material: u32,
}

/// Thin-lens depth of field. The default (`radius` 0) is a pinhole: everything is in focus.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Lens {
    /// Aperture radius in scene units (0: pinhole).
    pub radius: f32,
    /// Distance to the plane in focus, along the view direction. 0: the distance to the target.
    pub focus_dist: f32,
}

/// Pinhole camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// Eye position.
    pub origin: Vec3,
    /// Point looked at.
    pub target: Vec3,
    /// Approximate up direction.
    pub up: Vec3,
    /// Vertical field of view in degrees.
    pub vfov_deg: f32,
}

impl Camera {
    /// GPU uniforms for an image of the given aspect ratio (width / height).
    pub fn uniforms(&self, aspect: f32) -> CameraUniforms {
        let forward = normalize(sub(self.target, self.origin));
        let right = normalize(cross(forward, self.up));
        let up = cross(right, forward);
        CameraUniforms {
            origin: self.origin,
            tan_half_fov: (self.vfov_deg.to_radians() * 0.5).tan(),
            right,
            aspect,
            up,
            lens_radius: 0.0,
            forward,
            focus_dist: 0.0,
        }
    }

    /// GPU uniforms with a thin lens: rays leave a disk of `lens.radius` and meet on the focal plane.
    pub fn uniforms_with_lens(&self, aspect: f32, lens: Lens) -> CameraUniforms {
        let mut u = self.uniforms(aspect);
        u.lens_radius = lens.radius.max(0.0);
        u.focus_dist = if lens.focus_dist > 0.0 {
            lens.focus_dist
        } else {
            length(sub(self.target, self.origin))
        };
        u
    }
}

/// Everything needed to render an image.
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    /// Materials.
    pub materials: Vec<Material>,
    /// Triangles.
    pub triangles: Vec<Triangle>,
    /// Spheres (few; intersected brute-force, outside the BVH).
    pub spheres: Vec<Sphere>,
    /// Camera.
    pub camera: Camera,
    /// Constant environment radiance seen by escaping rays.
    pub environment: Vec3,
    /// Base-colour textures (sRGB), each `TEXTURE_SIZE_PX` square, RGBA8.
    pub base_textures: Vec<Vec<u8>>,
    /// Metallic-roughness textures (linear), each `TEXTURE_SIZE_PX` square, RGBA8.
    pub mr_textures: Vec<Vec<u8>>,
    /// Tangent-space normal maps (linear), each `TEXTURE_SIZE_PX` square, RGBA8.
    pub normal_textures: Vec<Vec<u8>>,
    /// Emissive textures (sRGB), each `TEXTURE_SIZE_PX` square, RGBA8.
    pub emissive_textures: Vec<Vec<u8>>,
    /// Optional equirectangular environment map; replaces `environment` when set.
    pub envmap: Option<crate::envmap::EnvMap>,
    /// Depth of field (default: pinhole).
    pub lens: Lens,
    /// Reusable meshes (prototypes), placed by [`Scene::instances`].
    pub prototypes: Vec<Vec<Triangle>>,
    /// Placed copies of prototypes. Instanced geometry cannot emit light.
    pub instances: Vec<Instance>,
    /// Editable objects (loaded glTF mesh nodes), each an instance of its own prototype.
    pub objects: Vec<SceneObject>,
}

/// A named, editable object: one instance of a prototype, found by its index in `Scene::instances`.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneObject {
    /// The node's name in the source file, or a generated one.
    pub name: String,
    /// Index into `Scene::instances`.
    pub instance: u32,
}

/// A placed copy of a prototype mesh (see [`Scene::add_instance`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Instance {
    /// Index into [`Scene::prototypes`].
    pub prototype: u32,
    /// Object-to-world affine transform, column-major (`transform[c][r]`).
    pub transform: [[f32; 4]; 4],
}

const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Inverse of a column-major affine transform (3×3 by cofactors, translation by -inv·t).
pub fn affine_inverse(m: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let (a, b, c) = (
        [m[0][0], m[0][1], m[0][2]],
        [m[1][0], m[1][1], m[1][2]],
        [m[2][0], m[2][1], m[2][2]],
    );
    let det = dot(a, cross(b, c));
    let inv_det = 1.0 / det;
    // Rows of M⁻¹ are (b×c, c×a, a×b) / det; columns of the inverse are stored below.
    let r0 = scale(cross(b, c), inv_det);
    let r1 = scale(cross(c, a), inv_det);
    let r2 = scale(cross(a, b), inv_det);
    // M⁻¹ = [[r0.x, r0.y, r0.z], [r1..], [r2..]] as rows; transpose into columns.
    let lin = [
        [r0[0], r1[0], r2[0]],
        [r0[1], r1[1], r2[1]],
        [r0[2], r1[2], r2[2]],
    ];
    let t = [m[3][0], m[3][1], m[3][2]];
    let it = [0, 1, 2].map(|i| -(lin[0][i] * t[0] + lin[1][i] * t[1] + lin[2][i] * t[2]));
    [
        [lin[0][0], lin[0][1], lin[0][2], 0.0],
        [lin[1][0], lin[1][1], lin[1][2], 0.0],
        [lin[2][0], lin[2][1], lin[2][2], 0.0],
        [it[0], it[1], it[2], 1.0],
    ]
}

/// World-space bounds of a local box under an affine transform.
pub fn transformed_bounds(local: &bvh::Aabb, m: &[[f32; 4]; 4]) -> bvh::Aabb {
    let mut out = bvh::Aabb::EMPTY;
    for k in 0..8 {
        let p = [
            if k & 1 == 0 {
                local.min[0]
            } else {
                local.max[0]
            },
            if k & 2 == 0 {
                local.min[1]
            } else {
                local.max[1]
            },
            if k & 4 == 0 {
                local.min[2]
            } else {
                local.max[2]
            },
        ];
        let w = [0, 1, 2].map(|r| m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r]);
        out = out.union(bvh::Aabb { min: w, max: w });
    }
    out
}

/// Flattened, GPU-ready scene data.
#[derive(Debug, Clone)]
pub struct GpuScene {
    /// BVH nodes (empty if there are no triangles).
    pub nodes: Vec<GpuBvhNode>,
    /// Emissive triangles (indices into `triangles`), for next-event estimation.
    pub emitters: Vec<GpuEmitter>,
    /// Sum of emitter areas.
    pub light_area: f32,
    /// Triangles in BVH leaf order.
    pub triangles: Vec<GpuTriangle>,
    /// Auxiliary records, one `vec4` each: header, spheres (2 entries each), then
    /// instances (7 entries each). See [`Scene::to_gpu`] for the layout.
    pub aux: Vec<[f32; 4]>,
    /// Materials.
    pub materials: Vec<GpuMaterial>,
    /// Three attributes per triangle, in triangle order.
    pub vertex_attrs: Vec<VertexAttr>,
    /// Base-colour texture layers, concatenated RGBA8 (may be empty).
    pub base_pixels: Vec<u8>,
    /// Number of base-colour layers.
    pub base_layers: u32,
    /// Metallic-roughness layers, concatenated RGBA8 (may be empty).
    pub mr_pixels: Vec<u8>,
    /// Number of metallic-roughness layers.
    pub mr_layers: u32,
    /// Normal-map layers, concatenated RGBA8 (may be empty).
    pub normal_pixels: Vec<u8>,
    /// Number of normal-map layers.
    pub normal_layers: u32,
    /// Emissive-texture layers, concatenated RGBA8 (may be empty).
    pub emissive_pixels: Vec<u8>,
    /// Number of emissive-texture layers.
    pub emissive_layers: u32,
    /// Flat environment-map layout (see `EnvMap::to_floats`); empty without a map.
    pub env_floats: Vec<f32>,
}

impl Scene {
    /// Empty scene with a default camera.
    pub fn new(camera: Camera) -> Self {
        Self {
            materials: Vec::new(),
            triangles: Vec::new(),
            spheres: Vec::new(),
            camera,
            environment: [0.0; 3],
            base_textures: Vec::new(),
            mr_textures: Vec::new(),
            normal_textures: Vec::new(),
            emissive_textures: Vec::new(),
            envmap: None,
            lens: Lens::default(),
            prototypes: Vec::new(),
            instances: Vec::new(),
            objects: Vec::new(),
        }
    }

    /// Add a material, returning its index.
    pub fn add_material(&mut self, albedo: Vec3, emission: Vec3) -> u32 {
        self.materials.push(Material::diffuse(albedo, emission));
        (self.materials.len() - 1) as u32
    }

    /// Add smooth glass with index of refraction `ior` (no absorption), returning its index.
    pub fn add_glass(&mut self, ior: f32) -> u32 {
        self.add_dispersive_glass(ior, 0.0)
    }

    /// Add smooth glass with Cauchy dispersion n(λ) = `ior` + `cauchy_b` / λ² (λ in µm).
    /// Dispersion takes effect in spectral mode (`PathTracerOptions::spectral`).
    pub fn add_dispersive_glass(&mut self, ior: f32, cauchy_b: f32) -> u32 {
        let mut m = Material::diffuse([1.0; 3], [0.0; 3]);
        m.transmission = 1.0;
        m.ior = ior;
        m.cauchy_b = cauchy_b;
        self.materials.push(m);
        (self.materials.len() - 1) as u32
    }

    /// Add a principled material (GGX conductor/dielectric), returning its index.
    pub fn add_principled(
        &mut self,
        albedo: Vec3,
        metallic: f32,
        roughness: f32,
        specular: f32,
    ) -> u32 {
        self.materials.push(Material {
            albedo,
            emission: [0.0; 3],
            metallic,
            roughness,
            specular,
            transmission: 0.0,
            ior: 1.5,
            cauchy_b: 0.0,
            base_tex: None,
            mr_tex: None,
            normal_tex: None,
            emissive_tex: None,
        });
        (self.materials.len() - 1) as u32
    }

    /// Add a quad `a,b,c,d` (as triangles `abc`, `acd`). Its front side is the
    /// side `cross(b-a, c-a)` points to.
    pub fn add_quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, material: u32) {
        self.triangles.push(Triangle {
            tan: None,
            n: None,
            uv: None,
            v: [a, b, c],
            material,
        });
        self.triangles.push(Triangle {
            tan: None,
            n: None,
            uv: None,
            v: [a, c, d],
            material,
        });
    }

    /// Like [`Scene::add_quad`], but flips the winding if needed so the front
    /// side faces `towards`.
    pub fn add_quad_facing(&mut self, q: [Vec3; 4], towards: Vec3, material: u32) {
        let n = cross(sub(q[1], q[0]), sub(q[2], q[0]));
        if dot(n, sub(towards, q[0])) >= 0.0 {
            self.add_quad(q[0], q[1], q[2], q[3], material);
        } else {
            self.add_quad(q[0], q[3], q[2], q[1], material);
        }
    }

    /// Add a one-sided rectangular emitter (a softbox) centred at `centre`, `width` by `height`
    /// in its own plane, emitting `radiance` from the side `facing` points to. `facing` need not
    /// be unit length, and the plane's orientation about `facing` is arbitrary.
    pub fn add_softbox(
        &mut self,
        centre: Vec3,
        facing: Vec3,
        width: f32,
        height: f32,
        radiance: Vec3,
    ) -> Result<(), String> {
        let len = |a: Vec3| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        let fl = len(facing);
        if !(fl > 1e-6 && fl.is_finite()) {
            return Err("softbox facing must be a non-zero vector".into());
        }
        if !(width > 0.0 && height > 0.0 && width.is_finite() && height.is_finite()) {
            return Err("softbox width and height must be positive".into());
        }
        if radiance.iter().any(|c| !(*c >= 0.0 && c.is_finite())) {
            return Err("softbox radiance must be finite and non-negative".into());
        }
        let n = [facing[0] / fl, facing[1] / fl, facing[2] / fl];
        // Any axis not parallel to n gives a tangent; the cross products make an orthonormal frame.
        let helper = if n[1].abs() < 0.9 {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let cross = |a: Vec3, b: Vec3| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let u = cross(n, helper);
        let ul = len(u);
        let u = [u[0] / ul, u[1] / ul, u[2] / ul];
        let v = cross(n, u);
        let (hw, hh) = (width * 0.5, height * 0.5);
        let at = |sx: f32, sy: f32| {
            [
                centre[0] + u[0] * sx * hw + v[0] * sy * hh,
                centre[1] + u[1] * sx * hw + v[1] * sy * hh,
                centre[2] + u[2] * sx * hw + v[2] * sy * hh,
            ]
        };
        let quad = [at(-1.0, -1.0), at(1.0, -1.0), at(1.0, 1.0), at(-1.0, 1.0)];
        let towards = [centre[0] + n[0], centre[1] + n[1], centre[2] + n[2]];
        let mat = self.add_material([0.0; 3], radiance);
        self.add_quad_facing(quad, towards, mat);
        Ok(())
    }

    /// Add an axis-aligned box of half extents `half` centred at `center`,
    /// rotated by `yaw_deg` about the vertical axis through its centre.
    pub fn add_box(&mut self, center: Vec3, half: Vec3, yaw_deg: f32, material: u32) {
        let (s, c) = yaw_deg.to_radians().sin_cos();
        let corner = |sx: f32, sy: f32, sz: f32| -> Vec3 {
            let (x, y, z) = (sx * half[0], sy * half[1], sz * half[2]);
            [
                center[0] + c * x + s * z,
                center[1] + y,
                center[2] - s * x + c * z,
            ]
        };
        let p = |i: usize| {
            corner(
                (i & 1) as f32 * 2.0 - 1.0,
                ((i >> 1) & 1) as f32 * 2.0 - 1.0,
                ((i >> 2) & 1) as f32 * 2.0 - 1.0,
            )
        };
        for [a, b, cc, d] in [
            [0, 1, 3, 2],
            [4, 6, 7, 5],
            [0, 2, 6, 4],
            [1, 5, 7, 3],
            [0, 4, 5, 1],
            [2, 3, 7, 6],
        ] {
            self.add_quad(p(a), p(b), p(cc), p(d), material);
        }
    }

    /// Add a sphere.
    pub fn add_sphere(&mut self, center: Vec3, radius: f32, material: u32) {
        self.spheres.push(Sphere {
            center,
            radius,
            material,
        });
    }

    /// Classic Cornell box, room `x∈[-1,1], y∈[0,2], z∈[-1,1]`, open towards
    /// +z where the camera sits, with a tall box and a sphere. The light
    /// quad's albedo is zero so it only emits (identical in every renderer).
    /// Random Cornell-style room for denoiser training data (M5): five walls, a ceiling emitter and
    /// 1–4 random objects (diffuse, metal or glass), all drawn from `seed`. Deterministic per seed.
    pub fn random_room(seed: u64) -> Self {
        struct Rng(u64);
        impl Rng {
            fn next(&mut self) -> f32 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 >> 40) as f32 / (1u64 << 24) as f32
            }
            fn range(&mut self, lo: f32, hi: f32) -> f32 {
                lo + (hi - lo) * self.next()
            }
        }
        let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        for _ in 0..4 {
            r.next();
        }
        let mut s = Scene::new(Camera {
            origin: [r.range(-0.2, 0.2), r.range(0.9, 1.1), 3.9],
            target: [0.0, 1.0, 0.0],
            up: [0.0, 1.0, 0.0],
            vfov_deg: 40.0,
        });
        let centre = [0.0, 1.0, 0.0];
        let colour = |r: &mut Rng| {
            [
                r.range(0.05, 0.85),
                r.range(0.05, 0.85),
                r.range(0.05, 0.85),
            ]
        };
        // Scene style, per seed. Some rooms are uniformly lit enclosures (the furnace family, no
        // ceiling panel); some are glass-heavy (the glass families). The rest are ordinary rooms.
        let style = r.next();
        let enclosure = style < 0.2;
        let glassy = (0.2..0.45).contains(&style);
        // Walls: the Cornell layout, with random diffuse albedo, oriented into the room.
        // Enclosures glow uniformly from the walls.
        let wall_glow = if enclosure { r.range(0.3, 0.6) } else { 0.0 };
        let (x0, x1, y0, y1, z0, z1) = (-1.0f32, 1.0, 0.0, 2.0, -1.0, 1.0);
        let walls = [
            ([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]), // floor
            ([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]), // ceiling
            ([x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]), // back
            ([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]), // left
            ([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]), // right
        ];
        for (a, b, c, d) in walls {
            let m = s.add_material(colour(&mut r), [wall_glow; 3]);
            s.add_quad_facing([a, b, c, d], centre, m);
        }
        if !enclosure {
            // Ceiling emitter: a warm or cool panel under the ceiling.
            let power = r.range(6.0, 16.0);
            let tint = [r.range(0.8, 1.0), r.range(0.8, 1.0), r.range(0.8, 1.0)];
            let light = s.add_material(
                [0.0; 3],
                [power * tint[0], power * tint[1], power * tint[2]],
            );
            let (lx, lz, ly) = (r.range(0.2, 0.5), r.range(0.2, 0.5), 1.98);
            s.add_quad_facing(
                [[-lx, ly, -lz], [lx, ly, -lz], [lx, ly, lz], [-lx, ly, lz]],
                centre,
                light,
            );
        }
        // Objects resting in the room. Glass-heavy rooms have more objects, mostly glass.
        let objects = if glassy {
            2 + (r.next() * 3.0) as u32
        } else {
            1 + (r.next() * 4.0) as u32
        };
        for _ in 0..objects {
            let kind = if glassy && r.next() < 0.7 {
                0.9
            } else {
                r.next()
            };
            let material = if kind < 0.5 {
                s.add_material(colour(&mut r), [0.0; 3])
            } else if kind < 0.75 {
                let albedo = colour(&mut r);
                let roughness = r.range(0.05, 0.5);
                s.add_principled(albedo, 1.0, roughness, 0.5)
            } else {
                s.add_glass(1.5)
            };
            let x = r.range(-0.6, 0.6);
            let z = r.range(-0.6, 0.4);
            if r.next() < 0.5 {
                let radius = r.range(0.15, 0.35);
                s.add_sphere([x, radius, z], radius, material);
            } else {
                let half = [r.range(0.15, 0.35), r.range(0.15, 0.4), r.range(0.15, 0.35)];
                s.add_box([x, half[1], z], half, r.range(0.0, 90.0), material);
            }
        }
        // Prisms: a random convex glass prism (3–5 sides) in about 40% of rooms, with random size,
        // index of refraction, dispersion and yaw. Not the glass-prism builtin: its shape and
        // placement are drawn per seed from the family.
        if r.next() < 0.4 {
            let sides = 3 + (r.next() * 3.0) as usize;
            let radius = r.range(0.3, 0.5);
            let mut angles: Vec<f32> = (0..sides)
                .map(|_| r.range(0.0, std::f32::consts::TAU))
                .collect();
            angles.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let cross: Vec<[f32; 2]> = angles
                .iter()
                .map(|&t| {
                    let rr = radius * r.range(0.7, 1.0);
                    [rr * t.cos(), rr * t.sin()]
                })
                .collect();
            let ior = r.range(1.3, 1.7);
            let glass = if r.next() < 0.5 {
                s.add_glass(ior)
            } else {
                s.add_dispersive_glass(ior, r.range(0.0, 0.01))
            };
            let centre = [r.range(-0.4, 0.4), r.range(0.6, 0.85), r.range(-0.5, 0.2)];
            let half_len = r.range(0.2, 0.5);
            s.add_prism(
                &cross,
                -half_len,
                half_len,
                centre,
                r.range(0.0, 360.0),
                glass,
            );
        }
        s
    }

    /// Convex prism: `cross` is a convex polygon in the (y, z) plane, extruded along x over
    /// `[x0, x1]`, then yawed by `yaw_deg` about the vertical axis and moved to `centre`. Faces are
    /// wound outward, so the prism is a closed refracting volume for any material.
    pub fn add_prism(
        &mut self,
        poly: &[[f32; 2]],
        x0: f32,
        x1: f32,
        centre: Vec3,
        yaw_deg: f32,
        material: u32,
    ) {
        let n = poly.len();
        if n < 3 {
            return;
        }
        let (sn, cs) = yaw_deg.to_radians().sin_cos();
        let rot = |p: Vec3| {
            [
                cs * p[0] + sn * p[2] + centre[0],
                p[1] + centre[1],
                -sn * p[0] + cs * p[2] + centre[2],
            ]
        };
        let pt = |x: f32, p: [f32; 2]| [x, p[0], p[1]];
        let mut g = [0.0f32; 2];
        for p in poly {
            g[0] += p[0] / n as f32;
            g[1] += p[1] / n as f32;
        }
        let mut tris: Vec<(Vec3, Vec3, Vec3, Vec3)> = Vec::new();
        // Sides: a quad per edge, outward point beyond the edge midpoint.
        for i in 0..n {
            let (a, b) = (poly[i], poly[(i + 1) % n]);
            let mid = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
            let (ey, ez) = (b[0] - a[0], b[1] - a[1]);
            let len = (ey * ey + ez * ez).sqrt().max(1e-9);
            let mut n2 = [ez / len, -ey / len];
            if n2[0] * (mid[0] - g[0]) + n2[1] * (mid[1] - g[1]) < 0.0 {
                n2 = [-n2[0], -n2[1]];
            }
            let out = rot(pt(0.0, [mid[0] + 5.0 * n2[0], mid[1] + 5.0 * n2[1]]));
            let q = [
                rot(pt(x0, a)),
                rot(pt(x1, a)),
                rot(pt(x1, b)),
                rot(pt(x0, b)),
            ];
            tris.push((q[0], q[1], q[2], out));
            tris.push((q[0], q[2], q[3], out));
        }
        // Caps: a fan per end, outward point beyond the end.
        for (x, dir) in [(x0, -1.0f32), (x1, 1.0)] {
            let out = rot(pt(x + 5.0 * dir, g));
            for i in 1..n - 1 {
                tris.push((
                    rot(pt(x, poly[0])),
                    rot(pt(x, poly[i])),
                    rot(pt(x, poly[i + 1])),
                    out,
                ));
            }
        }
        for (a, b, c, out) in tris {
            let v = if dot(cross(sub(b, a), sub(c, a)), sub(out, a)) >= 0.0 {
                [a, b, c]
            } else {
                [a, c, b]
            };
            self.triangles.push(Triangle {
                v,
                material,
                n: None,
                uv: None,
                tan: None,
            });
        }
    }

    /// The Cornell box (M1 validation reference): white, red and green walls, a ceiling light.
    pub fn cornell_box() -> Self {
        let mut s = Scene::new(Camera {
            origin: [0.0, 1.0, 3.9],
            target: [0.0, 1.0, 0.0],
            up: [0.0, 1.0, 0.0],
            vfov_deg: 40.0,
        });
        let white = s.add_material([0.73, 0.73, 0.73], [0.0; 3]);
        let red = s.add_material([0.63, 0.065, 0.05], [0.0; 3]);
        let green = s.add_material([0.14, 0.45, 0.091], [0.0; 3]);
        let light = s.add_material([0.0; 3], [14.0, 12.0, 8.0]);
        let (x0, x1, y0, y1, z0, z1) = (-1.0, 1.0, 0.0, 2.0, -1.0, 1.0);
        s.add_quad(
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y0, z1],
            [x0, y0, z1],
            white,
        ); // floor
        s.add_quad(
            [x0, y1, z0],
            [x0, y1, z1],
            [x1, y1, z1],
            [x1, y1, z0],
            white,
        ); // ceiling
        s.add_quad(
            [x0, y0, z0],
            [x0, y1, z0],
            [x1, y1, z0],
            [x1, y0, z0],
            white,
        ); // back
        s.add_quad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], red); // left
        s.add_quad(
            [x1, y0, z0],
            [x1, y1, z0],
            [x1, y1, z1],
            [x1, y0, z1],
            green,
        ); // right
        let (l, h) = (0.35, y1 - 0.001);
        s.add_quad([-l, h, -l], [l, h, -l], [l, h, l], [-l, h, l], light); // light, faces -y
        s.add_box([-0.4, 0.6, -0.35], [0.3, 0.6, 0.3], 20.0, white);
        s.add_sphere([0.5, 0.4, 0.3], 0.4, white);
        s
    }

    /// White-furnace scene: albedo-`albedo` sphere (radius 1) under a uniform
    /// environment of radiance 1. Convex, so the expected image is exactly
    /// `albedo` on the sphere and 1 on the background.
    /// Dispersion test scene (Mitsuba comparison): a dispersive glass sphere (BK7-like,
    /// n = 1.5046 + 0.0042 / λ²) in front of a backdrop whose left half is coloured
    /// (0.8, 0.3, 0.2) and whose right half is grey (0.5), under a uniform environment of 1.
    /// The edge between the halves is refracted by the sphere, so dispersion shows as colour
    /// fringes. Camera 5 units back, vertical fov 30°.
    pub fn glass_edge() -> Self {
        Self::glass_edge_with(0.0042)
    }

    /// `glass_edge` with Cauchy coefficient `cauchy_b` (0 = constant index 1.5046).
    pub fn glass_edge_with(cauchy_b: f32) -> Self {
        let mut scene = Scene::new(Camera {
            origin: [0.0, 0.0, 5.0],
            target: [0.0; 3],
            up: [0.0, 1.0, 0.0],
            vfov_deg: 30.0,
        });
        let left = scene.add_material([0.8, 0.3, 0.2], [0.0; 3]);
        let right = scene.add_material([0.5; 3], [0.0; 3]);
        let glass = scene.add_dispersive_glass(1.5046, cauchy_b);
        let towards = [0.0, 0.0, 5.0];
        scene.add_quad_facing(
            [
                [-10.0, -10.0, -3.0],
                [0.0, -10.0, -3.0],
                [0.0, 10.0, -3.0],
                [-10.0, 10.0, -3.0],
            ],
            towards,
            left,
        );
        scene.add_quad_facing(
            [
                [0.0, -10.0, -3.0],
                [10.0, -10.0, -3.0],
                [10.0, 10.0, -3.0],
                [0.0, 10.0, -3.0],
            ],
            towards,
            right,
        );
        scene.add_sphere([0.0; 3], 1.0, glass);
        scene.environment = [1.0; 3];
        scene
    }

    /// Glass-and-water caustic: a sphere of water (IOR 1.33, smooth dielectric, a stand-in
    /// for a glass of water) resting on a white diffuse floor. A small area light sits
    /// above it and there is no environment light, so the floor caustic under the sphere
    /// is the only path that reaches the floor through a specular refractor. Used by the
    /// M6 caustic baseline and the manifold NEE comparison.
    pub fn glass_water_caustic() -> Self {
        let mut scene = Scene::new(Camera {
            origin: [0.0, 1.4, 4.2],
            target: [0.0, 0.35, 0.0],
            up: [0.0, 1.0, 0.0],
            vfov_deg: 40.0,
        });
        let floor = scene.add_material([0.8, 0.8, 0.8], [0.0; 3]);
        let lamp = scene.add_material([0.0; 3], [60.0, 60.0, 60.0]);
        let water = scene.add_glass(1.33);
        // Floor, a 4 × 4 square centred on the origin.
        scene.add_quad_facing(
            [
                [-2.0, 0.0, -2.0],
                [2.0, 0.0, -2.0],
                [2.0, 0.0, 2.0],
                [-2.0, 0.0, 2.0],
            ],
            [0.0, 1.0, 0.0],
            floor,
        );
        // Small square light facing down, 2 units above the floor.
        scene.add_quad_facing(
            [
                [-0.15, 2.0, -0.15],
                [0.15, 2.0, -0.15],
                [0.15, 2.0, 0.15],
                [-0.15, 2.0, 0.15],
            ],
            [0.0, 0.0, 0.0],
            lamp,
        );
        // Water sphere resting on the floor.
        scene.add_sphere([0.0, 0.6, 0.0], 0.6, water);
        scene.environment = [0.0; 3];
        scene
    }

    /// Dispersion scene with a triangular prism (BK7-like, n = 1.5046 + 0.0042 / λ²).
    /// The prism runs along x (from −1.5 to 1.5). Its cross-section is a triangle in the
    /// y–z plane, with vertices (y, z) = (−1, −0.8), (1, −0.8) and (0, 0.9), so the apex faces
    /// the camera. Behind it, at z = −3, the backdrop is stripes of unit height, alternately
    /// white and black. Light refracted by the prism spreads vertically, and each edge
    /// appears as a spectrum. Camera 5 units back, vertical fov 30°, no environment.
    pub fn glass_prism() -> Self {
        let mut scene = Scene::new(Camera {
            origin: [0.0, 0.0, 5.0],
            target: [0.0; 3],
            up: [0.0, 1.0, 0.0],
            vfov_deg: 30.0,
        });
        let lit = scene.add_material([0.0; 3], [1.0; 3]);
        let dark = scene.add_material([0.0; 3], [0.0; 3]);
        let glass = scene.add_dispersive_glass(1.5046, 0.0042);
        let towards = [0.0, 0.0, 5.0];
        // Horizontal stripes of unit height, alternately white and black, so the prism
        // always refracts some edge into view.
        for j in 0..8 {
            let y0 = -4.0 + j as f32;
            let mat = if j % 2 == 0 { lit } else { dark };
            scene.add_quad_facing(
                [
                    [-10.0, y0, -3.0],
                    [10.0, y0, -3.0],
                    [10.0, y0 + 1.0, -3.0],
                    [-10.0, y0 + 1.0, -3.0],
                ],
                towards,
                mat,
            );
        }
        // Prism: cross-section (y, z) triangle, extruded along x in [−1.5, 1.5].
        let (x0, x1) = (-1.5f32, 1.5f32);
        let tri = [[-1.0f32, -0.8], [1.0, -0.8], [0.0, 0.9]];
        let g = [
            (tri[0][0] + tri[1][0] + tri[2][0]) / 3.0,
            (tri[0][1] + tri[1][1] + tri[2][1]) / 3.0,
        ];
        let pt = |x: f32, p: [f32; 2]| [x, p[0], p[1]];
        for i in 0..3 {
            let (a, b) = (tri[i], tri[(i + 1) % 3]);
            let mid = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
            let (ey, ez) = (b[0] - a[0], b[1] - a[1]);
            let len = (ey * ey + ez * ez).sqrt();
            // Outward 2D normal: the perpendicular that points away from the centroid.
            let mut n2 = [ez / len, -ey / len];
            if n2[0] * (mid[0] - g[0]) + n2[1] * (mid[1] - g[1]) < 0.0 {
                n2 = [-n2[0], -n2[1]];
            }
            let far = [0.0, mid[0] + 5.0 * n2[0], mid[1] + 5.0 * n2[1]];
            scene.add_quad_facing([pt(x0, a), pt(x1, a), pt(x1, b), pt(x0, b)], far, glass);
        }
        for (x, outward) in [(x0, -1.0f32), (x1, 1.0)] {
            let mut v = [pt(x, tri[0]), pt(x, tri[1]), pt(x, tri[2])];
            let e1 = [v[1][0] - v[0][0], v[1][1] - v[0][1], v[1][2] - v[0][2]];
            let e2 = [v[2][0] - v[0][0], v[2][1] - v[0][1], v[2][2] - v[0][2]];
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            if n[0] * outward < 0.0 {
                v.swap(1, 2);
            }
            scene.triangles.push(Triangle {
                v,
                material: glass,
                n: None,
                uv: None,
                tan: None,
            });
        }
        scene.environment = [0.0; 3];
        scene
    }

    /// Grey sphere under a uniform environment (white furnace test).
    pub fn furnace_sphere(albedo: f32) -> Self {
        let mut s = Scene::new(Camera {
            origin: [0.0, 0.0, 4.0],
            target: [0.0; 3],
            up: [0.0, 1.0, 0.0],
            vfov_deg: 30.0,
        });
        let m = s.add_material([albedo; 3], [0.0; 3]);
        s.add_sphere([0.0; 3], 1.0, m);
        s.environment = [1.0; 3];
        s
    }

    /// Interreflection furnace: camera inside a closed cube (half edge 2) of
    /// albedo ρ whose inner faces emit `1 - ρ`. For any closed enclosure with
    /// uniform emission `e` and Lambertian albedo ρ the rendering equation gives
    /// `L = e / (1 - ρ)` everywhere, so every pixel must converge to 1.
    pub fn furnace_enclosure(albedo: f32) -> Self {
        let mut s = Scene::new(Camera {
            origin: [0.0; 3],
            target: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            vfov_deg: 60.0,
        });
        let m = s.add_material([albedo; 3], [1.0 - albedo; 3]);
        let h = 2.0;
        let c = |sx: f32, sy: f32, sz: f32| [sx * h, sy * h, sz * h];
        let faces = [
            [
                c(-1., -1., -1.),
                c(1., -1., -1.),
                c(1., -1., 1.),
                c(-1., -1., 1.),
            ],
            [
                c(-1., 1., -1.),
                c(1., 1., -1.),
                c(1., 1., 1.),
                c(-1., 1., 1.),
            ],
            [
                c(-1., -1., -1.),
                c(1., -1., -1.),
                c(1., 1., -1.),
                c(-1., 1., -1.),
            ],
            [
                c(-1., -1., 1.),
                c(1., -1., 1.),
                c(1., 1., 1.),
                c(-1., 1., 1.),
            ],
            [
                c(-1., -1., -1.),
                c(-1., 1., -1.),
                c(-1., 1., 1.),
                c(-1., -1., 1.),
            ],
            [
                c(1., -1., -1.),
                c(1., 1., -1.),
                c(1., 1., 1.),
                c(1., -1., 1.),
            ],
        ];
        for q in faces {
            s.add_quad_facing(q, [0.0; 3], m);
        }
        s
    }

    /// Deterministic random triangle soup (`n` small diffuse triangles inside
    /// `[-5, 5]³`) under a unit environment. A BVH stress scene: traversal must
    /// agree with brute force. `seed` selects the layout.
    pub fn triangle_soup(n: usize, seed: u64) -> Self {
        let mut rng = seed | 1;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 40) as f32 / (1u64 << 24) as f32
        };
        let mut s = Scene::new(Camera {
            origin: [0.0, 0.0, 14.0],
            target: [0.0; 3],
            up: [0.0, 1.0, 0.0],
            vfov_deg: 45.0,
        });
        let m = s.add_material([0.6, 0.5, 0.4], [0.0; 3]);
        for _ in 0..n {
            let c = [0, 1, 2].map(|_| next() * 10.0 - 5.0);
            let v = [0, 1, 2].map(|_| add(c, [0, 1, 2].map(|_| next() * 1.2 - 0.6)));
            s.triangles.push(Triangle {
                tan: None,
                n: None,
                uv: None,
                v,
                material: m,
            });
        }
        s.environment = [1.0; 3];
        s
    }

    /// Look up a built-in scene by name.
    pub fn builtin(name: &str) -> Option<Self> {
        match name {
            "cornell" => Some(Self::cornell_box()),
            "furnace" => Some(Self::furnace_sphere(1.0)),
            "furnace-0.5" => Some(Self::furnace_sphere(0.5)),
            "furnace-inside" => Some(Self::furnace_enclosure(0.5)),
            "soup" => Some(Self::triangle_soup(3000, 1)),
            "glass-edge" => Some(Self::glass_edge()),
            "glass-edge-const" => Some(Self::glass_edge_with(0.0)),
            "glass-prism" => Some(Self::glass_prism()),
            "glass-water-caustic" => Some(Self::glass_water_caustic()),
            _ => None,
        }
    }

    /// Names accepted by [`Scene::builtin`].
    pub const BUILTIN_NAMES: &'static [&'static str] = &[
        "cornell",
        "glass-edge",
        "glass-prism",
        "glass-water-caustic",
        "furnace",
        "furnace-0.5",
        "furnace-inside",
        "soup",
    ];

    /// Add a reusable mesh. Errors for an empty mesh or one that emits light
    /// (instanced geometry is not in the light list).
    pub fn add_prototype(&mut self, triangles: Vec<Triangle>) -> Result<u32, String> {
        if triangles.is_empty() {
            return Err("empty prototype".into());
        }
        let emits = triangles.iter().any(|t| {
            let m = &self.materials[t.material as usize];
            m.emission.iter().any(|&e| e > 0.0) || m.emissive_tex.is_some()
        });
        if emits {
            return Err("instanced prototypes cannot emit light".into());
        }
        self.prototypes.push(triangles);
        Ok((self.prototypes.len() - 1) as u32)
    }

    /// Place prototype `prototype` with an object-to-world affine transform
    /// (column-major, `transform[c][r]`, last row `[0, 0, 0, 1]`).
    /// Moves or re-orients an existing instance. Scene edits go through this, so a loaded
    /// object keeps its identity and only its transform changes.
    pub fn set_instance_transform(
        &mut self,
        index: u32,
        transform: [[f32; 4]; 4],
    ) -> Result<(), String> {
        let inst = self
            .instances
            .get_mut(index as usize)
            .ok_or_else(|| format!("no instance {index}"))?;
        inst.transform = transform;
        Ok(())
    }

    pub fn add_instance(&mut self, prototype: u32, transform: [[f32; 4]; 4]) -> u32 {
        self.instances.push(Instance {
            prototype,
            transform,
        });
        (self.instances.len() - 1) as u32
    }

    /// Build the two-level acceleration structure and flatten everything into GPU
    /// buffers.
    ///
    /// Triangles: the static geometry (if any) comes first, then each prototype.
    /// Each mesh has its own BVH (BLAS); all nodes share one array with absolute
    /// indices. Instances are placed by a TLAS over their world bounds, appended to
    /// the same node array. `aux` holds, as `vec4`s: a header
    /// `[tlas_root, instance_count, sphere_count, _]` (integers as numeric f32 values), then per sphere `[centre, radius]` and `[material, _, _, _]`, then per
    /// instance: 3 rows of the inverse transform (`row_r = (inv[0][r], inv[1][r], inv[2][r], inv[3][r])`),
    /// the three columns of the forward 3×3 (for normals), and `[blas_root, _, _, _]`.
    /// Instance 0 is the static geometry with the identity transform, when present.
    pub fn to_gpu(&self) -> GpuScene {
        let mut protos: Vec<Vec<Triangle>> = Vec::new();
        if !self.triangles.is_empty() {
            protos.push(self.triangles.clone());
        }
        let static_protos = protos.len() as u32;
        let static_tris = protos.first().map_or(0, |p| p.len());
        protos.extend(self.prototypes.iter().cloned());

        let mut nodes: Vec<GpuBvhNode> = Vec::new();
        let mut triangles: Vec<GpuTriangle> = Vec::new();
        let mut vertex_attrs: Vec<VertexAttr> = Vec::new();
        let mut roots: Vec<u32> = Vec::new();
        let mut local_bounds: Vec<bvh::Aabb> = Vec::new();
        for tris_in in &protos {
            let mut tris = tris_in.clone();
            let local = bvh::build(&mut tris);
            let node_base = nodes.len() as u32;
            let tri_base = triangles.len() as u32;
            roots.push(node_base);
            local_bounds.push(bvh::Aabb {
                min: local[0].bmin,
                max: local[0].bmax,
            });
            for mut n in local {
                if n.count > 0 {
                    n.left_first += tri_base;
                } else {
                    n.left_first += node_base;
                }
                nodes.push(n);
            }
            for t in &tris {
                triangles.push(GpuTriangle::from(t));
                let flat = normalize(cross(sub(t.v[1], t.v[0]), sub(t.v[2], t.v[0])));
                for k in 0..3 {
                    let n = t.n.map_or(flat, |n| normalize(n[k]));
                    let uv = t.uv.map_or([0.0, 0.0], |u| u[k]);
                    vertex_attrs.push(VertexAttr {
                        n,
                        u: uv[0],
                        v: [uv[1], 0.0],
                        _p: [0.0; 2],
                        tan: t.tan.map_or([0.0; 4], |tn| tn[k]),
                    });
                }
            }
        }

        // Emitters: static geometry only (it occupies the first triangles).
        let mut emitters = Vec::new();
        let mut cdf = 0.0f32;
        for (i, t) in triangles.iter().enumerate().take(static_tris) {
            let mat = &self.materials[t.material as usize];
            if mat.emission.iter().any(|&e| e > 0.0) || mat.emissive_tex.is_some() {
                let area = 0.5 * length(cross(t.e1, t.e2));
                cdf += area;
                emitters.push(GpuEmitter {
                    tri: i as u32,
                    area,
                    cdf,
                    _p0: 0,
                });
            }
        }

        // Instance records: static geometry (identity) first, then user instances.
        let mut records: Vec<(u32, [[f32; 4]; 4])> = Vec::new();
        if static_protos == 1 {
            records.push((0, IDENTITY));
        }
        for inst in &self.instances {
            records.push((inst.prototype + static_protos, inst.transform));
        }
        let inst_bounds: Vec<bvh::Aabb> = records
            .iter()
            .map(|(p, m)| transformed_bounds(&local_bounds[*p as usize], m))
            .collect();
        let tlas = bvh::build_tlas(&inst_bounds);
        let tlas_base = nodes.len() as u32;
        for mut n in tlas {
            if n.count == 0 {
                n.left_first += tlas_base;
            }
            nodes.push(n);
        }

        // Integers are stored as numeric f32 values (exact below 2^24), never as bit
        // patterns: small integer bit patterns are denormal floats, which GPUs flush to zero.
        let tlas_root = if records.is_empty() { 0 } else { tlas_base };
        assert!(
            nodes.len() < (1 << 24) && records.len() < (1 << 24),
            "scene exceeds the exact-integer range of the aux layout"
        );
        let mut aux: Vec<[f32; 4]> = vec![[
            tlas_root as f32,
            records.len() as f32,
            self.spheres.len() as f32,
            0.0,
        ]];
        for s in &self.spheres {
            aux.push([s.center[0], s.center[1], s.center[2], s.radius]);
            aux.push([s.material as f32, 0.0, 0.0, 0.0]);
        }
        for (p, m) in &records {
            let inv = affine_inverse(m);
            aux.extend((0..3).map(|r| [inv[0][r], inv[1][r], inv[2][r], inv[3][r]]));
            aux.extend(m.iter().take(3).map(|col| [col[0], col[1], col[2], 0.0]));
            aux.push([roots[*p as usize] as f32, 0.0, 0.0, 0.0]);
        }

        GpuScene {
            nodes,
            emitters,
            light_area: cdf,
            triangles,
            aux,
            materials: self
                .materials
                .iter()
                .map(|m| GpuMaterial {
                    albedo: m.albedo,
                    metallic: m.metallic,
                    emission: m.emission,
                    roughness: m.roughness,
                    specular: m.specular,
                    base_tex: m.base_tex.map_or(-1, |i| i as i32),
                    mr_tex: m.mr_tex.map_or(-1, |i| i as i32),
                    normal_tex: m.normal_tex.map_or(-1, |i| i as i32),
                    emissive_tex: m.emissive_tex.map_or(-1, |i| i as i32),
                    ior: m.ior,
                    transmission: m.transmission,
                    cauchy_b: m.cauchy_b,
                })
                .collect(),
            vertex_attrs,
            base_layers: self.base_textures.len() as u32,
            base_pixels: self.base_textures.concat(),
            mr_layers: self.mr_textures.len() as u32,
            mr_pixels: self.mr_textures.concat(),
            normal_layers: self.normal_textures.len() as u32,
            normal_pixels: self.normal_textures.concat(),
            emissive_layers: self.emissive_textures.len() as u32,
            emissive_pixels: self.emissive_textures.concat(),
            env_floats: self
                .envmap
                .as_ref()
                .map_or_else(Vec::new, |e| e.to_floats()),
        }
    }

    /// JSON description consumed by `tests/scripts/render_mitsuba.py`.
    pub fn to_json(&self, width: u32, height: u32, max_bounces: u32) -> String {
        let v3 = |v: Vec3| format!("[{:?},{:?},{:?}]", v[0], v[1], v[2]);
        let mats: Vec<String> = self
            .materials
            .iter()
            .map(|m| {
                format!(
                    "{{\"albedo\":{},\"emission\":{}}}",
                    v3(m.albedo),
                    v3(m.emission)
                )
            })
            .collect();
        let tris: Vec<String> = self
            .triangles
            .iter()
            .map(|t| {
                format!(
                    "{{\"v\":[{},{},{}],\"material\":{}}}",
                    v3(t.v[0]),
                    v3(t.v[1]),
                    v3(t.v[2]),
                    t.material
                )
            })
            .collect();
        let sph: Vec<String> = self
            .spheres
            .iter()
            .map(|s| {
                format!(
                    "{{\"center\":{},\"radius\":{:?},\"material\":{}}}",
                    v3(s.center),
                    s.radius,
                    s.material
                )
            })
            .collect();
        format!(
            "{{\"width\":{width},\"height\":{height},\"max_bounces\":{max_bounces},\
\"camera\":{{\"origin\":{},\"target\":{},\"up\":{},\"vfov_deg\":{:?}}},\
\"environment\":{},\"materials\":[{}],\"triangles\":[{}],\"spheres\":[{}]}}\n",
            v3(self.camera.origin),
            v3(self.camera.target),
            v3(self.camera.up),
            self.camera.vfov_deg,
            v3(self.environment),
            mats.join(","),
            tris.join(","),
            sph.join(",")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_faces_down() {
        let s = Scene::cornell_box();
        let light = s.triangles.iter().find(|t| t.material == 3).unwrap();
        let n = cross(sub(light.v[1], light.v[0]), sub(light.v[2], light.v[0]));
        assert!(n[1] < 0.0, "emitter must face -y, got {n:?}");
    }

    #[test]
    fn camera_basis_is_orthonormal_and_right_handed() {
        let u = Scene::cornell_box().camera.uniforms(1.0);
        assert!(dot(u.right, u.up).abs() < 1e-6);
        assert!(dot(u.right, u.forward).abs() < 1e-6);
        // Looking down -z with +y up, +x is to the right of the image.
        assert!(u.right[0] > 0.99);
        assert!(u.up[1] > 0.99);
    }

    #[test]
    fn enclosure_faces_point_inward() {
        let s = Scene::furnace_enclosure(0.5);
        assert_eq!(s.triangles.len(), 12);
        for t in &s.triangles {
            let n = cross(sub(t.v[1], t.v[0]), sub(t.v[2], t.v[0]));
            assert!(dot(n, sub([0.0; 3], t.v[0])) > 0.0);
        }
    }

    #[test]
    fn builtins_exist() {
        for n in Scene::BUILTIN_NAMES {
            assert!(Scene::builtin(n).is_some());
        }
    }
}

#[cfg(test)]
mod instancing_tests {
    use super::*;

    #[test]
    fn affine_inverse_is_an_inverse() {
        // A rotation about y, a non-uniform scale and a translation.
        let (s, c) = 0.7f32.sin_cos();
        let m = [
            [2.0 * c, 0.0, -2.0 * s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [s, 0.0, c, 0.0],
            [3.0, -1.0, 2.0, 1.0],
        ];
        let inv = affine_inverse(&m);
        for p in [[0.3f32, -0.7, 1.9], [5.0, 2.0, -3.0]] {
            let w = [0, 1, 2].map(|r| m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r]);
            let back = [0, 1, 2]
                .map(|r| inv[0][r] * w[0] + inv[1][r] * w[1] + inv[2][r] * w[2] + inv[3][r]);
            for k in 0..3 {
                assert!((back[k] - p[k]).abs() < 1e-4, "{back:?} vs {p:?}");
            }
        }
    }

    #[test]
    fn instance_bounds_contain_transformed_geometry() {
        let local = bvh::Aabb {
            min: [-1.0; 3],
            max: [1.0; 3],
        };
        let m = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0, 1.0],
        ];
        let b = transformed_bounds(&local, &m);
        assert_eq!(b.min, [9.0, -1.0, -1.0]);
        assert_eq!(b.max, [11.0, 1.0, 1.0]);
    }
}
