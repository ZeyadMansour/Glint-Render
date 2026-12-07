//! glTF 2.0 import (M2). Loads triangle primitives with node transforms,
//! per-vertex normals and texture coordinates, the metallic-roughness and
//! base-colour **textures** (resampled to `TEXTURE_SIZE_PX`), and the
//! metallic-roughness factors.
//!
//! Not yet read: emissive textures (an emissive factor whose texture is not
//! sampled is dropped, since it would light the whole surface), normal maps,
//! `KHR_materials_emissive_strength`.
//!
//! Spec: Khronos glTF 2.0 (https://registry.khronos.org/glTF/specs/2.0/).

use std::{collections::HashMap, path::Path};

use glint_core::{Camera, Scene, Triangle, math::*, settings::TEXTURE_SIZE_PX};

/// glTF import failure.
#[derive(Debug, thiserror::Error)]
pub enum GltfError {
    /// Parsing or buffer/image loading failed.
    #[error("gltf: {0}")]
    Gltf(#[from] gltf::Error),
    /// The file has no triangle geometry.
    #[error("no triangle geometry found in {0}")]
    Empty(String),
}

/// Which material slot a texture feeds; decides its colour space and array.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum TexKind {
    Base,
    MetallicRoughness,
    Normal,
    Emissive,
}

/// Loaded scene plus its world-space bounds.
pub struct GltfScene {
    /// Triangles, materials and textures. The camera and light are set by [`GltfScene::frame`].
    pub scene: Scene,
    /// Minimum corner of the world-space bounds.
    pub bounds_min: Vec3,
    /// Maximum corner of the world-space bounds.
    pub bounds_max: Vec3,
    /// Mesh nodes kept as editable objects: each is an instance of its own prototype, so its
    /// transform can change after loading (see `Scene::set_instance_transform`).
    pub objects: Vec<Object>,
}

/// One editable mesh node of a loaded glTF.
#[derive(Clone, Debug, PartialEq)]
pub struct Object {
    /// The node's name in the file, or `node<index>` when it has none.
    pub name: String,
    /// Index into `scene.instances`.
    pub instance: u32,
}

/// Column-major 4×4 transform applied to points.
fn transform_point(m: &[[f32; 4]; 4], p: Vec3) -> Vec3 {
    [0, 1, 2].map(|i| m[0][i] * p[0] + m[1][i] * p[1] + m[2][i] * p[2] + m[3][i])
}

/// Normal transform by the inverse transpose of the upper 3×3 block, via
/// cofactors: `(b×c)·n_x + (c×a)·n_y + (a×b)·n_z`, where a, b, c are the columns.
fn transform_normal(m: &[[f32; 4]; 4], n: Vec3) -> Vec3 {
    let a = [m[0][0], m[0][1], m[0][2]];
    let b = [m[1][0], m[1][1], m[1][2]];
    let c = [m[2][0], m[2][1], m[2][2]];
    let v = add(
        add(scale(cross(b, c), n[0]), scale(cross(c, a), n[1])),
        scale(cross(a, b), n[2]),
    );
    if length(v) > 0.0 { normalize(v) } else { n }
}

/// Direction transform by the upper 3×3 block (not normalised).
fn transform_dir(m: &[[f32; 4]; 4], d: Vec3) -> Vec3 {
    [0, 1, 2].map(|r| m[0][r] * d[0] + m[1][r] * d[1] + m[2][r] * d[2])
}

/// Determinant of the upper-left 3×3 block (negative means mirrored).
fn det3(m: &[[f32; 4]; 4]) -> f32 {
    let a = |c: usize, r: usize| m[c][r];
    a(0, 0) * (a(1, 1) * a(2, 2) - a(2, 1) * a(1, 2))
        - a(1, 0) * (a(0, 1) * a(2, 2) - a(2, 1) * a(0, 2))
        + a(2, 0) * (a(0, 1) * a(1, 2) - a(1, 1) * a(0, 2))
}

fn identity() -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// `a · b` for column-major matrices.
fn mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = (0..4).map(|k| a[k][r] * b[c][k]).sum();
        }
    }
    out
}

/// Convert a decoded glTF image to RGBA8 at `TEXTURE_SIZE_PX` (triangle filter).
/// Returns `None` for pixel formats we do not handle (16-bit, float).
fn to_texture(img: &gltf::image::Data) -> Option<Vec<u8>> {
    use gltf::image::Format;
    let px = &img.pixels;
    let rgba: Vec<u8> = match img.format {
        Format::R8 => px.iter().flat_map(|&r| [r, r, r, 255]).collect(),
        Format::R8G8 => px
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|c| [c[0], c[0], c[0], c[1]])
            .collect(),
        Format::R8G8B8 => px
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect(),
        Format::R8G8B8A8 => px.clone(),
        _ => return None,
    };
    let buf = image::RgbaImage::from_raw(img.width, img.height, rgba)?;
    let t = TEXTURE_SIZE_PX;
    let resized = image::imageops::resize(&buf, t, t, image::imageops::FilterType::Triangle);
    Some(resized.into_raw())
}

/// Load the default scene (or every scene when none is marked default).
/// Non-triangle primitives are skipped.
pub fn load(path: impl AsRef<Path>) -> Result<GltfScene, GltfError> {
    let path = path.as_ref();
    let file = gltf::Gltf::open(path)?;
    let base = path.parent();
    let buffers = gltf::import_buffers(&file.document, base, file.blob)?;
    let images = gltf::import_images(&file.document, base, &buffers)?;
    build(
        &file.document,
        &buffers,
        &images,
        &path.display().to_string(),
    )
}

/// Load glTF JSON (or a GLB) from memory. External buffers and images are looked
/// up by their relative URI in `resources`. The browser build has no filesystem,
/// so it loads through this path.
pub fn load_from_memory(
    json: &[u8],
    resources: &HashMap<String, Vec<u8>>,
) -> Result<GltfScene, GltfError> {
    let file = gltf::Gltf::from_slice(json)?;
    let buffers = file
        .document
        .buffers()
        .map(|b| -> Result<gltf::buffer::Data, GltfError> {
            Ok(gltf::buffer::Data(match b.source() {
                gltf::buffer::Source::Bin => file.blob.clone().ok_or(gltf::Error::MissingBlob)?,
                gltf::buffer::Source::Uri(uri) => resource(resources, uri)?,
            }))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let images = file
        .document
        .images()
        .map(|img| -> Result<gltf::image::Data, GltfError> {
            let bytes = match img.source() {
                gltf::image::Source::View { view, .. } => {
                    let b = &buffers[view.buffer().index()].0;
                    b[view.offset()..view.offset() + view.length()].to_vec()
                }
                gltf::image::Source::Uri { uri, .. } => resource(resources, uri)?,
            };
            let rgba = image::load_from_memory(&bytes)
                .map_err(|e| gltf::Error::Io(std::io::Error::other(e)))?
                .to_rgba8();
            let (width, height) = rgba.dimensions();
            Ok(gltf::image::Data {
                pixels: rgba.into_raw(),
                format: gltf::image::Format::R8G8B8A8,
                width,
                height,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    build(&file.document, &buffers, &images, "<memory>")
}

fn resource(resources: &HashMap<String, Vec<u8>>, uri: &str) -> Result<Vec<u8>, GltfError> {
    resources.get(uri).cloned().ok_or_else(|| {
        GltfError::Gltf(gltf::Error::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("missing resource {uri}"),
        )))
    })
}

fn build(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
    origin: &str,
) -> Result<GltfScene, GltfError> {
    let mut scene = Scene::new(Camera {
        origin: [0.0, 0.0, 1.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        vfov_deg: 30.0,
    });
    // Textures are uploaded once per (image, target) and shared between materials.
    let mut tex_cache: HashMap<(usize, TexKind), Option<u32>> = HashMap::new();
    let mut material_ids: HashMap<Option<usize>, u32> = HashMap::new();
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);

    let mut texture_for = |scene: &mut Scene, image: usize, kind: TexKind| -> Option<u32> {
        *tex_cache.entry((image, kind)).or_insert_with(|| {
            let px = to_texture(images.get(image)?)?;
            let list = match kind {
                TexKind::Base => &mut scene.base_textures,
                TexKind::MetallicRoughness => &mut scene.mr_textures,
                TexKind::Normal => &mut scene.normal_textures,
                TexKind::Emissive => &mut scene.emissive_textures,
            };
            list.push(px);
            Some((list.len() - 1) as u32)
        })
    };

    let roots: Vec<gltf::Node> = match document.default_scene() {
        Some(s) => s.nodes().collect(),
        None => document
            .scenes()
            .flat_map(|s| s.nodes().collect::<Vec<_>>())
            .collect(),
    };
    let mut objects: Vec<Object> = Vec::new();
    let mut stack: Vec<(gltf::Node, [[f32; 4]; 4])> =
        roots.into_iter().map(|n| (n, identity())).collect();
    while let Some((node, parent)) = stack.pop() {
        let world = mul(&parent, &node.transform().matrix());
        for child in node.children() {
            stack.push((child, world));
        }
        let Some(mesh) = node.mesh() else { continue };
        let flip = det3(&world) < 0.0;
        // A node becomes an editable instance unless it is mirrored (instances keep the
        // baked orientation rules, so mirrors stay baked) or emits light (prototypes cannot).
        let instanced = !flip
            && mesh
                .primitives()
                .all(|p| p.material().emissive_factor() == [0.0; 3]);
        let xf = if instanced { identity() } else { world };
        let mut node_tris: Vec<Triangle> = Vec::new();
        for prim in mesh.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let reader = prim.reader(|b| Some(&buffers[b.index()]));
            let Some(positions) = reader.read_positions() else {
                continue;
            };
            let pos: Vec<Vec3> = positions.map(|p| transform_point(&xf, p)).collect();
            let normals: Option<Vec<Vec3>> = reader
                .read_normals()
                .map(|ns| ns.map(|n| transform_normal(&xf, n)).collect());
            let uvs: Option<Vec<[f32; 2]>> =
                reader.read_tex_coords(0).map(|t| t.into_f32().collect());
            // TANGENT: xyz transformed as a direction; handedness flips with a mirror.
            let tangents: Option<Vec<[f32; 4]>> = reader.read_tangents().map(|ts| {
                ts.map(|t| {
                    let d = transform_dir(&xf, [t[0], t[1], t[2]]);
                    let w = if flip { -t[3] } else { t[3] };
                    [d[0], d[1], d[2], w]
                })
                .collect()
            });
            let idx: Vec<u32> = match reader.read_indices() {
                Some(i) => i.into_u32().collect(),
                None => (0..pos.len() as u32).collect(),
            };

            let key = prim.material().index();
            let mat = match material_ids.get(&key) {
                Some(&m) => m,
                None => {
                    let m = prim.material();
                    let pbr = m.pbr_metallic_roughness();
                    let bc = pbr.base_color_factor();
                    let base_tex = pbr.base_color_texture().and_then(|t| {
                        texture_for(&mut scene, t.texture().source().index(), TexKind::Base)
                    });
                    let mr_tex = pbr.metallic_roughness_texture().and_then(|t| {
                        texture_for(
                            &mut scene,
                            t.texture().source().index(),
                            TexKind::MetallicRoughness,
                        )
                    });
                    let normal_tex = m.normal_texture().and_then(|t| {
                        texture_for(&mut scene, t.texture().source().index(), TexKind::Normal)
                    });
                    let emissive_tex = m.emissive_texture().and_then(|t| {
                        texture_for(&mut scene, t.texture().source().index(), TexKind::Emissive)
                    });
                    // KHR_materials_emissive_strength multiplies the emissive factor.
                    let strength = document
                        .as_json()
                        .materials
                        .get(m.index().unwrap_or(usize::MAX))
                        .and_then(|mj| mj.extensions.as_ref())
                        .and_then(|e| e.emissive_strength.as_ref())
                        .map_or(1.0, |es| es.emissive_strength.0);
                    let emissive = m.emissive_factor();
                    let id = scene.materials.len() as u32;
                    scene.materials.push(glint_core::Material {
                        albedo: [bc[0], bc[1], bc[2]],
                        emission: scale(emissive, strength),
                        metallic: pbr.metallic_factor(),
                        roughness: pbr.roughness_factor(),
                        specular: 0.5,
                        transmission: 0.0,
                        ior: 1.5,
                        cauchy_b: 0.0,
                        base_tex,
                        mr_tex,
                        normal_tex,
                        emissive_tex,
                    });
                    material_ids.insert(key, id);
                    id
                }
            };

            for tri in idx.as_chunks::<3>().0.iter() {
                let corners = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                let mut v = corners.map(|i| pos[i]);
                let mut n = normals.as_ref().map(|ns| corners.map(|i| ns[i]));
                let mut uv = uvs.as_ref().map(|t| corners.map(|i| t[i]));
                let mut tan = tangents.as_ref().map(|t| corners.map(|i| t[i]));
                if flip {
                    v.swap(1, 2);
                    if let Some(n) = n.as_mut() {
                        n.swap(1, 2);
                    }
                    if let Some(u) = uv.as_mut() {
                        u.swap(1, 2);
                    }
                    if let Some(t) = tan.as_mut() {
                        t.swap(1, 2);
                    }
                }
                // Bounds are world-space: an instanced node's local points go through `world`.
                let wv = if instanced {
                    v.map(|p| transform_point(&world, p))
                } else {
                    v
                };
                for p in &wv {
                    for c in 0..3 {
                        lo[c] = lo[c].min(p[c]);
                        hi[c] = hi[c].max(p[c]);
                    }
                }
                node_tris.push(Triangle {
                    v,
                    material: mat,
                    n,
                    uv,
                    tan,
                });
            }
        }
        if instanced && !node_tris.is_empty() {
            let name = node
                .name()
                .map(str::to_string)
                .unwrap_or_else(|| format!("node{}", node.index()));
            match scene.add_prototype(std::mem::take(&mut node_tris)) {
                Ok(proto) => {
                    let instance = scene.add_instance(proto, world);
                    objects.push(Object { name, instance });
                }
                Err(_) => unreachable!("instanced nodes have no emitters"),
            }
        } else {
            // Baked nodes: their triangles are already in world space through `xf`.
            scene.triangles.append(&mut node_tris);
        }
    }
    if scene.triangles.is_empty() && scene.instances.is_empty() {
        return Err(GltfError::Empty(origin.to_string()));
    }
    Ok(GltfScene {
        scene,
        bounds_min: lo,
        bounds_max: hi,
        objects,
    })
}

impl GltfScene {
    /// Set a camera that frames the bounds from the front-right, and add a
    /// square overhead area light of the given radiance (the scene's only light
    /// source). The environment is set to `env` (dim studio fill).
    pub fn frame(&mut self, light_radiance: f32, env: f32) {
        let (lo, hi) = (self.bounds_min, self.bounds_max);
        let c = scale(add(lo, hi), 0.5);
        let r = length(sub(hi, lo)).max(1e-3) * 0.5;
        let dir = normalize([0.45, 0.35, 1.0]);
        self.scene.camera = Camera {
            origin: add(c, scale(dir, r * 3.0)),
            target: c,
            up: [0.0, 1.0, 0.0],
            vfov_deg: 26.0,
        };
        // The overhead panel is opaque: it only exists when it emits, otherwise it
        // would occlude the environment for every upward ray.
        if light_radiance > 0.0 {
            let light_y = hi[1] + 0.6 * r;
            let h = 1.2 * r;
            let light_mat = self.scene.add_material([0.0; 3], [light_radiance; 3]);
            let q = [
                [c[0] - h, light_y, c[2] - h],
                [c[0] + h, light_y, c[2] - h],
                [c[0] + h, light_y, c[2] + h],
                [c[0] - h, light_y, c[2] + h],
            ];
            self.scene.add_quad_facing(q, c, light_mat);
        }
        self.scene.environment = [env; 3];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_and_mul() {
        assert_eq!(mul(&identity(), &identity()), identity());
        assert!((det3(&identity()) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn mirror_has_negative_determinant() {
        let mut m = identity();
        m[0][0] = -1.0;
        assert!(det3(&m) < 0.0);
    }

    #[test]
    fn normals_follow_inverse_transpose_under_nonuniform_scale() {
        // Scale x by 2: the normal of the plane x + y = 0 (n = (1,1,0)/√2)
        // becomes (1/2, 1, 0) direction, i.e. (1, 2, 0)/√5.
        let mut m = identity();
        m[0][0] = 2.0;
        let n = transform_normal(&m, normalize([1.0, 1.0, 0.0]));
        let want = normalize([1.0, 2.0, 0.0]);
        for c in 0..3 {
            assert!((n[c] - want[c]).abs() < 1e-5, "{n:?} vs {want:?}");
        }
    }
}
