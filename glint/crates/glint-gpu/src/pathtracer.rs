//! M1 progressive path tracer: uploads a [`Scene`] and its BVH, then adds
//! samples tile by tile into an f32 accumulation buffer.
//!
//! **Watchdog safety.** Every tile is its own dispatch *and* its own queue
//! submission, and tile parameters live in one dynamic-offset uniform slot per
//! tile, so no single submission ever covers more than
//! `tile_size² × max_bounces` ray queries (brief §2, §6).
//!
//! The accumulation buffer is written only by the sampling kernel; the
//! optional present pass reads it (ground truth is never modified).

use glint_core::{
    Camera, CameraUniforms, FrameUniforms, Lens, PathParams, RenderSettings, Scene,
    settings::{DEFAULT_MAX_BOUNCES, DEFAULT_RR_START_BOUNCE, DEFAULT_TILE_SIZE_PX},
};
use wgpu::util::DeviceExt;

use crate::{GpuContext, GpuError, kernel, readback};

/// Bytes per accumulation texel (`vec4<f32>`).
pub const ACCUM_TEXEL_BYTES: u64 = 16;

/// Tunables for [`PathTracer`].
#[derive(Debug, Clone, Copy)]
pub struct PathTracerOptions {
    /// Maximum scattering events per path.
    pub max_bounces: u32,
    /// Bounce index where Russian roulette begins.
    pub rr_start_bounce: u32,
    /// Traverse the BVH (otherwise brute-force every triangle; for validation).
    pub use_bvh: bool,
    /// Generate mip chains for material textures and sample them (trilinear).
    pub mipmaps: bool,
    /// Run the wavefront kernel (queues, compaction, indirect dispatch) instead of the
    /// megakernel. Off by default: on the software adapter the megakernel is faster
    /// (BENCHMARKS in docs/benchmarks.md); the choice must be re-measured on hardware.
    pub wavefront: bool,
    /// Present with the ACES filmic curve instead of clamping (display path only).
    pub present_aces: bool,
    /// Owen-scrambled Sobol sample sequence (default); off gives hash randomness.
    pub use_sobol: bool,
    /// Spectral transport with hero wavelengths and dispersion (megakernel only). Scenes
    /// must be grey: uncoloured albedo and emission, no textures, no environment map.
    pub spectral: bool,
    /// Count scene intersection queries on the GPU (a separate kernel variant with one
    /// extra storage buffer; off by default so the default kernel keeps the baseline
    /// storage-buffer count). Megakernel only.
    pub count_rays: bool,
    /// Next-event estimation to area emitters, MIS-combined with BSDF sampling.
    /// Off gives the M1 BSDF-only estimator (for variance comparisons).
    pub use_nee: bool,
    /// Manifold next-event estimation for caustics through smooth glass spheres (M6,
    /// docs/research/manifold-nee.md). At the first non-glass vertex of each path a light point
    /// is sampled and every refractive chain through each glass sphere is found by a
    /// symmetry-reduced 1D solve; the result is MIS-combined with BSDF sampling over a partition
    /// decided on the chain itself, so the estimator stays unbiased. Off by default.
    /// Megakernel only.
    pub mnee: bool,
    /// Path guiding (M6, docs/research/path-guiding.md): a spatial grid of directional
    /// histograms of incident radiance, trained online from every frame's paths and sampled in
    /// a one-sample mixture with the BSDF; every frame stays unbiased. Needs one storage buffer
    /// more than the baseline (9; ignored where the adapter allows fewer) and 3 MB for the
    /// guide. Off by default. Megakernel only; not with `spectral`.
    pub guiding: bool,
    /// Tile edge in pixels.
    pub tile_size: u32,
    /// Surface format to build the present pipeline for (`None`: headless).
    pub present_format: Option<wgpu::TextureFormat>,
    /// Build the denoiser (AOV pass and à-trous filter) for [`PathTracer::denoised`]. Off by
    /// default; the accumulated image is the same either way.
    pub denoise: bool,
    /// Also build the neural denoiser from the embedded weights (requires `denoise`). Its output
    /// is available through [`PathTracer::denoised_neural`].
    pub denoise_neural: bool,
}

impl Default for PathTracerOptions {
    fn default() -> Self {
        Self {
            max_bounces: DEFAULT_MAX_BOUNCES,
            rr_start_bounce: DEFAULT_RR_START_BOUNCE,
            use_bvh: true,
            use_nee: true,
            mipmaps: true,
            wavefront: false,
            use_sobol: true,
            spectral: false,
            count_rays: false,
            mnee: false,
            guiding: false,
            present_aces: false,
            tile_size: DEFAULT_TILE_SIZE_PX,
            present_format: None,
            denoise: false,
            denoise_neural: false,
        }
    }
}

impl PathTracerOptions {
    /// Preview preset: two bounces, NEE kept on. Direct light and one bounce of
    /// indirect light, so it is much cheaper per sample than the default. It is
    /// noisier at the same sample count and is not the reference image; use the
    /// default options for final quality.
    pub fn preview() -> Self {
        Self {
            max_bounces: 2,
            ..Default::default()
        }
    }

    /// Ray-traced look: one bounce with direct-light sampling. Gives direct light
    /// with hard and soft shadows from area lights, and mirror-like and glossy
    /// reflections of lights and the environment. No global illumination: diffuse
    /// light bouncing off other surfaces is not gathered. Much cheaper per sample
    /// than the preview preset.
    pub fn ray_traced() -> Self {
        Self {
            max_bounces: 1,
            ..Default::default()
        }
    }
}

/// Aux data with the spectral uplifting table appended. `aux[0].w` holds the table's
/// offset in vec4 entries (the shader reads it there).
fn spectral_aux(aux: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let mut out = aux.to_vec();
    out[0][3] = out.len() as f32;
    out.extend_from_slice(glint_spectral::ratio_table_cached());
    out
}

/// Guide layout, mirrored from `common/guide.wgsl`.
const GUIDE_CELLS: u32 = 1000;
const GUIDE_BINS: usize = 256;
const GUIDE_HEADER: usize = 8;
const GUIDE_CLAMP: f64 = 1000.0;

/// Initial guide buffer: header (padded scene bounds, deposit scale), zero energy, a uniform
/// CDF in every cell, zero deposits.
fn guide_init(scene: &Scene, gpu: &glint_core::scene::GpuScene, pixels: u32) -> Vec<u32> {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut grow = |p: [f32; 3]| {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    };
    for t in &gpu.triangles {
        grow(t.v0);
        grow(std::array::from_fn(|a| t.v0[a] + t.e1[a]));
        grow(std::array::from_fn(|a| t.v0[a] + t.e2[a]));
    }
    for s in &scene.spheres {
        let c = s.center;
        grow(std::array::from_fn(|a| c[a] - s.radius));
        grow(std::array::from_fn(|a| c[a] + s.radius));
    }
    if !lo[0].is_finite() {
        lo = [-1.0; 3];
        hi = [1.0; 3];
    }
    for a in 0..3 {
        let pad = 1e-3 * (hi[a] - lo[a]).max(1e-3);
        lo[a] -= pad;
        hi[a] += pad;
    }
    // Fixed-point scale: a frame deposits at most 4 clamped values per pixel into one bin, so
    // a bin's u32 sum cannot overflow within a frame.
    let scale = (4.0e9 / (pixels.max(1) as f64 * 4.0 * GUIDE_CLAMP)) as f32;
    let n = GUIDE_CELLS as usize * GUIDE_BINS;
    let mut v = vec![0u32; GUIDE_HEADER + 3 * n];
    for a in 0..3 {
        v[a] = lo[a].to_bits();
        v[3 + a] = hi[a].to_bits();
    }
    v[6] = scale.to_bits();
    let cdf = GUIDE_HEADER + n;
    for c in 0..GUIDE_CELLS as usize {
        for k in 0..GUIDE_BINS {
            v[cdf + c * GUIDE_BINS + k] = ((k + 1) as f32 / GUIDE_BINS as f32).to_bits();
        }
    }
    v
}

/// GPU path tracer for one scene and image size.
pub struct PathTracer {
    settings: RenderSettings,
    opts: PathTracerOptions,
    frame_index: u32,
    base_params: PathParams,
    tiles: Vec<(u32, u32, u32, u32)>,
    stride: usize,
    params_buf: wgpu::Buffer,
    accum: wgpu::Buffer,
    denoiser: Option<crate::denoise::Denoiser>,
    pipeline: wgpu::ComputePipeline,
    /// Per-pixel intersection counts (only with `PathTracerOptions::count_rays`).
    ray_counts: Option<wgpu::Buffer>,
    /// Path-guiding buffer and its per-frame build pipeline (only with `guiding`).
    guide: Option<(wgpu::Buffer, wgpu::ComputePipeline)>,
    bind_group: wgpu::BindGroup,
    present: Option<(wgpu::RenderPipeline, wgpu::BindGroup)>,
    /// Display parameters read by the present pass (exposure, tone map).
    present_params: Option<wgpu::Buffer>,
    wavefront: Option<crate::wavefront::Wavefront>,
    /// Camera currently uploaded (shared by the megakernel and wavefront bind groups).
    camera: Camera,
    /// Thin lens in use (radius 0 is a pinhole).
    lens: Lens,
    camera_buf: wgpu::Buffer,
}

/// Display settings for the present pass. They change only how the accumulated image is shown,
/// never the accumulation itself, so changing them does not restart sampling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DisplaySettings {
    /// Linear scale applied before tone mapping (2^stops).
    pub exposure: f32,
    /// ACES filmic curve (Narkowicz 2015) instead of clamping.
    pub aces: bool,
}

/// Uniform layout of `PresentParams` in kernels/present.wgsl.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PresentParams {
    exposure: f32,
    aces: u32,
    _p: [u32; 2],
}

impl PresentParams {
    fn new(d: DisplaySettings) -> Self {
        Self {
            exposure: d.exposure,
            aces: d.aces as u32,
            _p: [0; 2],
        }
    }
}

/// Storage buffer from a slice; an empty slice becomes one zeroed element
/// (WebGPU forbids zero-sized bindings).
fn storage<T: bytemuck::Pod>(device: &wgpu::Device, label: &str, data: &[T]) -> wgpu::Buffer {
    let dummy = [T::zeroed()];
    let data = if data.is_empty() { &dummy[..] } else { data };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

/// Split a `w × h` image into `(x, y, w, h)` tiles of at most `tile` pixels.
pub fn plan_tiles(w: u32, h: u32, tile: u32) -> Vec<(u32, u32, u32, u32)> {
    let tile = tile.max(1);
    let mut v = Vec::new();
    for y in (0..h).step_by(tile as usize) {
        for x in (0..w).step_by(tile as usize) {
            v.push((x, y, tile.min(w - x), tile.min(h - y)));
        }
    }
    v
}

/// Sampled 2-D array texture binding (compute stage).
pub(crate) fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    }
}

/// Upload `layers` square RGBA8 layers of `TEXTURE_SIZE_PX` (concatenated in
/// `pixels`) into a 2-D array texture, with a full mip chain when `mips` is set,
/// and return a view. With no layers a 1×1 placeholder is bound; the shader never
/// samples it (its layer index is -1).
fn texture_array(
    ctx: &GpuContext,
    label: &str,
    format: wgpu::TextureFormat,
    layers: u32,
    pixels: &[u8],
    mips: bool,
) -> wgpu::TextureView {
    let size = if layers == 0 {
        1
    } else {
        glint_core::settings::TEXTURE_SIZE_PX
    };
    let depth = layers.max(1);
    let levels = if mips && layers > 0 {
        glint_core::texture::mip_levels(size)
    } else {
        1
    };
    let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: depth,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    if layers > 0 {
        let layer_bytes = (size * size * 4) as usize;
        for (i, px) in pixels.chunks_exact(layer_bytes).enumerate() {
            for (level, data) in glint_core::texture::mip_chain(px, size)
                .iter()
                .enumerate()
                .take(levels as usize)
            {
                let s = (size >> level).max(1);
                ctx.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: level as u32,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: i as u32,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    data,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(s * 4),
                        rows_per_image: Some(s),
                    },
                    wgpu::Extent3d {
                        width: s,
                        height: s,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
    }
    tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

fn bgl_entry(
    binding: u32,
    ty: wgpu::BufferBindingType,
    dynamic: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

impl PathTracer {
    /// Upload `scene` and build pipelines.
    pub async fn new(
        ctx: &GpuContext,
        scene: &Scene,
        settings: RenderSettings,
        opts: PathTracerOptions,
    ) -> Result<Self, GpuError> {
        ctx.check_alive()?;
        if opts.spectral {
            // Spectral transport: coloured diffuse albedo is uplifted per wavelength (exact for
            // diffuse). Emission, metals, the environment and textures must be grey or absent.
            let grey = |c: [f32; 3]| c[0] == c[1] && c[1] == c[2];
            // Textured albedo is uplifted per hit (the table covers any colour). Emission and
            // metallic-roughness textures are not: emission must be grey, and metallic-roughness
            // textures can make a surface metal per texel.
            let textured = scene
                .materials
                .iter()
                .any(|m| m.emissive_tex.is_some() || m.mr_tex.is_some());
            if !scene
                .materials
                .iter()
                .all(|m| (m.metallic == 0.0 || grey(m.albedo)) && grey(m.emission))
                || !grey(scene.environment)
                || scene.envmap.is_some()
                || textured
            {
                return Err(GpuError::Validation(
                    "spectral mode needs grey emission and metals, no emissive or metallic-roughness textures, and a constant environment"
                        .into(),
                ));
            }
        }
        let device = &ctx.device;
        let limits = &ctx.caps.limits;
        let accum_size = settings.pixel_count() as u64 * ACCUM_TEXEL_BYTES;
        if accum_size > limits.max_storage_buffer_binding_size {
            return Err(GpuError::OutOfMemory(format!(
                "accumulation buffer of {accum_size} bytes exceeds maxStorageBufferBindingSize"
            )));
        }
        let gpu = scene.to_gpu();
        let camera: CameraUniforms = scene
            .camera
            .uniforms_with_lens(settings.width as f32 / settings.height as f32, scene.lens);
        let camera_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera"),
            contents: bytemuck::bytes_of(&camera),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let nodes = storage(device, "bvh-nodes", &gpu.nodes);
        let tris = storage(device, "triangles", &gpu.triangles);
        // Spectral mode appends the uplifting table to the aux buffer; its offset goes in the header.
        let aux_data = if opts.spectral {
            spectral_aux(&gpu.aux)
        } else {
            gpu.aux.clone()
        };
        let aux = storage(device, "aux", &aux_data);
        let mats = storage(device, "materials", &gpu.materials);
        let emitters = storage(device, "emitters", &gpu.emitters);
        let vattrs = storage(device, "vertex-attrs", &gpu.vertex_attrs);
        let base_tex = texture_array(
            ctx,
            "base-textures",
            wgpu::TextureFormat::Rgba8UnormSrgb,
            gpu.base_layers,
            &gpu.base_pixels,
            opts.mipmaps,
        );
        let mr_tex = texture_array(
            ctx,
            "mr-textures",
            wgpu::TextureFormat::Rgba8Unorm,
            gpu.mr_layers,
            &gpu.mr_pixels,
            opts.mipmaps,
        );
        let normal_tex = texture_array(
            ctx,
            "normal-textures",
            wgpu::TextureFormat::Rgba8Unorm,
            gpu.normal_layers,
            &gpu.normal_pixels,
            opts.mipmaps,
        );
        // Multiple-scattering compensation tables (glint-core/src/ms.rs).
        // Environment map as flat floats, 4 per vec4 (empty buffers bind a zero dummy).
        let env_vec4: Vec<[f32; 4]> = gpu
            .env_floats
            .chunks(4)
            .map(|c| {
                let mut v = [0.0f32; 4];
                v[..c.len()].copy_from_slice(c);
                v
            })
            .collect();
        let env_buf = storage(device, "envmap", &env_vec4);
        // Sobol direction numbers (glint_core::sobol), 256 dimensions × 32 bits.
        let sobol_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sobol-dirs"),
            contents: bytemuck::cast_slice(&glint_core::sobol::to_vec4(
                &glint_core::sobol::direction_numbers(),
            )),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let ms_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ms-table"),
            contents: bytemuck::cast_slice(&glint_core::ms::table().to_vec4()),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let emissive_tex = texture_array(
            ctx,
            "emissive-textures",
            wgpu::TextureFormat::Rgba8UnormSrgb,
            gpu.emissive_layers,
            &gpu.emissive_pixels,
            opts.mipmaps,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("material-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let accum = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("accum"),
            size: accum_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let tiles = plan_tiles(settings.width, settings.height, opts.tile_size);
        let stride = (limits.min_uniform_buffer_offset_alignment as usize)
            .max(std::mem::size_of::<PathParams>());
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("path-params"),
            size: (stride * tiles.len()) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Light-selection probability of the environment map (see the kernel header).
        let env_prob = match (gpu.env_floats.is_empty(), gpu.emitters.is_empty()) {
            (true, _) => 0.0,
            (false, true) => 1.0,
            (false, false) => 0.5,
        };
        let base_params = PathParams {
            width: settings.width,
            height: settings.height,
            frame_index: 0,
            seed: settings.seed,
            tile_x: 0,
            tile_y: 0,
            tile_w: 0,
            tile_h: 0,
            max_bounces: opts.max_bounces,
            rr_start_bounce: opts.rr_start_bounce,
            sphere_count: scene.spheres.len() as u32,
            tri_count: gpu.triangles.len() as u32,
            env: scene.environment,
            flags: (if opts.use_bvh {
                PathParams::FLAG_USE_BVH
            } else {
                0
            }) | (if opts.use_nee {
                PathParams::FLAG_NEE
            } else {
                0
            }) | (if opts.use_sobol {
                PathParams::FLAG_SOBOL
            } else {
                0
            }) | (if opts.spectral {
                PathParams::FLAG_SPECTRAL
            } else {
                0
            }) | (if gpu.env_floats.is_empty() {
                0
            } else {
                PathParams::FLAG_ENVMAP
            }) | (if opts.mnee { PathParams::FLAG_MNEE } else { 0 }),
            emitter_count: gpu.emitters.len() as u32,
            light_area: gpu.light_area,
            env_prob,
            _p1: 0,
        };

        let mut defines = ctx.caps.shader_defines();
        if opts.count_rays {
            defines.flag("GLINT_COUNT_RAYS");
        }
        let baseline_storage = 8 + u32::from(opts.count_rays);
        let guiding = opts.guiding
            && !opts.spectral
            && !opts.wavefront
            && limits.max_storage_buffers_per_shader_stage > baseline_storage;
        if guiding {
            defines.flag("GLINT_GUIDING");
        }
        let guide_buf: Option<wgpu::Buffer> = if guiding {
            Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("guide"),
                    contents: bytemuck::cast_slice(&guide_init(
                        scene,
                        &gpu,
                        settings.pixel_count(),
                    )),
                    usage: wgpu::BufferUsages::STORAGE,
                }),
            )
        } else {
            None
        };
        let (module, _) = kernel::compile(ctx, "kernels/pathtrace.wgsl", &defines).await?;
        let ray_buf: Option<wgpu::Buffer> = if opts.count_rays {
            let zeros = vec![0u32; settings.pixel_count() as usize];
            Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("ray-counts"),
                    contents: bytemuck::cast_slice(&zeros),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                }),
            )
        } else {
            None
        };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let mut bgl_entries: Vec<wgpu::BindGroupLayoutEntry> = vec![
            bgl_entry(0, wgpu::BufferBindingType::Uniform, true),
            bgl_entry(1, wgpu::BufferBindingType::Uniform, false),
            bgl_entry(2, ro, false),
            bgl_entry(3, ro, false),
            bgl_entry(4, ro, false),
            bgl_entry(5, ro, false),
            bgl_entry(
                6,
                wgpu::BufferBindingType::Storage { read_only: false },
                false,
            ),
            bgl_entry(7, ro, false),
            bgl_entry(8, ro, false),
            texture_entry(9),
            texture_entry(10),
            texture_entry(12),
            texture_entry(14),
            bgl_entry(13, wgpu::BufferBindingType::Uniform, false),
            bgl_entry(15, wgpu::BufferBindingType::Uniform, false),
            bgl_entry(16, ro, false),
            wgpu::BindGroupLayoutEntry {
                binding: 11,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ];
        if opts.count_rays {
            bgl_entries.push(bgl_entry(
                17,
                wgpu::BufferBindingType::Storage { read_only: false },
                false,
            ));
        }
        if guiding {
            bgl_entries.push(bgl_entry(
                18,
                wgpu::BufferBindingType::Storage { read_only: false },
                false,
            ));
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pathtrace-bgl"),
            entries: &bgl_entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pathtrace-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline =
            kernel::compute_pipeline(ctx, "pathtrace", &module, "main", Some(&layout)).await?;
        let mut bg_entries: Vec<wgpu::BindGroupEntry> = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &params_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<PathParams>() as u64),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: camera_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: nodes.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: tris.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: aux.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: mats.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: accum.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: emitters.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: vattrs.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(&base_tex),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::TextureView(&mr_tex),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::TextureView(&normal_tex),
            },
            wgpu::BindGroupEntry {
                binding: 14,
                resource: wgpu::BindingResource::TextureView(&emissive_tex),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: ms_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 15,
                resource: sobol_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 16,
                resource: env_buf.as_entire_binding(),
            },
        ];
        if let Some(b) = &ray_buf {
            bg_entries.push(wgpu::BindGroupEntry {
                binding: 17,
                resource: b.as_entire_binding(),
            });
        }
        if let Some(b) = &guide_buf {
            bg_entries.push(wgpu::BindGroupEntry {
                binding: 18,
                resource: b.as_entire_binding(),
            });
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pathtrace-bg"),
            layout: &bgl,
            entries: &bg_entries,
        });
        let guide = match guide_buf {
            Some(buf) => Some((
                buf,
                kernel::compute_pipeline(ctx, "guide-build", &module, "guide_build", Some(&layout))
                    .await?,
            )),
            None => None,
        };

        // Wavefront passes need more storage buffers than the megakernel: use them only
        // where the adapter allows it (WebGPU baseline is 8; the wavefront needs 11).
        let wavefront = if opts.wavefront
            && ctx.caps.limits.max_storage_buffers_per_shader_stage
                >= crate::wavefront::REQUIRED_STORAGE_BUFFERS
        {
            let shared = crate::wavefront::SharedResources {
                nodes: &nodes,
                triangles: &tris,
                aux: &aux,
                materials: &mats,
                accum: &accum,
                emitters: &emitters,
                vattr: &vattrs,
                env: &env_buf,
                camera: &camera_buf,
                sobol: &sobol_buf,
                ms: &ms_buf,
                base_tex: &base_tex,
                mr_tex: &mr_tex,
                normal_tex: &normal_tex,
                emissive_tex: &emissive_tex,
                sampler: &sampler,
            };
            Some(
                crate::wavefront::Wavefront::new(ctx, &shared, settings.pixel_count(), &defines)
                    .await?,
            )
        } else {
            None
        };

        let (present, present_params) = match opts.present_format {
            None => (None, None),
            Some(format) => {
                let display = DisplaySettings {
                    exposure: 1.0,
                    aces: opts.present_aces,
                };
                let (pipe, bg, buf) =
                    Self::build_present(ctx, &defines, format, &settings, &accum, display).await?;
                (Some((pipe, bg)), Some(buf))
            }
        };

        let neural = if opts.denoise_neural {
            Some(crate::neural::Weights::embedded().map_err(GpuError::Validation)?)
        } else {
            None
        };
        let denoiser = if opts.denoise {
            let shared = crate::wavefront::SharedResources {
                nodes: &nodes,
                triangles: &tris,
                aux: &aux,
                materials: &mats,
                accum: &accum,
                emitters: &emitters,
                vattr: &vattrs,
                env: &env_buf,
                camera: &camera_buf,
                sobol: &sobol_buf,
                ms: &ms_buf,
                base_tex: &base_tex,
                mr_tex: &mr_tex,
                normal_tex: &normal_tex,
                emissive_tex: &emissive_tex,
                sampler: &sampler,
            };
            // The AOV pass traces the whole image in one dispatch: a full-image tile.
            let aov_params = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("aov-params"),
                    contents: bytemuck::bytes_of(&PathParams {
                        tile_x: 0,
                        tile_y: 0,
                        tile_w: settings.width,
                        tile_h: settings.height,
                        ..base_params
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            Some(
                crate::denoise::Denoiser::new(
                    ctx,
                    &shared,
                    &aov_params,
                    settings.width,
                    settings.height,
                    &defines,
                    crate::denoise::DenoiseSettings::default(),
                    neural.as_ref(),
                )
                .await?,
            )
        } else {
            None
        };

        Ok(Self {
            settings,
            opts,
            frame_index: 0,
            base_params,
            tiles,
            stride,
            params_buf,
            accum,
            denoiser,
            pipeline,
            ray_counts: ray_buf,
            guide,
            bind_group,
            present,
            present_params,
            wavefront,
            camera: scene.camera,
            lens: scene.lens,
            camera_buf,
        })
    }

    async fn build_present(
        ctx: &GpuContext,
        defines: &glint_shaders::Defines,
        format: wgpu::TextureFormat,
        settings: &RenderSettings,
        accum: &wgpu::Buffer,
        display: DisplaySettings,
    ) -> Result<(wgpu::RenderPipeline, wgpu::BindGroup, wgpu::Buffer), GpuError> {
        let mut d = defines.clone();
        if !format.is_srgb() {
            d.flag("OUTPUT_LINEAR_TO_SRGB");
        }
        let (pmod, _) = kernel::compile(ctx, "kernels/present.wgsl", &d).await?;
        let pipeline = ctx
            .scoped(|dev| {
                dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("present"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &pmod,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &pmod,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &[Some(format.into())],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            })
            .await?;
        let frame = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("frame-uniforms"),
                contents: bytemuck::bytes_of(&FrameUniforms::new(settings, 0)),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let params = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("present-params"),
                contents: bytemuck::bytes_of(&PresentParams::new(display)),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present-bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: accum.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        Ok((pipeline, bg, params))
    }

    /// Camera in use.
    pub fn camera(&self) -> Camera {
        self.camera
    }

    /// Move the camera and restart accumulation. The aspect ratio stays the image's.
    pub fn set_camera(&mut self, ctx: &GpuContext, camera: Camera) {
        self.camera = camera;
        self.write_camera(ctx);
        self.reset();
    }

    /// Set the thin lens (depth of field) and restart accumulation. A radius of 0 is a pinhole.
    pub fn set_lens(&mut self, ctx: &GpuContext, lens: Lens) {
        self.lens = lens;
        self.write_camera(ctx);
        self.reset();
    }

    /// Current thin lens.
    pub fn lens(&self) -> Lens {
        self.lens
    }

    fn write_camera(&self, ctx: &GpuContext) {
        let aspect = self.settings.width as f32 / self.settings.height as f32;
        ctx.queue.write_buffer(
            &self.camera_buf,
            0,
            bytemuck::bytes_of(&self.camera.uniforms_with_lens(aspect, self.lens)),
        );
    }

    /// Change the bounce limit and restart accumulation.
    pub fn set_max_bounces(&mut self, n: u32) {
        self.base_params.max_bounces = n.max(1);
        self.opts.max_bounces = n.max(1);
        self.reset();
    }

    /// Change the constant environment radiance and restart accumulation. With an environment
    /// map, this tints nothing: the map is used instead.
    pub fn set_environment(&mut self, rgb: [f32; 3]) {
        self.base_params.env = rgb;
        self.reset();
    }

    /// Change how the image is displayed (no restart; the accumulation is untouched).
    pub fn set_display(&self, ctx: &GpuContext, display: DisplaySettings) {
        if let Some(buf) = &self.present_params {
            ctx.queue
                .write_buffer(buf, 0, bytemuck::bytes_of(&PresentParams::new(display)));
        }
    }

    /// Samples accumulated so far.
    pub fn samples(&self) -> u32 {
        self.frame_index
    }

    /// Render settings in use.
    pub fn settings(&self) -> &RenderSettings {
        &self.settings
    }

    /// Options in use.
    pub fn options(&self) -> &PathTracerOptions {
        &self.opts
    }

    /// Number of tiles per sample.
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Restart accumulation (camera/scene change).
    pub fn reset(&mut self) {
        self.frame_index = 0;
    }

    /// Add `n` samples per pixel. Each tile is a separate submission.
    pub fn render_samples(&mut self, ctx: &GpuContext, n: u32) {
        for _ in 0..n {
            self.render_one_sample(ctx);
        }
    }

    /// Whether samples are computed by the wavefront kernel (otherwise the megakernel).
    pub fn uses_wavefront(&self) -> bool {
        self.wavefront.is_some()
    }

    fn render_one_sample(&mut self, ctx: &GpuContext) {
        if let Some(wf) = &self.wavefront {
            let params = PathParams {
                frame_index: self.frame_index,
                tile_x: 0,
                tile_y: 0,
                tile_w: self.settings.width,
                tile_h: self.settings.height,
                ..self.base_params
            };
            wf.render_sample(ctx, &params);
            self.frame_index += 1;
            return;
        }
        let mut bytes = vec![0u8; self.stride * self.tiles.len()];
        for (i, &(x, y, w, h)) in self.tiles.iter().enumerate() {
            let p = PathParams {
                frame_index: self.frame_index,
                tile_x: x,
                tile_y: y,
                tile_w: w,
                tile_h: h,
                ..self.base_params
            };
            let o = i * self.stride;
            bytes[o..o + std::mem::size_of::<PathParams>()].copy_from_slice(bytemuck::bytes_of(&p));
        }
        ctx.queue.write_buffer(&self.params_buf, 0, &bytes);
        let g = glint_core::settings::IMAGE_WORKGROUP_SIZE;
        for (i, &(_, _, w, h)) in self.tiles.iter().enumerate() {
            let mut enc = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("tile"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pathtrace-tile"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind_group, &[(i * self.stride) as u32]);
                pass.dispatch_workgroups(w.div_ceil(g), h.div_ceil(g), 1);
            }
            ctx.queue.submit([enc.finish()]);
        }
        if let Some((_, build)) = &self.guide {
            let mut enc = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("guide-build"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("guide-build"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(build);
                pass.set_bind_group(0, &self.bind_group, &[0]);
                pass.dispatch_workgroups(GUIDE_CELLS.div_ceil(64), 1, 1);
            }
            ctx.queue.submit([enc.finish()]);
        }
        self.frame_index += 1;
    }

    /// Whether path guiding is active (requested, and allowed by the adapter and options).
    pub fn uses_guiding(&self) -> bool {
        self.guide.is_some()
    }

    /// Record the resolve/present pass into `target` (no-op when headless).
    pub fn present(&self, enc: &mut wgpu::CommandEncoder, target: &wgpu::TextureView) {
        let Some((pipeline, bg)) = &self.present else {
            return;
        };
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("present"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Denoised image of the samples accumulated so far, as RGB row-major (the non-neural
    /// fallback, see [`crate::denoise`]). The accumulation buffer is not modified. Requires
    /// [`PathTracerOptions::denoise`].
    pub async fn denoised(&self, ctx: &GpuContext) -> Result<Vec<f32>, GpuError> {
        let d = self.denoiser.as_ref().ok_or_else(|| {
            GpuError::Validation("denoised() needs PathTracerOptions::denoise".into())
        })?;
        d.run(ctx).await
    }

    /// Neural denoised image (display RGB). Requires [`PathTracerOptions::denoise_neural`].
    pub async fn denoised_neural(&self, ctx: &GpuContext) -> Result<Vec<f32>, GpuError> {
        let d = self.denoiser.as_ref().ok_or_else(|| {
            GpuError::Validation("denoised_neural() needs PathTracerOptions::denoise_neural".into())
        })?;
        d.run_neural(ctx).await
    }

    /// Denoiser inputs (noisy mean, albedo, normal, depth) for the samples accumulated so far.
    /// Requires [`PathTracerOptions::denoise`].
    pub async fn features(&self, ctx: &GpuContext) -> Result<crate::denoise::Features, GpuError> {
        let d = self.denoiser.as_ref().ok_or_else(|| {
            GpuError::Validation("features() needs PathTracerOptions::denoise".into())
        })?;
        d.features(ctx).await
    }

    /// Change the denoiser's edge-stopping parameters (see [`crate::denoise::DenoiseSettings`]).
    /// Requires [`PathTracerOptions::denoise`].
    pub fn set_denoise_settings(
        &self,
        ctx: &GpuContext,
        settings: crate::denoise::DenoiseSettings,
    ) -> Result<(), GpuError> {
        let d = self.denoiser.as_ref().ok_or_else(|| {
            GpuError::Validation("set_denoise_settings needs PathTracerOptions::denoise".into())
        })?;
        d.set_settings(ctx, settings);
        Ok(())
    }

    /// Read back the accumulation buffer (`rgb` = radiance sum, `a` = samples).
    pub async fn read_accum(&self, ctx: &GpuContext) -> Result<Vec<[f32; 4]>, GpuError> {
        let bytes = readback::read_buffer(ctx, &self.accum, self.accum.size()).await?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }

    /// Time one sample of the megakernel: one timed pass per tile. All tiles go
    /// in one submission here (the untimed path submits per tile), so the numbers
    /// are GPU pass times, not submission costs.
    pub async fn time_megakernel_sample(
        &mut self,
        ctx: &GpuContext,
    ) -> Result<Vec<(String, f64)>, GpuError> {
        let n = self.tiles.len() as u32;
        let timing = crate::timing::PassTiming::new(ctx, n)?;
        let mut bytes = vec![0u8; self.stride * self.tiles.len()];
        for (i, &(x, y, w, h)) in self.tiles.iter().enumerate() {
            let p = PathParams {
                frame_index: self.frame_index,
                tile_x: x,
                tile_y: y,
                tile_w: w,
                tile_h: h,
                ..self.base_params
            };
            let o = i * self.stride;
            bytes[o..o + std::mem::size_of::<PathParams>()].copy_from_slice(bytemuck::bytes_of(&p));
        }
        ctx.queue.write_buffer(&self.params_buf, 0, &bytes);
        let g = glint_core::settings::IMAGE_WORKGROUP_SIZE;
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("megakernel-timed"),
            });
        for (i, &(_, _, w, h)) in self.tiles.iter().enumerate() {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pathtrace-tile-timed"),
                timestamp_writes: Some(timing.writes(i as u32)),
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[(i * self.stride) as u32]);
            pass.dispatch_workgroups(w.div_ceil(g), h.div_ceil(g), 1);
        }
        timing.resolve(&mut enc, n);
        ctx.queue.submit([enc.finish()]);
        self.frame_index += 1;
        let ms = timing.read_ms(ctx, n).await?;
        Ok(ms
            .into_iter()
            .enumerate()
            .map(|(i, m)| (format!("tile {i}"), m))
            .collect())
    }

    /// Time one megakernel sample split into `split` × `split` sub-passes per tile,
    /// each in its own submission with its own timestamp pair. Checks whether the
    /// per-pass timestamps add up to the wall-clock time of the whole kernel.
    pub async fn time_megakernel_split(
        &mut self,
        ctx: &GpuContext,
        split: u32,
    ) -> Result<Vec<(String, f64)>, GpuError> {
        let split = split.max(1);
        let mut subs: Vec<(u32, u32, u32, u32)> = Vec::new();
        for &(x, y, w, h) in &self.tiles {
            for j in 0..split {
                for i in 0..split {
                    let (x0, x1) = (x + i * w / split, x + (i + 1) * w / split);
                    let (y0, y1) = (y + j * h / split, y + (j + 1) * h / split);
                    if x1 > x0 && y1 > y0 {
                        subs.push((x0, y0, x1 - x0, y1 - y0));
                    }
                }
            }
        }
        let n = subs.len() as u32;
        let timing = crate::timing::PassTiming::new(ctx, n)?;
        let g = glint_core::settings::IMAGE_WORKGROUP_SIZE;
        for (k, &(x, y, w, h)) in subs.iter().enumerate() {
            let p = PathParams {
                frame_index: self.frame_index,
                tile_x: x,
                tile_y: y,
                tile_w: w,
                tile_h: h,
                ..self.base_params
            };
            // Every sub-pass reuses parameter slot 0, so each is written, then submitted.
            let mut slot = vec![0u8; self.stride];
            slot[..std::mem::size_of::<PathParams>()].copy_from_slice(bytemuck::bytes_of(&p));
            ctx.queue.write_buffer(&self.params_buf, 0, &slot);
            let mut enc = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("megakernel-split"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pathtrace-sub"),
                    timestamp_writes: Some(timing.writes(k as u32)),
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind_group, &[0]);
                pass.dispatch_workgroups(w.div_ceil(g), h.div_ceil(g), 1);
            }
            ctx.queue.submit([enc.finish()]);
        }
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("megakernel-split-resolve"),
            });
        timing.resolve(&mut enc, n);
        ctx.queue.submit([enc.finish()]);
        self.frame_index += 1;
        let ms = timing.read_ms(ctx, n).await?;
        Ok(subs
            .iter()
            .zip(ms)
            .map(|(&(x, y, w, h), m)| (format!("sub ({x},{y}) {w}x{h}"), m))
            .collect())
    }

    /// Time one sample in whichever mode is active (wavefront passes or megakernel tiles).
    pub async fn time_sample(&mut self, ctx: &GpuContext) -> Result<Vec<(String, f64)>, GpuError> {
        if self.wavefront.is_some() {
            self.time_wavefront_sample(ctx).await
        } else {
            self.time_megakernel_sample(ctx).await
        }
    }

    /// Time one wavefront sample pass by pass. Returns `(pass label, ms)` for
    /// each pass in order. Only valid in wavefront mode.
    pub async fn time_wavefront_sample(
        &mut self,
        ctx: &GpuContext,
    ) -> Result<Vec<(String, f64)>, GpuError> {
        let max_bounces = self.base_params.max_bounces;
        let passes = crate::wavefront::Wavefront::passes_per_sample(max_bounces);
        let timing = crate::timing::PassTiming::new(ctx, passes)?;
        let params = PathParams {
            frame_index: self.frame_index,
            tile_x: 0,
            tile_y: 0,
            tile_w: self.settings.width,
            tile_h: self.settings.height,
            ..self.base_params
        };
        let timed = {
            let Some(wf) = &self.wavefront else {
                return Err(GpuError::Validation(
                    "per-pass timing needs wavefront mode".into(),
                ));
            };
            wf.render_sample_timed(ctx, &params, &timing)
        };
        self.frame_index += 1;
        let ms = timing.read_ms(ctx, timed).await?;
        let mut labels = vec!["init".to_string()];
        for b in 0..=max_bounces {
            labels.push(format!("prepare {b}"));
            labels.push(format!("intersect {b}"));
            labels.push(format!("shade {b}"));
        }
        Ok(labels.into_iter().zip(ms).collect())
    }

    /// Zero the ray counters (call before the samples you want to count).
    pub fn clear_ray_counts(&self, ctx: &GpuContext) {
        if let Some(b) = &self.ray_counts {
            ctx.queue.write_buffer(b, 0, &vec![0u8; b.size() as usize]);
        }
    }

    /// Scene intersection queries since the last `clear_ray_counts` (megakernel, counting build).
    pub async fn ray_count(&self, ctx: &GpuContext) -> Result<u64, GpuError> {
        let Some(b) = &self.ray_counts else {
            return Err(GpuError::Validation(
                "ray counting is off: set PathTracerOptions::count_rays".into(),
            ));
        };
        let bytes = readback::read_buffer(ctx, b, b.size()).await?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64)
            .sum())
    }

    /// Mean radiance image (`rgb` per pixel, sum / sample count).
    pub async fn read_image(&self, ctx: &GpuContext) -> Result<Vec<f32>, GpuError> {
        Ok(self
            .read_accum(ctx)
            .await?
            .iter()
            .flat_map(|p| {
                let n = p[3].max(1.0);
                [p[0] / n, p[1] / n, p[2] / n]
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::plan_tiles;

    #[test]
    fn tiles_cover_image_exactly() {
        let t = plan_tiles(300, 130, 128);
        assert_eq!(t.len(), 3 * 2);
        let area: u32 = t.iter().map(|&(_, _, w, h)| w * h).sum();
        assert_eq!(area, 300 * 130);
        assert!(
            t.iter()
                .all(|&(x, y, w, h)| x + w <= 300 && y + h <= 130 && w <= 128 && h <= 128)
        );
    }
}
