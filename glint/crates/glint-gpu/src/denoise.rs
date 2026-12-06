//! M5 denoising, non-neural stage.
//!
//! * `kernels/aov.wgsl`: albedo and shading normal with hit distance, from one primary ray per
//!   pixel (Schied et al. 2017, SVGF guide buffers).
//! * `kernels/denoise.wgsl`: five edge-avoiding à-trous steps with strides 1, 2, 4, 8, 16
//!   (Dammertz et al. 2010), weighted by colour, albedo, normal and depth.
//!
//! The filter reads the accumulation buffer and writes its own ping-pong buffers, so the
//! accumulated image (the ground truth) is never modified.

use crate::neural::{ConvChain, INPUT_CHANNELS_TWO_GUIDE, Weights};
use crate::{GpuContext, GpuError, kernel, pathtracer, readback, wavefront::SharedResources};
use bytemuck::{Pod, Zeroable};
use glint_shaders::Defines;
use wgpu::util::DeviceExt;

/// Number of à-trous steps (strides 1, 2, …, 2^(STEPS-1)).
pub const ATROUS_STEPS: u32 = 5;

/// Edge-stopping parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenoiseSettings {
    /// Std. dev. of the colour edge stop, in radiance units.
    pub sigma_color: f32,
    /// Std. dev. of the albedo edge stop (albedo in [0, 1]).
    pub sigma_albedo: f32,
    /// Exponent of the normal edge stop: `max(|n·m|, 1e-6)^normal_power`.
    pub normal_power: f32,
    /// Scale of the relative depth difference, `|d_p - d_q| / min(d_p, d_q)`.
    pub sigma_depth: f32,
}

impl Default for DenoiseSettings {
    fn default() -> Self {
        Self {
            // Tuned on the Cornell development scene (16 spp); see tests/denoise.rs.
            sigma_color: 0.1,
            sigma_albedo: 0.1,
            normal_power: 32.0,
            sigma_depth: 0.05,
        }
    }
}

/// Matches `DenoiseParams` in `kernels/denoise.wgsl` (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DenoiseParams {
    width: u32,
    height: u32,
    stride: u32,
    _p0: u32,
    sigma_color: f32,
    sigma_albedo: f32,
    normal_power: f32,
    sigma_depth: f32,
}

/// Per-pixel inputs of the denoiser, row-major (see [`Denoiser::features`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Features {
    /// Noisy mean radiance, RGB.
    pub noisy: Vec<f32>,
    /// Albedo, RGB (zero where the primary ray misses).
    pub albedo: Vec<f32>,
    /// Shading normal, XYZ (+Z where the ray misses).
    pub normal: Vec<f32>,
    /// Hit distance (1e4 where the ray misses).
    pub depth: Vec<f32>,
    /// Albedo behind smooth glass, RGB (equal to `albedo` where no glass is in the path).
    pub glass_albedo: Vec<f32>,
    /// Shading normal behind smooth glass, XYZ.
    pub glass_normal: Vec<f32>,
    /// Total path length through smooth glass to the first non-glass surface (1e4 on a miss).
    pub glass_depth: Vec<f32>,
}

/// AOV and filter pipelines, their bind groups, and the ping-pong buffers.
pub struct Denoiser {
    width: u32,
    height: u32,
    aov_pipeline: wgpu::ComputePipeline,
    aov_bg: wgpu::BindGroup,
    /// Second AOV dispatch: through-glass guides.
    aov_bg_glass: wgpu::BindGroup,
    /// The neural network takes the through-glass guides (17 input channels): `run` and
    /// `run_neural` then dispatch the second AOV pass. `features` always does.
    two_guide: bool,
    /// Through-glass guide buffers (albedo, normal with depth in w).
    glass_albedo: wgpu::Buffer,
    glass_normal: wgpu::Buffer,
    prepare: wgpu::ComputePipeline,
    atrous: wgpu::ComputePipeline,
    prepare_bg: wgpu::BindGroup,
    steps: Vec<wgpu::BindGroup>,
    // Uniform buffers referenced by the bind groups: the prepare pass first, then one per step.
    params: Vec<wgpu::Buffer>,
    ping: wgpu::Buffer,
    pong: wgpu::Buffer,
    albedo: wgpu::Buffer,
    normal: wgpu::Buffer,
    nn: Option<NeuralStage>,
}

/// Neural stage: pack the inputs, run the convolution chain, add the residual.
struct NeuralStage {
    chain: ConvChain,
    pack: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    io_bg: wgpu::BindGroup,
    _io_uniform: wgpu::Buffer,
    /// RGBA display output.
    output: wgpu::Buffer,
}

fn buffer_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

const RO: wgpu::BufferBindingType = wgpu::BufferBindingType::Storage { read_only: true };
const RW: wgpu::BufferBindingType = wgpu::BufferBindingType::Storage { read_only: false };
const UNIFORM: wgpu::BufferBindingType = wgpu::BufferBindingType::Uniform;

fn params_buffer(ctx: &GpuContext, p: &DenoiseParams) -> wgpu::Buffer {
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("denoise-params"),
            contents: bytemuck::bytes_of(p),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        })
}

impl Denoiser {
    /// Build the AOV and filter pipelines over the scene buffers in `shared`. `aov_params` is a
    /// `PathParams` uniform whose tile covers the whole image.
    #[allow(clippy::too_many_arguments)]
    pub async fn new(
        ctx: &GpuContext,
        shared: &SharedResources<'_>,
        aov_params: &wgpu::Buffer,
        width: u32,
        height: u32,
        defines: &Defines,
        settings: DenoiseSettings,
        neural: Option<&Weights>,
    ) -> Result<Self, GpuError> {
        let size = width as u64 * height as u64 * 16;
        let storage = |label: &str| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let albedo = storage("aov-albedo");
        let normal = storage("aov-normal");
        let glass_albedo = storage("aov-glass-albedo");
        let glass_normal = storage("aov-glass-normal");
        let ping = storage("atrous-ping");
        let pong = storage("atrous-pong");

        // AOV pass: the megakernel's scene bindings, plus the two guide outputs (6, 7) and the
        // guide configuration (17).
        // The AOV kernel runs twice through one pipeline: first-hit guides (config 0 bounces) and
        // through-glass guides (config 1, traces through smooth glass). Config 17 selects it.
        let make_cfg = |glass: u32, label: &str| {
            ctx.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::cast_slice(&[glass, 0u32, 0u32, 0u32]),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                })
        };
        let cfg_first = make_cfg(0, "aov-cfg-first");
        let cfg_glass = make_cfg(1, "aov-cfg-glass");
        let (aov_mod, _) = kernel::compile(ctx, "kernels/aov.wgsl", defines).await?;
        let aov_bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("aov-bgl"),
                entries: &[
                    buffer_entry(0, UNIFORM),
                    buffer_entry(1, UNIFORM),
                    buffer_entry(2, RO),
                    buffer_entry(3, RO),
                    buffer_entry(4, RO),
                    buffer_entry(5, RO),
                    buffer_entry(6, RW),
                    buffer_entry(7, RW),
                    buffer_entry(8, RO),
                    pathtracer::texture_entry(9),
                    pathtracer::texture_entry(10),
                    pathtracer::texture_entry(12),
                    pathtracer::texture_entry(14),
                    wgpu::BindGroupLayoutEntry {
                        binding: 11,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    buffer_entry(16, RO),
                    buffer_entry(17, UNIFORM),
                ],
            });
        let aov_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("aov-layout"),
                bind_group_layouts: &[Some(&aov_bgl)],
                immediate_size: 0,
            });
        let aov_pipeline =
            kernel::compute_pipeline(ctx, "aov", &aov_mod, "main", Some(&aov_layout)).await?;
        let aov_bg = Self::aov_bind_group(
            ctx, &aov_bgl, shared, aov_params, &cfg_first, &albedo, &normal, "aov-bg",
        );
        let aov_bg_glass = Self::aov_bind_group(
            ctx,
            &aov_bgl,
            shared,
            aov_params,
            &cfg_glass,
            &glass_albedo,
            &glass_normal,
            "aov-bg-glass",
        );

        // Filter passes share one layout: params, accum, albedo, guide, src, dst.
        let (den_mod, _) = kernel::compile(ctx, "kernels/denoise.wgsl", defines).await?;
        let den_bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("denoise-bgl"),
                entries: &[
                    buffer_entry(0, UNIFORM),
                    buffer_entry(1, RO),
                    buffer_entry(2, RO),
                    buffer_entry(3, RO),
                    buffer_entry(4, RO),
                    buffer_entry(5, RW),
                ],
            });
        let den_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("denoise-layout"),
                bind_group_layouts: &[Some(&den_bgl)],
                immediate_size: 0,
            });
        let prepare =
            kernel::compute_pipeline(ctx, "prepare", &den_mod, "prepare", Some(&den_layout))
                .await?;
        let atrous =
            kernel::compute_pipeline(ctx, "atrous", &den_mod, "atrous", Some(&den_layout)).await?;

        let params = |stride: u32| DenoiseParams {
            width,
            height,
            stride,
            _p0: 0,
            sigma_color: settings.sigma_color,
            sigma_albedo: settings.sigma_albedo,
            normal_power: settings.normal_power,
            sigma_depth: settings.sigma_depth,
        };
        let bg = |label: &str, uniform: &wgpu::Buffer, src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &den_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: shared.accum.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: albedo.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: normal.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: dst.as_entire_binding(),
                    },
                ],
            })
        };

        // prepare: accum -> ping. Its `src` is pong (unused), so no buffer is both read and written.
        let mut uniforms = Vec::new();
        let prepare_params = params_buffer(ctx, &params(1));
        let prepare_bg = bg("prepare-bg", &prepare_params, &pong, &ping);
        uniforms.push(prepare_params);

        // Step i reads ping -> writes pong when i is even, and pong -> ping when odd.
        let mut steps = Vec::with_capacity(ATROUS_STEPS as usize);
        for i in 0..ATROUS_STEPS {
            let u = params_buffer(ctx, &params(1 << i));
            let (src, dst) = if i.is_multiple_of(2) {
                (&ping, &pong)
            } else {
                (&pong, &ping)
            };
            steps.push(bg("atrous-bg", &u, src, dst));
            uniforms.push(u);
        }

        let nn = match neural {
            None => None,
            Some(weights) => Some(
                Self::build_neural(
                    ctx,
                    weights,
                    &albedo,
                    &normal,
                    &glass_albedo,
                    &glass_normal,
                    &ping,
                    width,
                    height,
                    defines,
                )
                .await?,
            ),
        };
        let two_guide = neural.is_some_and(|w| w.input_channels() == INPUT_CHANNELS_TWO_GUIDE);
        Ok(Self {
            width,
            height,
            nn,
            two_guide,
            aov_pipeline,
            aov_bg,
            aov_bg_glass,
            glass_albedo,
            glass_normal,
            prepare,
            atrous,
            prepare_bg,
            steps,
            params: uniforms,
            ping,
            pong,
            albedo,
            normal,
        })
    }

    /// Bind group for one AOV dispatch: the scene bindings, the guide outputs `albedo`/`normal`,
    /// and the guide configuration `cfg` (binding 17).
    #[allow(clippy::too_many_arguments)]
    fn aov_bind_group(
        ctx: &GpuContext,
        aov_bgl: &wgpu::BindGroupLayout,
        shared: &SharedResources<'_>,
        aov_params: &wgpu::Buffer,
        cfg: &wgpu::Buffer,
        albedo: &wgpu::Buffer,
        normal: &wgpu::Buffer,
        label: &str,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: aov_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: cfg.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: aov_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: shared.camera.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: shared.nodes.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: shared.triangles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: shared.aux.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: shared.materials.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: albedo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: normal.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: shared.vattr.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(shared.base_tex),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(shared.mr_tex),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::Sampler(shared.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(shared.normal_tex),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(shared.emissive_tex),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: shared.env.as_entire_binding(),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn build_neural(
        ctx: &GpuContext,
        weights: &Weights,
        albedo: &wgpu::Buffer,
        normal: &wgpu::Buffer,
        glass_albedo: &wgpu::Buffer,
        glass_normal: &wgpu::Buffer,
        radiance: &wgpu::Buffer,
        width: u32,
        height: u32,
        defines: &Defines,
    ) -> Result<NeuralStage, GpuError> {
        let chain = ConvChain::new(ctx, weights, width, height, defines).await?;
        let (module, _) = kernel::compile(ctx, "kernels/denoise_nn_io.wgsl", defines).await?;
        let bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("nn-io-bgl"),
                entries: &[
                    buffer_entry(0, UNIFORM),
                    buffer_entry(1, RO),
                    buffer_entry(2, RO),
                    buffer_entry(3, RO),
                    buffer_entry(4, RW),
                    buffer_entry(5, RW),
                    buffer_entry(6, RO),
                    buffer_entry(7, RO),
                    buffer_entry(8, RO),
                ],
            });
        let layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("nn-io-layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let pack = kernel::compute_pipeline(ctx, "nn-pack", &module, "pack", Some(&layout)).await?;
        let finish =
            kernel::compute_pipeline(ctx, "nn-finish", &module, "finish", Some(&layout)).await?;
        let io_uniform = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("nn-io-params"),
                contents: bytemuck::cast_slice(&[width, height, weights.input_channels(), 0u32]),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let output = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nn-rgba"),
            size: width as u64 * height as u64 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let io_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nn-io-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: io_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: radiance.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: albedo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: normal.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: chain.input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: glass_albedo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: glass_normal.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: chain.output.as_entire_binding(),
                },
            ],
        });
        Ok(NeuralStage {
            chain,
            pack,
            finish,
            io_bg,
            _io_uniform: io_uniform,
            output,
        })
    }

    /// Denoised image from the neural network, as RGB display values (Reinhard then gamma 1/2.2,
    /// the mapping the network was trained on), row-major. Requires the denoiser to be built with
    /// neural weights (`PathTracerOptions::denoise_neural`).
    pub async fn run_neural(&self, ctx: &GpuContext) -> Result<Vec<f32>, GpuError> {
        let nn = self.nn.as_ref().ok_or_else(|| {
            GpuError::Validation("neural denoiser not built (denoise_neural option)".into())
        })?;
        let groups = (self.width.div_ceil(8), self.height.div_ceil(8), 1);
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("denoise-nn"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("aov"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.aov_pipeline);
            pass.set_bind_group(0, &self.aov_bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
            if self.two_guide {
                pass.set_bind_group(0, &self.aov_bg_glass, &[]);
                pass.dispatch_workgroups(groups.0, groups.1, groups.2);
            }
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("denoise-prepare"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.prepare);
            pass.set_bind_group(0, &self.prepare_bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nn-pack"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&nn.pack);
            pass.set_bind_group(0, &nn.io_bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        nn.chain.encode(&mut enc);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nn-finish"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&nn.finish);
            pass.set_bind_group(0, &nn.io_bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        ctx.queue.submit(Some(enc.finish()));
        let bytes = readback::read_buffer(ctx, &nn.output, nn.output.size()).await?;
        let texels: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
        Ok(texels.iter().flat_map(|t| [t[0], t[1], t[2]]).collect())
    }

    /// Replace the edge-stopping parameters for subsequent [`run`](Self::run) calls. Strides and
    /// the bind groups are unchanged, so no pipeline is rebuilt.
    pub fn set_settings(&self, ctx: &GpuContext, settings: DenoiseSettings) {
        for (i, buf) in self.params.iter().enumerate() {
            // Index 0 is the prepare pass (stride unused); index i+1 is step i with stride 2^i.
            let stride = if i == 0 { 1 } else { 1u32 << (i - 1) };
            let p = DenoiseParams {
                width: self.width,
                height: self.height,
                stride,
                _p0: 0,
                sigma_color: settings.sigma_color,
                sigma_albedo: settings.sigma_albedo,
                normal_power: settings.normal_power,
                sigma_depth: settings.sigma_depth,
            };
            ctx.queue.write_buffer(buf, 0, bytemuck::bytes_of(&p));
        }
    }

    /// Buffer holding the filtered image after the last step.
    fn result(&self) -> &wgpu::Buffer {
        if (ATROUS_STEPS - 1).is_multiple_of(2) {
            &self.pong
        } else {
            &self.ping
        }
    }

    /// Guide and input buffers for a training-data dump: the noisy mean radiance (after prepare),
    /// albedo (RGB), shading normal (XYZ) and hit distance, one value per pixel, row-major.
    pub async fn features(&self, ctx: &GpuContext) -> Result<Features, GpuError> {
        let groups = (self.width.div_ceil(8), self.height.div_ceil(8), 1);
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("features"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("aov"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.aov_pipeline);
            pass.set_bind_group(0, &self.aov_bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
            if self.two_guide {
                pass.set_bind_group(0, &self.aov_bg_glass, &[]);
                pass.dispatch_workgroups(groups.0, groups.1, groups.2);
            }
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("denoise-prepare"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.prepare);
            pass.set_bind_group(0, &self.prepare_bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        ctx.queue.submit(Some(enc.finish()));
        let texels = |bytes: Vec<u8>| -> Vec<[f32; 4]> { bytemuck::cast_slice(&bytes).to_vec() };
        let size = self.albedo.size();
        let noisy = texels(readback::read_buffer(ctx, &self.ping, self.ping.size()).await?);
        let albedo = texels(readback::read_buffer(ctx, &self.albedo, size).await?);
        let normal = texels(readback::read_buffer(ctx, &self.normal, size).await?);
        let glass_albedo = texels(readback::read_buffer(ctx, &self.glass_albedo, size).await?);
        let glass_normal = texels(readback::read_buffer(ctx, &self.glass_normal, size).await?);
        Ok(Features {
            noisy: noisy.iter().flat_map(|t| [t[0], t[1], t[2]]).collect(),
            albedo: albedo.iter().flat_map(|t| [t[0], t[1], t[2]]).collect(),
            normal: normal.iter().flat_map(|t| [t[0], t[1], t[2]]).collect(),
            depth: normal.iter().map(|t| t[3]).collect(),
            glass_albedo: glass_albedo
                .iter()
                .flat_map(|t| [t[0], t[1], t[2]])
                .collect(),
            glass_normal: glass_normal
                .iter()
                .flat_map(|t| [t[0], t[1], t[2]])
                .collect(),
            glass_depth: glass_normal.iter().map(|t| t[3]).collect(),
        })
    }

    /// Run the AOV pass, the prepare pass and all filter steps on the current accumulation,
    /// and return the filtered radiance as RGB, row-major.
    pub async fn run(&self, ctx: &GpuContext) -> Result<Vec<f32>, GpuError> {
        let groups = (self.width.div_ceil(8), self.height.div_ceil(8), 1);
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("denoise"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("aov"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.aov_pipeline);
            pass.set_bind_group(0, &self.aov_bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
            pass.set_bind_group(0, &self.aov_bg_glass, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("denoise-prepare"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.prepare);
            pass.set_bind_group(0, &self.prepare_bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        for bg in &self.steps {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("atrous"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.atrous);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        ctx.queue.submit(Some(enc.finish()));

        let result = self.result();
        let bytes = readback::read_buffer(ctx, result, result.size()).await?;
        let texels: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
        Ok(texels.iter().flat_map(|t| [t[0], t[1], t[2]]).collect())
    }
}
