//! Wavefront execution of the path tracer (M2; see `kernels/wavefront.wgsl`).
//!
//! One sample is one command encoder: an init pass, then per bounce a prepare pass
//! (writes the indirect dispatch size from the live count), an intersection pass and
//! a shading pass, both indirect. Shading compacts the surviving paths into the next
//! queue with an atomic counter, so later bounces dispatch only live paths.
//!
//! Storage buffers used by the wavefront passes: nodes, triangles, aux, materials,
//! accumulation, emitters, vertex attributes, environment, paths, queues, counts, and
//! the sampler-visible textures. That is 11 storage buffers per stage, above the
//! WebGPU baseline of 8, so the wavefront is used only when the adapter allows it.

use glint_core::PathParams;
use wgpu::util::DeviceExt;

use crate::{GpuContext, GpuError, kernel};

/// Bytes per path state (`PathState` in `wavefront.wgsl`).
pub const PATH_STATE_BYTES: u64 = 192;
/// Storage buffers per stage needed by the wavefront passes.
pub const REQUIRED_STORAGE_BUFFERS: u32 = 11;

/// Buffers and textures shared with the megakernel, borrowed for bind-group creation.
pub struct SharedResources<'a> {
    /// BVH nodes (BLAS and TLAS).
    pub nodes: &'a wgpu::Buffer,
    /// Triangles, prototypes concatenated.
    pub triangles: &'a wgpu::Buffer,
    /// Spheres and instance records.
    pub aux: &'a wgpu::Buffer,
    /// Materials.
    pub materials: &'a wgpu::Buffer,
    /// Accumulation buffer (read-write).
    pub accum: &'a wgpu::Buffer,
    /// Emissive triangles.
    pub emitters: &'a wgpu::Buffer,
    /// Per-corner vertex attributes.
    pub vattr: &'a wgpu::Buffer,
    /// Environment map floats.
    pub env: &'a wgpu::Buffer,
    /// Camera uniforms.
    pub camera: &'a wgpu::Buffer,
    /// Sobol direction numbers.
    pub sobol: &'a wgpu::Buffer,
    /// Multiple-scattering table.
    pub ms: &'a wgpu::Buffer,
    /// Base-colour texture array.
    pub base_tex: &'a wgpu::TextureView,
    /// Metallic-roughness texture array.
    pub mr_tex: &'a wgpu::TextureView,
    /// Normal-map texture array.
    pub normal_tex: &'a wgpu::TextureView,
    /// Emissive texture array.
    pub emissive_tex: &'a wgpu::TextureView,
    /// Material sampler.
    pub sampler: &'a wgpu::Sampler,
}

/// The wavefront pipelines, bind groups and per-path buffers.
pub struct Wavefront {
    init: wgpu::ComputePipeline,
    prepare: wgpu::ComputePipeline,
    intersect: wgpu::ComputePipeline,
    shade: wgpu::ComputePipeline,
    /// Bind groups with the current queue = A (index 0) and current queue = B (index 1).
    bind: [wgpu::BindGroup; 2],
    counts: wgpu::Buffer,
    /// Indirect dispatch arguments, copied from `counts[4..7]` after each prepare pass.
    indirect: wgpu::Buffer,
    params: wgpu::Buffer,
    _selectors: [wgpu::Buffer; 2],
    pixels: u32,
}

fn entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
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

fn texture(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

impl Wavefront {
    /// Build the pipelines and buffers for an image of `pixels` paths.
    pub async fn new(
        ctx: &GpuContext,
        res: &SharedResources<'_>,
        pixels: u32,
        defines: &glint_shaders::Defines,
    ) -> Result<Self, GpuError> {
        let device = &ctx.device;
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let uniform = wgpu::BufferBindingType::Uniform;
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wavefront-bgl"),
            entries: &[
                entry(0, uniform),
                entry(1, uniform),
                entry(2, ro),
                entry(3, ro),
                entry(4, ro),
                entry(5, ro),
                entry(6, rw),
                entry(7, ro),
                entry(8, ro),
                texture(9),
                texture(10),
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                texture(12),
                entry(13, uniform),
                texture(14),
                entry(15, uniform),
                entry(16, ro),
                entry(17, rw),
                entry(18, rw),
                entry(19, rw),
                entry(28, uniform),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wavefront-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let (module, _) = kernel::compile(ctx, "kernels/wavefront.wgsl", defines).await?;
        let init =
            kernel::compute_pipeline(ctx, "wf_init", &module, "wf_init", Some(&layout)).await?;
        let prepare =
            kernel::compute_pipeline(ctx, "wf_prepare", &module, "wf_prepare", Some(&layout))
                .await?;
        let intersect =
            kernel::compute_pipeline(ctx, "wf_intersect", &module, "wf_intersect", Some(&layout))
                .await?;
        let shade =
            kernel::compute_pipeline(ctx, "wf_shade", &module, "wf_shade", Some(&layout)).await?;

        let paths = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf-paths"),
            size: pixels as u64 * PATH_STATE_BYTES,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let queues = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf-queues"),
            size: 2 * pixels as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        // counts[0], counts[1]: live counts of queues A and B; counts[4..7]: indirect args.
        let counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf-counts"),
            size: 8 * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        // Separate from `counts`: a buffer cannot be read-write storage and indirect
        // arguments in the same usage scope, so the arguments are copied out.
        let indirect = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf-indirect"),
            size: 16,
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf-params"),
            size: std::mem::size_of::<PathParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Selector (cur, next, count, pad) for each parity.
        let sel = |cur: u32, next: u32| {
            let data = [cur, next, pixels, 0u32];
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("wf-sel"),
                contents: bytemuck::cast_slice(&data),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let selectors = [sel(0, 1), sel(1, 0)];

        let make_bind = |sel_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wavefront-bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: res.camera.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: res.nodes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: res.triangles.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: res.aux.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: res.materials.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: res.accum.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: res.emitters.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: res.vattr.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(res.base_tex),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(res.mr_tex),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::Sampler(res.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: wgpu::BindingResource::TextureView(res.normal_tex),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: res.ms.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: wgpu::BindingResource::TextureView(res.emissive_tex),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: res.sobol.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 16,
                        resource: res.env.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 17,
                        resource: paths.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 18,
                        resource: queues.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 19,
                        resource: counts.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 28,
                        resource: sel_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let bind = [make_bind(&selectors[0]), make_bind(&selectors[1])];
        Ok(Self {
            init,
            prepare,
            intersect,
            shade,
            bind,
            counts,
            indirect,
            params,
            _selectors: selectors,
            pixels,
        })
    }

    /// Path-trace one progressive sample of the whole image. `params` are the frame's
    /// parameters with the full-image tile (`frame_index` included).
    pub fn render_sample(&self, ctx: &GpuContext, params: &PathParams) {
        ctx.queue
            .write_buffer(&self.params, 0, bytemuck::bytes_of(params));
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wavefront"),
            });
        let groups = self
            .pixels
            .div_ceil(glint_core::settings::LINEAR_WORKGROUP_SIZE);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wf-init"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.init);
            pass.set_bind_group(0, &self.bind[0], &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        for bounce in 0..=params.max_bounces {
            let cur = (bounce % 2) as usize;
            let next = 1 - cur;
            enc.clear_buffer(&self.counts, next as u64 * 4, Some(4));
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wf-prepare"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.prepare);
                pass.set_bind_group(0, &self.bind[cur], &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&self.counts, 16, &self.indirect, 0, 12);
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wf-intersect"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.intersect);
                pass.set_bind_group(0, &self.bind[cur], &[]);
                pass.dispatch_workgroups_indirect(&self.indirect, 0);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wf-shade"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.shade);
                pass.set_bind_group(0, &self.bind[cur], &[]);
                pass.dispatch_workgroups_indirect(&self.indirect, 0);
            }
        }
        ctx.queue.submit([enc.finish()]);
    }

    /// Passes per sample: one init, then prepare, intersect and shade per bounce.
    pub fn passes_per_sample(max_bounces: u32) -> u32 {
        1 + 3 * (max_bounces + 1)
    }

    /// Same passes as `render_sample`, each timed with timestamp queries. Returns
    /// the number of timed passes, written into `timing`.
    pub fn render_sample_timed(
        &self,
        ctx: &GpuContext,
        params: &PathParams,
        timing: &crate::timing::PassTiming,
    ) -> u32 {
        ctx.queue
            .write_buffer(&self.params, 0, bytemuck::bytes_of(params));
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wavefront-timed"),
            });
        let groups = self
            .pixels
            .div_ceil(glint_core::settings::LINEAR_WORKGROUP_SIZE);
        let mut k = 0u32;
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wf-init"),
                timestamp_writes: Some(timing.writes(k)),
            });
            k += 1;
            pass.set_pipeline(&self.init);
            pass.set_bind_group(0, &self.bind[0], &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        for bounce in 0..=params.max_bounces {
            let cur = (bounce % 2) as usize;
            let next = 1 - cur;
            enc.clear_buffer(&self.counts, next as u64 * 4, Some(4));
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wf-prepare"),
                    timestamp_writes: Some(timing.writes(k)),
                });
                k += 1;
                pass.set_pipeline(&self.prepare);
                pass.set_bind_group(0, &self.bind[cur], &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&self.counts, 16, &self.indirect, 0, 12);
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wf-intersect"),
                    timestamp_writes: Some(timing.writes(k)),
                });
                k += 1;
                pass.set_pipeline(&self.intersect);
                pass.set_bind_group(0, &self.bind[cur], &[]);
                pass.dispatch_workgroups_indirect(&self.indirect, 0);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wf-shade"),
                    timestamp_writes: Some(timing.writes(k)),
                });
                k += 1;
                pass.set_pipeline(&self.shade);
                pass.set_bind_group(0, &self.bind[cur], &[]);
                pass.dispatch_workgroups_indirect(&self.indirect, 0);
            }
        }
        timing.resolve(&mut enc, k);
        ctx.queue.submit([enc.finish()]);
        k
    }
}
