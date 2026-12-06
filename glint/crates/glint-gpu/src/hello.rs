//! M0 hello renderer: a compute kernel accumulates jittered samples of a
//! triangle into an f32 accumulation buffer; a render pass resolves and
//! presents it. Same structure as the path tracer from M1 onward:
//! `dispatch_sample` → accumulation buffer → `present` (never mutates it).

use glint_core::{FrameUniforms, RenderSettings};
use wgpu::util::DeviceExt;

use crate::{GpuContext, GpuError, kernel, readback};

/// Bytes per accumulation texel (`vec4<f32>`).
pub const ACCUM_TEXEL_BYTES: u64 = 16;

/// GPU resources for the hello pipeline.
pub struct HelloRenderer {
    settings: RenderSettings,
    frame_index: u32,
    uniforms: wgpu::Buffer,
    accum: wgpu::Buffer,
    compute: wgpu::ComputePipeline,
    compute_bg: wgpu::BindGroup,
    present: Option<(wgpu::RenderPipeline, wgpu::BindGroup)>,
}

impl HelloRenderer {
    /// Create the renderer. `present_format` is the surface format to build
    /// the present pipeline for (`None` for headless use).
    pub async fn new(
        ctx: &GpuContext,
        settings: RenderSettings,
        present_format: Option<wgpu::TextureFormat>,
    ) -> Result<Self, GpuError> {
        ctx.check_alive()?;
        let device = &ctx.device;
        let accum_size = settings.pixel_count() as u64 * ACCUM_TEXEL_BYTES;
        if accum_size > ctx.caps.limits.max_storage_buffer_binding_size {
            return Err(GpuError::OutOfMemory(format!(
                "accumulation buffer of {accum_size} bytes exceeds maxStorageBufferBindingSize"
            )));
        }
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("frame-uniforms"),
            contents: bytemuck::bytes_of(&FrameUniforms::new(&settings, 0)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let accum = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("accum"),
            size: accum_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let defines = ctx.caps.shader_defines();
        let (cmod, _) = kernel::compile(ctx, "kernels/hello.wgsl", &defines).await?;
        let compute = kernel::compute_pipeline(ctx, "hello", &cmod, "main", None).await?;
        let compute_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hello-bg"),
            layout: &compute.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: accum.as_entire_binding(),
                },
            ],
        });

        let present = match present_format {
            None => None,
            Some(format) => {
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
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("present-bg"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniforms.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: accum.as_entire_binding(),
                        },
                    ],
                });
                Some((pipeline, bg))
            }
        };

        Ok(Self {
            settings,
            frame_index: 0,
            uniforms,
            accum,
            compute,
            compute_bg,
            present,
        })
    }

    /// Samples accumulated so far.
    pub fn samples(&self) -> u32 {
        self.frame_index
    }

    /// Render settings in use.
    pub fn settings(&self) -> &RenderSettings {
        &self.settings
    }

    /// Restart accumulation (camera/scene change).
    pub fn reset(&mut self) {
        self.frame_index = 0;
    }

    /// Record one progressive sample per pixel into `enc` and submit-ready
    /// uniforms. The image dispatch is bounded by the image size; M1/M2 add
    /// tiled dispatch for heavy kernels.
    pub fn dispatch_sample(&mut self, ctx: &GpuContext, enc: &mut wgpu::CommandEncoder) {
        ctx.queue.write_buffer(
            &self.uniforms,
            0,
            bytemuck::bytes_of(&FrameUniforms::new(&self.settings, self.frame_index)),
        );
        let (gx, gy) = self.settings.image_workgroups();
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("hello-sample"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.compute);
        pass.set_bind_group(0, &self.compute_bg, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
        drop(pass);
        self.frame_index += 1;
    }

    /// Record the resolve/present pass into `target`. No-op when built
    /// without a present format.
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

    /// Accumulate `n` samples (one submission each — bounded work per submit).
    pub fn render_samples(&mut self, ctx: &GpuContext, n: u32) {
        for _ in 0..n {
            let mut enc = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sample"),
                });
            self.dispatch_sample(ctx, &mut enc);
            ctx.queue.submit([enc.finish()]);
        }
    }

    /// Read back the raw accumulation buffer (`rgb` sum, `a` sample count).
    pub async fn read_accum(&self, ctx: &GpuContext) -> Result<Vec<[f32; 4]>, GpuError> {
        let bytes = readback::read_buffer(ctx, &self.accum, self.accum.size()).await?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }
}
