//! M0 cross-target probe: run `kernels/hash_test.wgsl` and compare every
//! output bit-for-bit with `glint_core::hash::pcg_hash`. This is also the
//! template for the shader test harness (brief §10): GPU kernel on small
//! inputs vs. CPU reference.
//!
//! The work is split into dispatch chunks of at most
//! [`MAX_WORKGROUPS_PER_DISPATCH`] workgroups, each reading its own uniform
//! slot through a dynamic offset. This is the watchdog-safe dispatch
//! pattern every large kernel will use.

use glint_core::{
    HashParams,
    hash::pcg_hash,
    settings::{LINEAR_WORKGROUP_SIZE, MAX_WORKGROUPS_PER_DISPATCH},
};
use wgpu::util::DeviceExt;

use crate::{GpuContext, GpuError, kernel, readback};

/// Result of [`run_hash_selftest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelfTestReport {
    /// Values computed.
    pub count: u32,
    /// Dispatches issued (chunks).
    pub dispatches: u32,
    /// Values that differed from the CPU reference.
    pub mismatches: u32,
    /// First mismatch: (index, gpu, cpu).
    pub first_mismatch: Option<(u32, u32, u32)>,
}

impl SelfTestReport {
    /// All values matched.
    pub fn passed(&self) -> bool {
        self.mismatches == 0
    }
}

/// Split `count` invocations into `(first_index, workgroups)` chunks, each at
/// most `max_groups` workgroups of `group_size`.
pub fn plan_chunks(count: u32, group_size: u32, max_groups: u32) -> Vec<(u32, u32)> {
    let total_groups = count.div_ceil(group_size);
    (0..total_groups.div_ceil(max_groups))
        .map(|c| {
            let first_group = c * max_groups;
            (
                first_group * group_size,
                (total_groups - first_group).min(max_groups),
            )
        })
        .collect()
}

/// Run the hash kernel over `count` values with `seed`.
pub async fn run_hash_selftest(
    ctx: &GpuContext,
    count: u32,
    seed: u32,
) -> Result<SelfTestReport, GpuError> {
    run_hash_selftest_with_limit(ctx, count, seed, MAX_WORKGROUPS_PER_DISPATCH).await
}

/// As [`run_hash_selftest`] with an explicit per-dispatch workgroup cap
/// (tests use a tiny cap to exercise multi-chunk dispatch).
pub async fn run_hash_selftest_with_limit(
    ctx: &GpuContext,
    count: u32,
    seed: u32,
    max_groups: u32,
) -> Result<SelfTestReport, GpuError> {
    ctx.check_alive()?;
    let device = &ctx.device;
    let (module, _) =
        kernel::compile(ctx, "kernels/hash_test.wgsl", &ctx.caps.shader_defines()).await?;

    let chunks = plan_chunks(count, LINEAR_WORKGROUP_SIZE, max_groups);
    let stride = ctx.caps.limits.min_uniform_buffer_offset_alignment.max(16) as usize;
    let mut uniform_bytes = vec![0u8; stride * chunks.len()];
    for (i, &(offset, _)) in chunks.iter().enumerate() {
        let p = HashParams {
            count,
            seed,
            offset,
            _pad: 0,
        };
        uniform_bytes[i * stride..i * stride + 16].copy_from_slice(bytemuck::bytes_of(&p));
    }
    let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("hash-params"),
        contents: &uniform_bytes,
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let out_size = (count as u64 * 4).max(4);
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hash-out"),
        size: out_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("hash-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(16),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("hash-layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline =
        kernel::compute_pipeline(ctx, "hash-test", &module, "main", Some(&layout)).await?;
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("hash-bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniforms,
                    offset: 0,
                    size: wgpu::BufferSize::new(16),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out.as_entire_binding(),
            },
        ],
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("hash"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("hash"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        for (i, &(_, groups)) in chunks.iter().enumerate() {
            pass.set_bind_group(0, &bind_group, &[(i * stride) as u32]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
    }
    ctx.queue.submit([enc.finish()]);

    let bytes = readback::read_buffer(ctx, &out, out_size).await?;
    let gpu: &[u32] = bytemuck::cast_slice(&bytes);
    let mut report = SelfTestReport {
        count,
        dispatches: chunks.len() as u32,
        mismatches: 0,
        first_mismatch: None,
    };
    for (i, &g) in gpu.iter().take(count as usize).enumerate() {
        let c = pcg_hash(i as u32 ^ seed);
        if g != c {
            report.mismatches += 1;
            report.first_mismatch.get_or_insert((i as u32, g, c));
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::plan_chunks;

    #[test]
    fn chunks_cover_exactly() {
        let c = plan_chunks(1000, 64, 4);
        assert_eq!(c, vec![(0, 4), (256, 4), (512, 4), (768, 4)]);
        let c = plan_chunks(1025, 64, 4);
        assert_eq!(c.last(), Some(&(1024, 1)));
        assert_eq!(c.iter().map(|x| x.1).sum::<u32>(), 1025u32.div_ceil(64));
    }
}
