//! GPU pass timing with timestamp queries. Each timed compute pass gets a
//! start and an end timestamp; the resolved ticks are read back and converted
//! to milliseconds. Needs the `TIMESTAMP_QUERY` device feature (see `caps`).

use crate::{GpuContext, GpuError, readback};

/// Query set, resolve buffer and tick period for a run of timed passes.
pub struct PassTiming {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    period_ns: f32,
}

impl PassTiming {
    /// Room for `passes` timed passes (two timestamps each).
    pub fn new(ctx: &GpuContext, passes: u32) -> Result<Self, GpuError> {
        if !ctx.caps.timestamp_query {
            return Err(GpuError::Validation(
                "timestamp queries are not supported on this device".into(),
            ));
        }
        let count = passes * 2;
        let set = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("pass-timing"),
            ty: wgpu::QueryType::Timestamp,
            count,
        });
        let resolve = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pass-timing-resolve"),
            size: count as u64 * 8,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Ok(Self {
            set,
            resolve,
            period_ns: ctx.queue.get_timestamp_period(),
        })
    }

    /// Timestamp writes for pass `index` (start at 2·index, end at 2·index + 1).
    pub fn writes(&self, index: u32) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.set,
            beginning_of_pass_write_index: Some(index * 2),
            end_of_pass_write_index: Some(index * 2 + 1),
        }
    }

    /// Resolve the first `passes` passes into the readback buffer.
    pub fn resolve(&self, enc: &mut wgpu::CommandEncoder, passes: u32) {
        enc.resolve_query_set(&self.set, 0..passes * 2, &self.resolve, 0);
    }

    /// Durations in milliseconds for the first `passes` passes.
    pub async fn read_ms(&self, ctx: &GpuContext, passes: u32) -> Result<Vec<f64>, GpuError> {
        let bytes = readback::read_buffer(ctx, &self.resolve, passes as u64 * 16).await?;
        let ticks: &[u64] = bytemuck::cast_slice(&bytes);
        Ok((0..passes as usize)
            .map(|i| {
                let dt = ticks[2 * i + 1].saturating_sub(ticks[2 * i]);
                dt as f64 * self.period_ns as f64 * 1e-6
            })
            .collect())
    }
}
