//! Shader compilation: preprocess with `glint-shaders`, validate with naga on
//! native (line-mapped errors), then create the module inside an error scope
//! so a bad shader surfaces as a [`GpuError::Shader`] instead of a panic.

use glint_shaders::{Defines, Preprocessed};

use crate::{GpuContext, GpuError};

/// Preprocess and compile `entry` (path relative to `wgsl/`).
pub async fn compile(
    ctx: &GpuContext,
    entry: &str,
    defines: &Defines,
) -> Result<(wgpu::ShaderModule, Preprocessed), GpuError> {
    let pre = glint_shaders::preprocess(entry, defines)?;
    #[cfg(not(target_arch = "wasm32"))]
    glint_shaders::validate(&pre)?;
    let module = ctx
        .scoped(|d| {
            d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry),
                source: wgpu::ShaderSource::Wgsl(pre.source.as_str().into()),
            })
        })
        .await
        .map_err(|e| GpuError::Shader(format!("{entry}: {e}")))?;
    Ok((module, pre))
}

/// Create a compute pipeline with an automatic layout, inside an error scope.
pub async fn compute_pipeline(
    ctx: &GpuContext,
    label: &str,
    module: &wgpu::ShaderModule,
    entry_point: &str,
    layout: Option<&wgpu::PipelineLayout>,
) -> Result<wgpu::ComputePipeline, GpuError> {
    ctx.scoped(|d| {
        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout,
            module,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        })
    })
    .await
}
