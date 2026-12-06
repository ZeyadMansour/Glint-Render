//! Adapter capability detection (brief §8): query limits and optional
//! features once at startup and select code paths accordingly. A baseline path
//! that needs none of the optional features always exists.

use glint_shaders::Defines;

/// What the selected adapter can do, and which optional features Glint
/// enabled on the device.
#[derive(Debug, Clone)]
pub struct Capabilities {
    /// Adapter name as reported by the driver/browser.
    pub adapter_name: String,
    /// Backend in use (Vulkan, Metal, Dx12, BrowserWebGpu, ...).
    pub backend: String,
    /// Device type (discrete, integrated, CPU/software, ...).
    pub device_type: String,
    /// Driver name and version, when available.
    pub driver: String,
    /// `shader-f16` enabled.
    pub shader_f16: bool,
    /// `subgroups` enabled.
    pub subgroups: bool,
    /// `timestamp-query` enabled.
    pub timestamp_query: bool,
    /// `float32-filterable` enabled.
    pub float32_filterable: bool,
    /// Limits actually granted to the device.
    pub limits: wgpu::Limits,
}

impl Capabilities {
    /// Optional features Glint uses when present.
    pub const OPTIONAL_FEATURES: wgpu::Features = wgpu::Features::SHADER_F16
        .union(wgpu::Features::SUBGROUP)
        .union(wgpu::Features::TIMESTAMP_QUERY)
        .union(wgpu::Features::FLOAT32_FILTERABLE);

    /// Features to request: the intersection of what we want and what the
    /// adapter offers. Never requests anything unsupported.
    pub fn features_to_request(adapter: &wgpu::Adapter) -> wgpu::Features {
        adapter.features() & Self::OPTIONAL_FEATURES
    }

    /// Limits to request: WebGPU defaults, raised to the adapter's maximum
    /// for the storage limits that bound scene size (§8 "chunk large scenes").
    pub fn limits_to_request(adapter: &wgpu::Adapter) -> wgpu::Limits {
        let a = adapter.limits();
        wgpu::Limits {
            max_storage_buffer_binding_size: a.max_storage_buffer_binding_size,
            max_buffer_size: a.max_buffer_size,
            max_storage_buffers_per_shader_stage: a.max_storage_buffers_per_shader_stage,
            max_compute_workgroup_storage_size: a.max_compute_workgroup_storage_size,
            max_compute_invocations_per_workgroup: a.max_compute_invocations_per_workgroup,
            ..wgpu::Limits::defaults()
        }
        .using_resolution(a.clone())
    }

    /// Build from the adapter and the features/limits granted to the device.
    pub fn new(adapter: &wgpu::Adapter, device: &wgpu::Device) -> Self {
        let info = adapter.get_info();
        let f = device.features();
        Self {
            adapter_name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            driver: format!("{} {}", info.driver, info.driver_info)
                .trim()
                .to_owned(),
            shader_f16: f.contains(wgpu::Features::SHADER_F16),
            subgroups: f.contains(wgpu::Features::SUBGROUP),
            timestamp_query: f.contains(wgpu::Features::TIMESTAMP_QUERY),
            float32_filterable: f.contains(wgpu::Features::FLOAT32_FILTERABLE),
            limits: device.limits(),
        }
    }

    /// Shader defines describing these capabilities, plus engine constants.
    /// Kernels branch with `#ifdef GLINT_F16` etc.; the `#else` path must be
    /// the baseline that works everywhere.
    pub fn shader_defines(&self) -> Defines {
        use glint_core::settings::{IMAGE_WORKGROUP_SIZE, LINEAR_WORKGROUP_SIZE};
        let mut d = Defines::with_engine_constants(IMAGE_WORKGROUP_SIZE, LINEAR_WORKGROUP_SIZE);
        // M0: feature flags are exported but no kernel needs them yet. They
        // are wired here so later milestones only add `#ifdef` branches.
        if self.shader_f16 {
            d.flag("GLINT_F16");
        }
        if self.subgroups {
            d.flag("GLINT_SUBGROUPS");
        }
        d
    }

    /// Multi-line human-readable summary.
    pub fn summary(&self) -> String {
        let l = &self.limits;
        format!(
            "adapter            : {}\n\
             backend / type     : {} / {}\n\
             driver             : {}\n\
             shader-f16         : {}\n\
             subgroups          : {}\n\
             timestamp-query    : {}\n\
             float32-filterable : {}\n\
             maxStorageBufferBindingSize : {} MiB\n\
             maxBufferSize               : {} MiB\n\
             maxStorageBuffersPerStage   : {}\n\
             maxComputeWorkgroupStorage  : {} KiB\n\
             maxComputeInvocations/WG    : {}",
            self.adapter_name,
            self.backend,
            self.device_type,
            self.driver,
            self.shader_f16,
            self.subgroups,
            self.timestamp_query,
            self.float32_filterable,
            l.max_storage_buffer_binding_size / (1 << 20),
            l.max_buffer_size / (1 << 20),
            l.max_storage_buffers_per_shader_stage,
            l.max_compute_workgroup_storage_size / 1024,
            l.max_compute_invocations_per_workgroup,
        )
    }
}
