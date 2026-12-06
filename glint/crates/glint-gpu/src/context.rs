//! [`GpuContext`]: owns the wgpu instance/adapter/device/queue and tracks
//! device health. Device loss is not fatal: callers check
//! [`GpuContext::is_lost`] and rebuild the context (brief §8).

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use crate::{Capabilities, GpuError};

/// Options for [`GpuContext::new`].
#[derive(Debug, Clone, Default)]
pub struct ContextOptions {
    /// Prefer a low-power (integrated) adapter.
    pub low_power: bool,
    /// Accept a software/fallback adapter (e.g. lavapipe in CI).
    pub allow_software: bool,
}

/// Live GPU state plus health flags.
pub struct GpuContext {
    /// wgpu instance.
    pub instance: wgpu::Instance,
    /// Selected adapter.
    pub adapter: wgpu::Adapter,
    /// Logical device.
    pub device: wgpu::Device,
    /// Submission queue.
    pub queue: wgpu::Queue,
    /// Detected capabilities.
    pub caps: Capabilities,
    lost: Arc<AtomicBool>,
    lost_reason: Arc<Mutex<Option<String>>>,
    errors: Arc<Mutex<Vec<String>>>,
}

impl std::fmt::Debug for GpuContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuContext")
            .field("caps", &self.caps)
            .finish_non_exhaustive()
    }
}

impl GpuContext {
    /// Create a wgpu instance for the current platform (WebGPU in the browser,
    /// native backends otherwise).
    pub fn create_instance() -> wgpu::Instance {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        if cfg!(target_arch = "wasm32") {
            desc.backends = wgpu::Backends::BROWSER_WEBGPU;
        } else if desc.backends == wgpu::Backends::default() {
            desc.backends = wgpu::Backends::PRIMARY;
        }
        wgpu::Instance::new(desc)
    }

    /// Create a context with a fresh instance and no surface.
    pub async fn new(opts: &ContextOptions) -> Result<Self, GpuError> {
        Self::with_instance(Self::create_instance(), None, opts).await
    }

    /// Create a context on `instance`, optionally compatible with `surface`.
    pub async fn with_instance(
        instance: wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
        opts: &ContextOptions,
    ) -> Result<Self, GpuError> {
        let power_preference = if opts.low_power {
            wgpu::PowerPreference::LowPower
        } else {
            wgpu::PowerPreference::HighPerformance
        };
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference,
                force_fallback_adapter: false,
                compatible_surface: surface,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| GpuError::NoAdapter(e.to_string()))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu && !opts.allow_software {
            log::warn!(
                "using software adapter '{}' — expect very slow rendering",
                info.name
            );
        }

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("glint-device"),
                required_features: Capabilities::features_to_request(&adapter),
                required_limits: Capabilities::limits_to_request(&adapter),
                ..Default::default()
            })
            .await
            .map_err(|e| GpuError::DeviceRequest(e.to_string()))?;

        let lost = Arc::new(AtomicBool::new(false));
        let lost_reason = Arc::new(Mutex::new(None));
        {
            let lost = lost.clone();
            let lost_reason = lost_reason.clone();
            device.set_device_lost_callback(move |reason, msg| {
                log::error!("GPU device lost ({reason:?}): {msg}");
                *lost_reason.lock().unwrap() = Some(format!("{reason:?}: {msg}"));
                lost.store(true, Ordering::SeqCst);
            });
        }
        let errors = Arc::new(Mutex::new(Vec::new()));
        {
            let errors = errors.clone();
            device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
                log::error!("uncaptured GPU error: {e}");
                errors.lock().unwrap().push(e.to_string());
            }));
        }

        let caps = Capabilities::new(&adapter, &device);
        log::info!(
            "GPU ready: {} ({}, {})",
            caps.adapter_name,
            caps.backend,
            caps.device_type
        );
        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            caps,
            lost,
            lost_reason,
            errors,
        })
    }

    /// Whether the device has been lost. All further GPU work is a no-op.
    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::SeqCst)
    }

    /// Reason reported by the device-lost callback, if lost.
    pub fn lost_reason(&self) -> Option<String> {
        self.lost_reason.lock().unwrap().clone()
    }

    /// Return [`GpuError::DeviceLost`] if the device is gone.
    pub fn check_alive(&self) -> Result<(), GpuError> {
        if self.is_lost() {
            Err(GpuError::DeviceLost(
                self.lost_reason().unwrap_or_else(|| "unknown".into()),
            ))
        } else {
            Ok(())
        }
    }

    /// Drain uncaptured errors recorded since the last call.
    pub fn take_errors(&self) -> Vec<String> {
        std::mem::take(&mut self.errors.lock().unwrap())
    }

    /// Run an async closure inside a validation + OOM error scope and turn
    /// any captured error into a [`GpuError`].
    pub async fn scoped<T>(&self, f: impl FnOnce(&wgpu::Device) -> T) -> Result<T, GpuError> {
        let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let val = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let out = f(&self.device);
        let val_err = val.pop().await;
        let oom_err = oom.pop().await;
        if let Some(e) = oom_err.or(val_err) {
            return Err(e.into());
        }
        Ok(out)
    }

    /// Simulate device loss (testing and the demo's "lose device" button).
    pub fn destroy(&self) {
        self.device.destroy();
    }
}
