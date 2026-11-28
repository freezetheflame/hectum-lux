use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, anyhow, bail};
use ash::vk;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

static VALIDATION_ISSUE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Total number of Vulkan Validation / Performance warnings or errors observed in this process.
pub fn validation_issue_count() -> usize {
    VALIDATION_ISSUE_COUNT.load(Ordering::Relaxed)
}

unsafe extern "system" fn vulkan_debug_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    message_type: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _p_user_data: *mut c_void,
) -> vk::Bool32 {
    if p_callback_data.is_null() {
        return vk::FALSE;
    }

    // SAFETY: Vulkan guarantees `p_callback_data` points to a valid callback struct for the
    // duration of this synchronous callback invocation, and `p_message` is a valid C string
    // when non-null.
    let message = unsafe {
        let data = &*p_callback_data;
        if data.p_message.is_null() {
            "<empty validation message>"
        } else {
            CStr::from_ptr(data.p_message)
                .to_str()
                .unwrap_or("<non-utf8 validation message>")
        }
    };

    if message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        VALIDATION_ISSUE_COUNT.fetch_add(1, Ordering::Relaxed);
        log::error!("[Vulkan {:?}] {message}", message_type);
    } else if message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
        VALIDATION_ISSUE_COUNT.fetch_add(1, Ordering::Relaxed);
        log::warn!("[Vulkan {:?}] {message}", message_type);
    } else {
        log::debug!("[Vulkan {:?}] {message}", message_type);
    }

    vk::FALSE
}

fn build_debug_messenger_create_info() -> vk::DebugUtilsMessengerCreateInfoEXT<'static> {
    vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
        )
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(vulkan_debug_callback))
}

/// Owns core Vulkan 1.3 handles from `Entry` down to the logical `Device` and `Queue`.
pub struct VulkanContext {
    /// Keeps dynamically loaded `vulkan-1.dll` (`libloading::Library`) mapped in memory for the
    /// entire lifetime of `instance` and `device` function pointers; dropped last.
    pub device: ash::Device,
    pub graphics_queue: vk::Queue,
    pub physical_device: vk::PhysicalDevice,
    pub queue_family_index: u32,
    pub device_name: String,
    pub ray_tracing_supported: bool,
    pub accel_struct_loader: Option<ash::khr::acceleration_structure::Device>,
    pub surface_loader: ash::khr::surface::Instance,
    pub surface: vk::SurfaceKHR,
    pub debug_utils_loader: Option<ash::ext::debug_utils::Instance>,
    pub debug_messenger: Option<vk::DebugUtilsMessengerEXT>,
    pub instance: ash::Instance,
    _entry: ash::Entry,
}

impl VulkanContext {
    pub fn new(
        display_handle: RawDisplayHandle,
        window_handle: RawWindowHandle,
    ) -> Result<Self> {
        // SAFETY: Dynamically loads `vulkan-1.dll` from the OS loader path.
        let entry = unsafe { ash::Entry::load() }.context("failed to load Vulkan loader")?;

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"my_renderer")
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"my_renderer")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_3);

        let mut extension_names: Vec<*const c_char> =
            ash_window::enumerate_required_extensions(display_handle)
                .context("failed to query required window surface extensions")?
                .to_vec();

        let enable_validation = cfg!(debug_assertions);
        let validation_layer_name = c"VK_LAYER_KHRONOS_validation";
        let mut layer_names: Vec<*const c_char> = Vec::new();

        if enable_validation {
            // SAFETY: Valid `Entry` queries global layer properties with no external preconditions.
            let available_layers = unsafe { entry.enumerate_instance_layer_properties() }
                .context("failed to enumerate Vulkan instance layers")?;

            let has_validation = available_layers.iter().any(|layer| {
                layer
                    .layer_name_as_c_str()
                    .map(|name| name == validation_layer_name)
                    .unwrap_or(false)
            });

            if !has_validation {
                bail!(
                    "VK_LAYER_KHRONOS_validation is required in debug builds, \
                     but was not found in the Vulkan loader"
                );
            }

            layer_names.push(validation_layer_name.as_ptr());
            extension_names.push(ash::ext::debug_utils::NAME.as_ptr());
        }

        let mut debug_create_info = build_debug_messenger_create_info();
        let mut instance_create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layer_names)
            .enabled_extension_names(&extension_names);

        if enable_validation {
            instance_create_info = instance_create_info.push_next(&mut debug_create_info);
        }

        // SAFETY: All pointers in `instance_create_info` outlive `create_instance`.
        let instance = unsafe { entry.create_instance(&instance_create_info, None) }
            .context("failed to create Vulkan 1.3 instance")?;

        let (debug_utils_loader, debug_messenger) = if enable_validation {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let info = build_debug_messenger_create_info();
            // SAFETY: `instance` is valid and `VK_EXT_debug_utils` was enabled on it.
            let messenger = unsafe { loader.create_debug_utils_messenger(&info, None) }
                .context("failed to create Vulkan debug utils messenger")?;
            (Some(loader), Some(messenger))
        } else {
            (None, None)
        };

        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
        // SAFETY: `display_handle` and `window_handle` belong to a live `winit::window::Window`
        // that outlives the Swapchain and Surface teardown.
        let surface = unsafe {
            ash_window::create_surface(&entry, &instance, display_handle, window_handle, None)
        }
        .context("failed to create Win32 VkSurfaceKHR")?;

        let (physical_device, queue_family_index, device_name, ray_tracing_supported) =
            Self::pick_physical_device(&instance, &surface_loader, surface)?;
        log::info!(
            "Selected GPU: {device_name} (queue family index = {queue_family_index}, hardware RT = {ray_tracing_supported})"
        );

        let queue_priorities = [1.0_f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&queue_priorities);

        let mut device_extensions = vec![ash::khr::swapchain::NAME.as_ptr()];
        if ray_tracing_supported {
            device_extensions.push(ash::khr::acceleration_structure::NAME.as_ptr());
            device_extensions.push(ash::khr::deferred_host_operations::NAME.as_ptr());
            device_extensions.push(ash::khr::ray_query::NAME.as_ptr());
        }

        let features_10 = vk::PhysicalDeviceFeatures::default().sampler_anisotropy(true);
        let mut features_12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .scalar_block_layout(true)
            .descriptor_indexing(true)
            .shader_sampled_image_array_non_uniform_indexing(true)
            .descriptor_binding_partially_bound(true)
            .descriptor_binding_sampled_image_update_after_bind(true)
            .runtime_descriptor_array(true);
        let mut features_13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let mut features_accel =
            vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
        let mut features_ray_query =
            vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);

        let mut device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_info))
            .enabled_extension_names(&device_extensions)
            .enabled_features(&features_10)
            .push_next(&mut features_12)
            .push_next(&mut features_13);

        if ray_tracing_supported {
            device_create_info = device_create_info
                .push_next(&mut features_accel)
                .push_next(&mut features_ray_query);
        }

        // SAFETY: `physical_device` was verified to support Vulkan 1.3, swapchain, BDA,
        // Dynamic Rendering, Synchronization2, and (if enabled) hardware Ray Query / AS.
        let device = unsafe { instance.create_device(physical_device, &device_create_info, None) }
            .context("failed to create Vulkan 1.3 logical device")?;

        let accel_struct_loader = if ray_tracing_supported {
            Some(ash::khr::acceleration_structure::Device::new(
                &instance, &device,
            ))
        } else {
            None
        };

        // SAFETY: Queue index 0 of `queue_family_index` was requested in `device_create_info`.
        let graphics_queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        Ok(Self {
            device,
            graphics_queue,
            physical_device,
            queue_family_index,
            device_name,
            ray_tracing_supported,
            accel_struct_loader,
            surface_loader,
            surface,
            debug_utils_loader,
            debug_messenger,
            instance,
            _entry: entry,
        })
    }

    fn pick_physical_device(
        instance: &ash::Instance,
        surface_loader: &ash::khr::surface::Instance,
        surface: vk::SurfaceKHR,
    ) -> Result<(vk::PhysicalDevice, u32, String, bool)> {
        // SAFETY: `instance` is a valid Vulkan instance.
        let devices = unsafe { instance.enumerate_physical_devices() }
            .context("failed to enumerate physical devices")?;

        if devices.is_empty() {
            bail!("no Vulkan-capable GPUs detected");
        }

        let mut best_candidate: Option<(u32, vk::PhysicalDevice, u32, String, bool)> = None;

        for pdevice in devices {
            // SAFETY: `pdevice` was returned by `enumerate_physical_devices`.
            let props = unsafe { instance.get_physical_device_properties(pdevice) };
            let name = props
                .device_name_as_c_str()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|_| String::from("<unknown GPU>"));

            if props.api_version < vk::API_VERSION_1_3 {
                log::debug!("Skipping '{name}': Vulkan API < 1.3");
                continue;
            }

            // Check required device extensions (`VK_KHR_swapchain`) and optional hardware RT extensions.
            // SAFETY: `pdevice` is valid.
            let extensions = unsafe { instance.enumerate_device_extension_properties(pdevice) }
                .unwrap_or_default();
            let has_ext = |target: &CStr| -> bool {
                extensions.iter().any(|ext| {
                    ext.extension_name_as_c_str()
                        .map(|ext_name| ext_name == target)
                        .unwrap_or(false)
                })
            };
            if !has_ext(ash::khr::swapchain::NAME) {
                continue;
            }

            let has_rt_exts = has_ext(ash::khr::acceleration_structure::NAME)
                && has_ext(ash::khr::deferred_host_operations::NAME)
                && has_ext(ash::khr::ray_query::NAME);

            // Check required Vulkan 1.2 + 1.3 core features (+ optional RT features).
            let mut features_12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut features_13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut features_accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
            let mut features_ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
            let mut features2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut features_12)
                .push_next(&mut features_13)
                .push_next(&mut features_accel)
                .push_next(&mut features_ray_query);
            // SAFETY: `pdevice` supports >= Vulkan 1.3 (`vkGetPhysicalDeviceFeatures2` is core).
            unsafe { instance.get_physical_device_features2(pdevice, &mut features2) };

            if features2.features.sampler_anisotropy != vk::TRUE
                || features_12.buffer_device_address != vk::TRUE
                || features_12.scalar_block_layout != vk::TRUE
                || features_12.descriptor_indexing != vk::TRUE
                || features_12.shader_sampled_image_array_non_uniform_indexing != vk::TRUE
                || features_12.descriptor_binding_partially_bound != vk::TRUE
                || features_12.descriptor_binding_sampled_image_update_after_bind != vk::TRUE
                || features_12.runtime_descriptor_array != vk::TRUE
                || features_13.dynamic_rendering != vk::TRUE
                || features_13.synchronization2 != vk::TRUE
            {
                log::debug!(
                    "Skipping '{name}': missing required Vulkan 1.3 or Bindless Descriptor Indexing features"
                );
                continue;
            }

            let rt_supported = has_rt_exts
                && features_accel.acceleration_structure == vk::TRUE
                && features_ray_query.ray_query == vk::TRUE;

            // Find a queue family supporting both Graphics and Win32 Surface Presentation.
            // SAFETY: `pdevice` is valid.
            let queue_families =
                unsafe { instance.get_physical_device_queue_family_properties(pdevice) };
            let mut graphics_present_q = None;
            for (idx, qf) in queue_families.iter().enumerate() {
                let q_idx = idx as u32;
                if !qf
                    .queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                {
                    continue;
                }
                // SAFETY: `pdevice`, `q_idx`, and `surface` are valid.
                let supports_present = unsafe {
                    surface_loader.get_physical_device_surface_support(pdevice, q_idx, surface)
                }
                .unwrap_or(false);
                if supports_present {
                    graphics_present_q = Some(q_idx);
                    break;
                }
            }

            let Some(q_idx) = graphics_present_q else {
                continue;
            };

            let score = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 10_000,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 1_000,
                _ => 100,
            } + if rt_supported { 500 } else { 0 };

            if best_candidate
                .as_ref()
                .map(|(best_score, _, _, _, _)| score > *best_score)
                .unwrap_or(true)
            {
                best_candidate = Some((score, pdevice, q_idx, name, rt_supported));
            }
        }

        best_candidate
            .map(|(_, pdevice, q_idx, name, rt)| (pdevice, q_idx, name, rt))
            .ok_or_else(|| {
                anyhow!(
                    "no suitable Vulkan 1.3 GPU found supporting Dynamic Rendering, \
                     Synchronization2, Buffer Device Address, and Surface presentation"
                )
            })
    }

    /// Destroys logical device, surface, debug messenger, and instance in strict reverse order.
    ///
    /// # Safety
    /// Caller must ensure `device_wait_idle()` has completed and all child resources (swapchain,
    /// command pools, semaphores, fences, and `gpu-allocator` allocations/allocator) have already
    /// been destroyed. Must be called at most once.
    pub unsafe fn destroy(&mut self) {
        // SAFETY: All child device objects and `gpu-allocator` have been destroyed by caller.
        unsafe {
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            if let (Some(loader), Some(messenger)) =
                (&self.debug_utils_loader, self.debug_messenger.take())
            {
                loader.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}
