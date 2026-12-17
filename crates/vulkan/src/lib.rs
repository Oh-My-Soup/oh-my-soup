//! Synchronous Vulkan 1.1 compute for the bundled Slang programs. One queue,
//! command buffer, descriptor set and coherent host mapping per instance.

#![cfg(any(target_os = "windows", target_os = "linux"))]

use std::{ffi::CStr, fmt, ptr, slice};

use anyhow::{Context, Result, ensure};
use ash::vk::{
	self, AccessFlags as Access, BufferUsageFlags as Usage, MemoryPropertyFlags as Memory,
	PipelineStageFlags as Stage,
};

mod resident;

pub use resident::Resident;

const INPUT: usize = 0;
const STORAGE: usize = 2;
const IO: usize = 3;
const PUSH_BYTES: usize = size_of::<[u32; 16]>();

/// Give Vulkan aligned native words without allocating at program load.
pub const fn spirv<const N: usize>(bytes: &[u8]) -> [u32; N] {
	let (chunks, tail) = bytes.as_chunks::<4>();
	assert!(tail.is_empty() && chunks.len() == N);
	let mut words = [0; N];
	let mut i = 0;
	while i < N {
		words[i] = u32::from_le_bytes(chunks[i]);
		i += 1;
	}
	words
}

/// Distinguish absent hardware or loader from a broken pipeline or allocation.
#[derive(Debug)]
pub struct Unavailable;

impl fmt::Display for Unavailable {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str("no compatible Vulkan 1.1 compute GPU")
	}
}

impl std::error::Error for Unavailable {}

fn load_entry() -> Result<ash::Entry> {
	#[cfg(target_os = "windows")]
	let loader = {
		use std::{ffi::OsString, os::windows::ffi::OsStringExt, path::PathBuf};

		#[link(name = "kernel32")]
		unsafe extern "system" {
			fn GetSystemDirectoryW(buffer: *mut u16, size: u32) -> u32;
		}
		// Never search the caller's working directory or PATH for vulkan-1.dll.
		let mut buf = [0; 260];
		// SAFETY: buf is writable for the supplied number of wide characters.
		let n = unsafe { GetSystemDirectoryW(buf.as_mut_ptr(), buf.len() as u32) } as usize;
		ensure!(n != 0 && n < buf.len(), "could not locate the Windows system directory");
		PathBuf::from(OsString::from_wide(&buf[..n])).join("vulkan-1.dll")
	};
	#[cfg(target_os = "linux")]
	let loader = "libvulkan.so.1";

	// SAFETY: load the platform Vulkan loader; Vulkan retains it past all Vulkan
	// calls.
	match unsafe { ash::Entry::load_from(loader) } {
		Ok(entry) => Ok(entry),
		Err(err @ ash::LoadingError::LibraryLoadFailure(_)) => Err(err).context(Unavailable),
		Err(err) => Err(err.into()),
	}
}

struct Vulkan {
	_entry:   ash::Entry,
	instance: ash::Instance,
}

struct Adapter {
	physical:   vk::PhysicalDevice,
	family:     u32,
	max_groups: [u32; 3],
	max_alloc:  u64,
}

impl Vulkan {
	fn new() -> Result<Self> {
		let entry = load_entry()?;
		let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
		let info = vk::InstanceCreateInfo::default().application_info(&app);
		// SAFETY: the entry stays live, and info borrows app only during instance
		// creation.
		let instance = unsafe {
			ensure!(entry.try_enumerate_instance_version()? >= Some(vk::API_VERSION_1_1), Unavailable);
			match entry.create_instance(&info, None) {
				Err(err @ vk::Result::ERROR_INCOMPATIBLE_DRIVER) => {
					return Err(err).context(Unavailable);
				},
				result => result?,
			}
		};
		Ok(Self { _entry: entry, instance })
	}

	fn select(&self, largest: u64) -> Result<Adapter> {
		let mut integrated = None;
		// SAFETY: all handles come from this live instance, and the properties
		// chain is only queried on Vulkan 1.1 devices. No optional device
		// features are needed.
		unsafe {
			for physical in self.instance.enumerate_physical_devices()? {
				let props = self.instance.get_physical_device_properties(physical);
				let discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
				if (!discrete && props.device_type != vk::PhysicalDeviceType::INTEGRATED_GPU)
					|| props.api_version < vk::API_VERSION_1_1
					|| largest > u64::from(props.limits.max_storage_buffer_range)
				{
					continue;
				}
				// Vulkan 1.1 guarantees 128 lanes in X, 16 KiB shared, four storage
				// bindings and 128 push bytes. Allocation and dispatch limits vary.
				let mut limits = vk::PhysicalDeviceMaintenance3Properties::default();
				self.instance.get_physical_device_properties2(
					physical,
					&mut vk::PhysicalDeviceProperties2::default().push_next(&mut limits),
				);
				if largest > limits.max_memory_allocation_size {
					continue;
				}
				let families = self
					.instance
					.get_physical_device_queue_family_properties(physical);
				let Some(family) = families
					.iter()
					.position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
				else {
					continue;
				};
				let adapter = Adapter {
					physical,
					family: family as u32,
					max_groups: props.limits.max_compute_work_group_count,
					max_alloc: limits.max_memory_allocation_size,
				};
				if discrete {
					return Ok(adapter);
				}
				integrated = Some(adapter);
			}
		}
		integrated.context(Unavailable)
	}
}

impl Drop for Vulkan {
	fn drop(&mut self) {
		// SAFETY: Compute destroys the device before dropping this owner,
		// including on error.
		unsafe { self.instance.destroy_instance(None) };
	}
}

#[derive(Default)]
struct Buffer {
	handle: vk::Buffer,
	memory: vk::DeviceMemory,
	words:  usize,
}

const fn bytes(words: usize) -> u64 {
	words as u64 * 4
}

impl Buffer {
	fn allocate(
		&mut self,
		device: &ash::Device,
		props: &vk::PhysicalDeviceMemoryProperties,
		max_alloc: u64,
		words: usize,
		usage: Usage,
		required: Memory,
	) -> Result<Memory> {
		self.words = words;
		let info = vk::BufferCreateInfo::default()
			.size(bytes(words))
			.usage(Usage::STORAGE_BUFFER | usage);
		// SAFETY: sizes are checked at selection. Use one dedicated allocation
		// per buffer with a compatible type and aligned offset zero. Compute owns
		// each handle as soon as it is created, including when a subsequent call
		// fails.
		unsafe {
			self.handle = device.create_buffer(&info, None)?;
			let req = device.get_buffer_memory_requirements(self.handle);
			ensure!(req.size <= max_alloc, Unavailable);
			let (index, ty) = props
				.memory_types_as_slice()
				.iter()
				.enumerate()
				.filter(|(i, ty)| {
					req.memory_type_bits & (1 << i) != 0
						&& ty.property_flags.contains(required)
						&& props.memory_heaps[ty.heap_index as usize].size >= req.size
				})
				.min_by_key(|(_, ty)| {
					required.contains(Memory::HOST_VISIBLE)
						&& !ty.property_flags.contains(Memory::HOST_CACHED)
				})
				.context(Unavailable)?;
			let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(self.handle);
			let alloc = vk::MemoryAllocateInfo::default()
				.push_next(&mut dedicated)
				.allocation_size(req.size)
				.memory_type_index(index as u32);
			self.memory = device.allocate_memory(&alloc, None)?;
			device.bind_buffer_memory(self.handle, self.memory, 0)?;
			Ok(ty.property_flags)
		}
	}
}

#[derive(PartialEq, Eq)]
enum State {
	Idle,
	Recording,
	Pending,
}

/// Bindings 0–2 are device local; 3 is mapped coherent IO. All accept
/// transfers, and 2 and 3 can also be transfer sources. Sizes and offsets
/// throughout the API are in 32-bit words.
pub struct Compute {
	vulkan:          Option<Vulkan>,
	device:          ash::Device,
	queue:           vk::Queue,
	max_groups:      [u32; 3],
	buffers:         [Buffer; 4],
	direct_input:    bool,
	io:              *mut u32,
	command_pool:    vk::CommandPool,
	cmd:             vk::CommandBuffer,
	fence:           vk::Fence,
	state:           State,
	descriptor_pool: vk::DescriptorPool,
	set_layout:      vk::DescriptorSetLayout,
	set:             vk::DescriptorSet,
	layout:          vk::PipelineLayout,
	pipelines:       Vec<vk::Pipeline>,
}

// SAFETY: Vulkan has no thread affinity. Mapping borrows are bound to this
// owner, and writing the mapping or submitting work requires exclusive access.
unsafe impl Send for Compute {}

impl Compute {
	/// Create pipelines in `names` order. The program and names are needed only
	/// during construction.
	///
	/// # Safety
	/// `code` must be valid Vulkan 1.1 SPIR-V requiring no optional features.
	/// Each name must identify a compute entry point compatible with the four
	/// storage buffers in set 0, the 64-byte push range and the device limits.
	pub unsafe fn new(sizes: [usize; 4], code: &[u32], names: &[&CStr]) -> Result<Self> {
		ensure!(
			sizes.iter().all(|&n| n > 0 && n <= u32::MAX as usize / 4),
			"invalid Vulkan buffer size"
		);
		let io_words = sizes[IO];
		ensure!(io_words <= isize::MAX as usize / 4, "Vulkan IO mapping too large");
		ensure!(!names.is_empty() && u32::try_from(names.len()).is_ok(), "invalid pipeline count");
		let vulkan = Vulkan::new()?;
		let adapter = vulkan.select(bytes(*sizes.iter().max().unwrap()))?;
		let queues = [vk::DeviceQueueCreateInfo::default()
			.queue_family_index(adapter.family)
			.queue_priorities(&[1.0])];
		let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
		// SAFETY: the adapter and compute family belong to this instance. One
		// queue is requested and the owner is installed before any further
		// fallible calls.
		let (props, device, queue) = unsafe {
			let props = vulkan
				.instance
				.get_physical_device_memory_properties(adapter.physical);
			let device = vulkan
				.instance
				.create_device(adapter.physical, &info, None)?;
			let queue = device.get_device_queue(adapter.family, 0);
			(props, device, queue)
		};
		let mut gpu = Self {
			vulkan: Some(vulkan),
			device,
			queue,
			max_groups: adapter.max_groups,
			buffers: Default::default(),
			direct_input: false,
			io: ptr::null_mut(),
			command_pool: vk::CommandPool::null(),
			cmd: vk::CommandBuffer::null(),
			fence: vk::Fence::null(),
			state: State::Idle,
			descriptor_pool: vk::DescriptorPool::null(),
			set_layout: vk::DescriptorSetLayout::null(),
			set: vk::DescriptorSet::null(),
			layout: vk::PipelineLayout::null(),
			pipelines: Vec::new(),
		};
		let host = Memory::HOST_VISIBLE | Memory::HOST_COHERENT;
		let transfer = Usage::TRANSFER_SRC | Usage::TRANSFER_DST;
		for (i, words) in sizes.into_iter().enumerate() {
			let (usage, memory) = match i {
				IO => (transfer, host),
				STORAGE => (transfer, Memory::DEVICE_LOCAL),
				_ => (Usage::TRANSFER_DST, Memory::DEVICE_LOCAL),
			};
			let flags = gpu.buffers[i]
				.allocate(&gpu.device, &props, adapter.max_alloc, words, usage, memory)
				.with_context(|| format!("allocating Vulkan binding {i} ({} bytes)", bytes(words)))?;
			if i == INPUT {
				gpu.direct_input = flags.contains(host);
			}
		}
		let pool = vk::CommandPoolCreateInfo::default()
			.queue_family_index(adapter.family)
			.flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
		// SAFETY: map the dedicated coherent IO allocation once. The command pool
		// and its single primary command buffer are private to this compute
		// queue.
		unsafe {
			gpu.io = gpu
				.device
				.map_memory(gpu.buffers[IO].memory, 0, bytes(io_words), vk::MemoryMapFlags::empty())?
				.cast();
			// No Rust slice may refer to uninitialized mapped memory.
			gpu.io.write_bytes(0, io_words);
			gpu.command_pool = gpu.device.create_command_pool(&pool, None)?;
			let alloc = vk::CommandBufferAllocateInfo::default()
				.command_pool(gpu.command_pool)
				.command_buffer_count(1);
			gpu.cmd = gpu.device.allocate_command_buffers(&alloc)?[0];
			gpu.fence = gpu
				.device
				.create_fence(&vk::FenceCreateInfo::default(), None)?;
		}
		gpu.create_pipelines(code, names)?;
		Ok(gpu)
	}

	fn create_pipelines(&mut self, code: &[u32], names: &[&CStr]) -> Result<()> {
		let storage = vk::DescriptorType::STORAGE_BUFFER;
		let compute = vk::ShaderStageFlags::COMPUTE;
		let indices = [0, 1, 2, 3];
		let bindings = indices.map(|i| {
			vk::DescriptorSetLayoutBinding::default()
				.binding(i)
				.descriptor_type(storage)
				.descriptor_count(1)
				.stage_flags(compute)
		});
		let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
		let sizes = [vk::DescriptorPoolSize { ty: storage, descriptor_count: 4 }];
		let pool_info = vk::DescriptorPoolCreateInfo::default()
			.max_sets(1)
			.pool_sizes(&sizes);
		let push = [vk::PushConstantRange::default()
			.stage_flags(compute)
			.size(PUSH_BYTES as u32)];
		// SAFETY: the four bound, dedicated buffers live with the set; their
		// ranges fit the device limits. The constructor requires matching SPIR-V.
		unsafe {
			let device = &self.device;
			self.set_layout = device.create_descriptor_set_layout(&set_info, None)?;
			self.descriptor_pool = device.create_descriptor_pool(&pool_info, None)?;
			let layouts = [self.set_layout];
			let alloc = vk::DescriptorSetAllocateInfo::default()
				.descriptor_pool(self.descriptor_pool)
				.set_layouts(&layouts);
			self.set = device.allocate_descriptor_sets(&alloc)?[0];
			let buffers = indices.map(|i| {
				vk::DescriptorBufferInfo::default()
					.buffer(self.buffers[i as usize].handle)
					.range(vk::WHOLE_SIZE)
			});
			let writes = indices.map(|i| {
				vk::WriteDescriptorSet::default()
					.dst_set(self.set)
					.dst_binding(i)
					.descriptor_type(storage)
					.buffer_info(slice::from_ref(&buffers[i as usize]))
			});
			device.update_descriptor_sets(&writes, &[]);
			let layout = vk::PipelineLayoutCreateInfo::default()
				.set_layouts(&layouts)
				.push_constant_ranges(&push);
			self.layout = device.create_pipeline_layout(&layout, None)?;
			let module =
				device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)?;
			let infos: Vec<_> = names
				.iter()
				.map(|name| {
					let stage = vk::PipelineShaderStageCreateInfo::default()
						.stage(compute)
						.module(module)
						.name(name);
					vk::ComputePipelineCreateInfo::default()
						.stage(stage)
						.layout(self.layout)
				})
				.collect();
			let result = device.create_compute_pipelines(vk::PipelineCache::null(), &infos, None);
			device.destroy_shader_module(module, None);
			match result {
				Ok(pipelines) => self.pipelines = pipelines,
				Err((partial, err)) => {
					self.pipelines = partial;
					return Err(err).context("creating Vulkan compute pipelines");
				},
			}
		}
		Ok(())
	}

	/// The complete coherent mapping, or an empty slice after a failed submit
	/// whose completion cannot be established.
	pub fn io(&self) -> &[u32] {
		if self.state == State::Pending {
			return &[];
		}
		// SAFETY: initialized on creation, with no work in flight. The borrow
		// excludes submission and mutable access until the slice expires.
		unsafe { slice::from_raw_parts(self.io, self.buffers[IO].words) }
	}

	/// Exclusive access to the same idle mapping as [`Self::io`].
	pub fn io_mut(&mut self) -> &mut [u32] {
		if self.state == State::Pending {
			return &mut [];
		}
		// SAFETY: as for io(), with exclusive access to the owner.
		unsafe { slice::from_raw_parts_mut(self.io, self.buffers[IO].words) }
	}

	/// Replace binding 0 directly on coherent devices, staging through IO in
	/// bounded chunks otherwise. Overwrites any staged IO.
	pub fn upload_input(&mut self, input: &[u32]) -> Result<()> {
		ensure!(self.state == State::Idle, "Vulkan upload requires an idle queue");
		ensure!(input.len() == self.buffers[INPUT].words, "Vulkan input size mismatch");
		if self.direct_input {
			let memory = self.buffers[INPUT].memory;
			// SAFETY: this coherent allocation is host-visible, exclusively owned,
			// sized for input and idle. Submission publishes host writes.
			unsafe {
				let dst = self.device.map_memory(
					memory,
					0,
					bytes(input.len()),
					vk::MemoryMapFlags::empty(),
				)?;
				ptr::copy_nonoverlapping(input.as_ptr(), dst.cast(), input.len());
				self.device.unmap_memory(memory);
			}
		} else {
			let io_words = self.buffers[IO].words;
			for (i, chunk) in input.chunks(io_words).enumerate() {
				self.begin()?;
				self.io_mut()[..chunk.len()].copy_from_slice(chunk);
				// SAFETY: the entire source range was just staged from chunk.
				unsafe { self.copy(IO, 0, INPUT, i * io_words, chunk.len())? };
				self.submit()?;
			}
		}
		Ok(())
	}

	/// Start a submission, discarding any unfinished recording.
	pub fn begin(&mut self) -> Result<()> {
		ensure!(self.state != State::Pending, "previous Vulkan submission did not complete");
		let info =
			vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
		// SAFETY: no submission is pending. This pool permits explicit reset of
		// abandoned recordings and implicit reset of completed command buffers.
		unsafe {
			if self.state == State::Recording {
				self
					.device
					.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())?;
				self.state = State::Idle;
			}
			self.device.begin_command_buffer(self.cmd, &info)?;
			self.state = State::Recording;
			self.device.cmd_bind_descriptor_sets(
				self.cmd,
				vk::PipelineBindPoint::COMPUTE,
				self.layout,
				0,
				&[self.set],
				&[],
			);
		}
		Ok(())
	}

	/// Submit synchronously. A failed queue submission or wait permanently
	/// blocks reuse of the command buffer and mapping.
	pub fn submit(&mut self) -> Result<()> {
		ensure!(self.state == State::Recording, "no Vulkan recording to submit");
		self.barrier(Stage::HOST, Access::HOST_READ);
		let cmds = [self.cmd];
		let submits = [vk::SubmitInfo::default().command_buffers(&cmds)];
		// SAFETY: queue/fence access is exclusive. End transitions to executable
		// or invalid, both resettable. Submission publishes coherent host writes.
		unsafe {
			self.state = State::Idle;
			self.device.end_command_buffer(self.cmd)?;
			self.device.reset_fences(&[self.fence])?;
			self.state = State::Pending;
			self.device.queue_submit(self.queue, &submits, self.fence)?;
			self.device.wait_for_fences(&[self.fence], true, u64::MAX)?;
			self.state = State::Idle;
		}
		Ok(())
	}

	// Include earlier submissions on this queue. The execution dependency
	// also orders reads before overwrites.
	fn barrier(&self, dst: Stage, access: Access) {
		let memory = vk::MemoryBarrier::default()
			.src_access_mask(Access::SHADER_WRITE | Access::TRANSFER_WRITE)
			.dst_access_mask(access);
		// SAFETY: called while recording, with stage/access pairs supported on
		// this queue.
		unsafe {
			self.device.cmd_pipeline_barrier(
				self.cmd,
				Stage::COMPUTE_SHADER | Stage::TRANSFER,
				dst,
				vk::DependencyFlags::empty(),
				&[memory],
				&[],
				&[],
			);
		}
	}

	/// Record a transfer between nonoverlapping ranges. Only bindings 2 and 3
	/// support transfer reads.
	///
	/// # Safety
	/// The entire source range must be initialized when the transfer executes.
	/// In particular, copying unwritten device memory into IO would expose
	/// uninitialized words through [`Self::io`].
	pub unsafe fn copy(
		&mut self,
		src: usize,
		src_offset: usize,
		dst: usize,
		dst_offset: usize,
		words: usize,
	) -> Result<()> {
		ensure!(self.state == State::Recording, "no Vulkan recording for copy");
		ensure!(
			matches!(src, STORAGE | IO) && dst < self.buffers.len(),
			"invalid Vulkan copy binding"
		);
		ensure!(
			words > 0
				&& words <= self.buffers[src].words.saturating_sub(src_offset)
				&& words <= self.buffers[dst].words.saturating_sub(dst_offset)
				&& (src != dst || src_offset.abs_diff(dst_offset) >= words),
			"invalid Vulkan copy range"
		);
		let region = vk::BufferCopy::default()
			.src_offset(bytes(src_offset))
			.dst_offset(bytes(dst_offset))
			.size(bytes(words));
		self.barrier(Stage::TRANSFER, Access::TRANSFER_READ | Access::TRANSFER_WRITE);
		// SAFETY: nonzero, disjoint, in-bounds ranges with transfer usage.
		unsafe {
			self.device.cmd_copy_buffer(
				self.cmd,
				self.buffers[src].handle,
				self.buffers[dst].handle,
				&[region],
			);
		}
		Ok(())
	}

	/// Record a zero fill of a buffer prefix.
	pub fn clear(&mut self, binding: usize, words: usize) -> Result<()> {
		ensure!(self.state == State::Recording, "no Vulkan recording for clear");
		let buffer = self
			.buffers
			.get(binding)
			.context("invalid Vulkan clear binding")?;
		ensure!(words > 0 && words <= buffer.words, "invalid Vulkan clear range");
		self.barrier(Stage::TRANSFER, Access::TRANSFER_WRITE);
		// SAFETY: all bindings permit transfer writes. Size is aligned and
		// checked.
		unsafe {
			self
				.device
				.cmd_fill_buffer(self.cmd, buffer.handle, 0, bytes(words), 0);
		}
		Ok(())
	}

	/// Record one compute pass after all preceding transfers and passes.
	///
	/// # Safety
	/// The chosen shader, group counts, push constants and buffer contents at
	/// execution must guarantee initialized, in-bounds and race-free accesses.
	pub unsafe fn dispatch(
		&mut self,
		kernel: usize,
		groups: [u32; 3],
		params: &[u32; 16],
	) -> Result<()> {
		ensure!(self.state == State::Recording, "no Vulkan recording for dispatch");
		let pipeline = *self
			.pipelines
			.get(kernel)
			.context("invalid Vulkan kernel")?;
		let [x, y, z] = groups;
		let [mx, my, mz] = self.max_groups;
		ensure!(
			x > 0 && y > 0 && z > 0 && x <= mx && y <= my && z <= mz,
			"invalid Vulkan dispatch size {x} × {y} × {z}"
		);
		self.barrier(Stage::COMPUTE_SHADER, Access::SHADER_READ | Access::SHADER_WRITE);
		// SAFETY: groups and pipeline checked above; the caller guarantees shader
		// accesses. The push constants are a padding-free array of u32 words.
		unsafe {
			self
				.device
				.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
			let params = slice::from_raw_parts(params.as_ptr().cast(), PUSH_BYTES);
			self.device.cmd_push_constants(
				self.cmd,
				self.layout,
				vk::ShaderStageFlags::COMPUTE,
				0,
				params,
			);
			self.device.cmd_dispatch(self.cmd, x, y, z);
		}
		Ok(())
	}
}

impl Drop for Compute {
	fn drop(&mut self) {
		// SAFETY: only this owner submits to the device. Wait on uncertain
		// completion before teardown. Vulkan permits null destruction for partial
		// initialization; pools own their command buffer and descriptor set.
		unsafe {
			let device = &self.device;
			if self.state == State::Pending
				&& !matches!(device.device_wait_idle(), Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST))
			{
				// Work may still be running. Leave the raw handles and mapping
				// intact and retain their parent instance and loader as well.
				std::mem::forget(self.vulkan.take());
				return;
			}
			device.destroy_fence(self.fence, None);
			device.destroy_command_pool(self.command_pool, None);
			for &pipeline in &self.pipelines {
				device.destroy_pipeline(pipeline, None);
			}
			device.destroy_pipeline_layout(self.layout, None);
			device.destroy_descriptor_pool(self.descriptor_pool, None);
			device.destroy_descriptor_set_layout(self.set_layout, None);
			if !self.io.is_null() {
				device.unmap_memory(self.buffers[IO].memory);
			}
			for buffer in &self.buffers {
				device.destroy_buffer(buffer.handle, None);
				device.free_memory(buffer.memory, None);
			}
			device.destroy_device(None);
		}
	}
}
