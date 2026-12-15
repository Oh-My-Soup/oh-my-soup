//! One compute queue, one reusable command buffer and one descriptor set per
//! decoder. Submissions are synchronous: the CPU only touches the coherent IO
//! mapping between them.

use std::{fmt, ops::Range, ptr, slice};

use anyhow::{Context, Result, ensure};
use ash::vk::{
	self, AccessFlags as Access, BufferUsageFlags as Usage, MemoryPropertyFlags as Memory,
	PipelineStageFlags as Stage,
};

use super::CHUNK;

#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum Kernel {
	Embed,
	Norm,
	Project,
	Rotate,
	Attend,
	Activate,
	LogProbs,
}

pub(super) struct Pass {
	pub kernel: Kernel,
	pub groups: [u32; 3],
	pub params: [u32; 16],
}

const WEIGHTS: usize = 0;
const SCRATCH: usize = 1;
const KV: usize = 2;
const IO: usize = 3;
const PUSH_BYTES: usize = size_of::<[u32; 16]>();

// Give Vulkan aligned native words without decoding or allocating at model
// load.
const SPV: &[u8] = include_bytes!("decoder.spv");
static CODE: [u32; SPV.len() / 4] = {
	let (chunks, tail) = SPV.as_chunks::<4>();
	assert!(tail.is_empty());
	let mut words = [0; SPV.len() / 4];
	let mut i = 0;
	while i < words.len() {
		words[i] = u32::from_le_bytes(chunks[i]);
		i += 1;
	}
	words
};

/// Distinguish missing hardware/loader from a broken pipeline or failed
/// allocation.
#[derive(Debug)]
pub(in super::super) struct Unavailable;

impl fmt::Display for Unavailable {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str("no compatible Vulkan 1.1 compute GPU for SmolLM2")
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
		// SAFETY: Gpu destroys the device before dropping this owner, including
		// on error.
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
		// per buffer with a compatible type and aligned offset zero. Gpu owns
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

pub(super) struct Gpu {
	_vulkan:         Vulkan,
	device:          ash::Device,
	queue:           vk::Queue,
	max_groups:      [u32; 3],
	buffers:         [Buffer; 4],
	direct_weights:  bool,
	io:              *mut u32,
	/// Contiguous KV destination in words, staged in IO after the token ids.
	restores:        Range<usize>,
	/// Last valid snapshot in IO, from a restore or a completed download.
	snapshot:        Range<usize>,
	command_pool:    vk::CommandPool,
	cmd:             vk::CommandBuffer,
	fence:           vk::Fence,
	pending:         bool,
	descriptor_pool: vk::DescriptorPool,
	set_layout:      vk::DescriptorSetLayout,
	set:             vk::DescriptorSet,
	layout:          vk::PipelineLayout,
	pipelines:       Vec<vk::Pipeline>,
}

// SAFETY: Vulkan has no thread affinity. The mapping never escapes this
// decoder. Only an idle, initialized snapshot can be read via &self, and
// writing the mapping or submitting work requires exclusive access.
unsafe impl Send for Gpu {}

impl Gpu {
	pub(super) fn new(
		weight_words: usize,
		scratch_words: usize,
		kv_words: usize,
		io_words: usize,
	) -> Result<Self> {
		let sizes = [weight_words, scratch_words, kv_words, io_words];
		ensure!(
			sizes.iter().all(|&n| n > 0 && n <= u32::MAX as usize / 4),
			"invalid Vulkan buffer size"
		);
		ensure!(io_words <= isize::MAX as usize / 4, "Vulkan IO mapping too large");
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
			_vulkan: vulkan,
			device,
			queue,
			max_groups: adapter.max_groups,
			buffers: Default::default(),
			direct_weights: false,
			io: ptr::null_mut(),
			restores: 0..0,
			snapshot: 0..0,
			command_pool: vk::CommandPool::null(),
			cmd: vk::CommandBuffer::null(),
			fence: vk::Fence::null(),
			pending: false,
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
				WEIGHTS => (Usage::TRANSFER_DST, Memory::DEVICE_LOCAL),
				SCRATCH => (Usage::empty(), Memory::DEVICE_LOCAL),
				KV => (transfer, Memory::DEVICE_LOCAL),
				_ => (transfer, host),
			};
			let flags = gpu.buffers[i]
				.allocate(&gpu.device, &props, adapter.max_alloc, words, usage, memory)
				.with_context(|| format!("allocating Vulkan binding {i} ({} bytes)", bytes(words)))?;
			if i == WEIGHTS {
				gpu.direct_weights = flags.contains(host);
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
			gpu.command_pool = gpu.device.create_command_pool(&pool, None)?;
			let alloc = vk::CommandBufferAllocateInfo::default()
				.command_pool(gpu.command_pool)
				.command_buffer_count(1);
			gpu.cmd = gpu.device.allocate_command_buffers(&alloc)?[0];
			gpu.fence = gpu
				.device
				.create_fence(&vk::FenceCreateInfo::default(), None)?;
		}
		gpu.create_pipelines()?;
		Ok(gpu)
	}

	pub(super) fn upload_weights(&mut self, weights: &[u32]) -> Result<()> {
		self.truncate(0);
		ensure!(weights.len() == self.buffers[WEIGHTS].words, "Vulkan weight size mismatch");
		if self.direct_weights {
			ensure!(!self.pending, "previous Vulkan submission did not complete");
			let memory = self.buffers[WEIGHTS].memory;
			// SAFETY: this coherent allocation is host-visible, exclusively owned,
			// sized for weights and not yet in use. Submission publishes host
			// writes.
			unsafe {
				let dst = self.device.map_memory(
					memory,
					0,
					bytes(weights.len()),
					vk::MemoryMapFlags::empty(),
				)?;
				ptr::copy_nonoverlapping(weights.as_ptr(), dst.cast(), weights.len());
				self.device.unmap_memory(memory);
			}
		} else {
			// Reuse the IO mapping to stage the model once, without a second
			// model-sized allocation.
			let io_words = self.buffers[IO].words;
			for (i, chunk) in weights.chunks(io_words).enumerate() {
				self.begin()?;
				// SAFETY: the idle mapping fits a chunk, and weights have exactly
				// the checked destination length.
				unsafe { ptr::copy_nonoverlapping(chunk.as_ptr(), self.io, chunk.len()) };
				self.record_upload(WEIGHTS, 0, i * io_words, chunk.len());
				self.submit()?;
			}
		}
		Ok(())
	}

	fn create_pipelines(&mut self) -> Result<()> {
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
		// ranges fit the device limits. Layout, push range and entry points match
		// decoder.slang.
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
			let module = device
				.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&CODE), None)?;
			let names =
				[c"embed", c"norm", c"project", c"rotate", c"attend", c"activate", c"logprobs"];
			let infos = names.map(|name| {
				let stage = vk::PipelineShaderStageCreateInfo::default()
					.stage(compute)
					.module(module)
					.name(name);
				vk::ComputePipelineCreateInfo::default()
					.stage(stage)
					.layout(self.layout)
			});
			let result = device.create_compute_pipelines(vk::PipelineCache::null(), &infos, None);
			device.destroy_shader_module(module, None);
			match result {
				Ok(pipelines) => self.pipelines = pipelines,
				Err((partial, err)) => {
					self.pipelines = partial;
					return Err(err).context("creating SmolLM2 compute pipelines");
				},
			}
		}
		Ok(())
	}

	fn begin(&mut self) -> Result<()> {
		ensure!(!self.pending, "previous Vulkan submission did not complete");
		let info =
			vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
		// SAFETY: the pool permits implicit reset and the previous fence has
		// signaled.
		unsafe { self.device.begin_command_buffer(self.cmd, &info)? };
		Ok(())
	}

	fn submit(&mut self) -> Result<()> {
		let cmds = [self.cmd];
		let submits = [vk::SubmitInfo::default().command_buffers(&cmds)];
		// SAFETY: recording is complete, queue/fence access is exclusive.
		// Submission makes prior coherent host writes available to the device. A
		// failed wait leaves pending set, preventing command-buffer and mapping
		// reuse.
		unsafe {
			self.device.end_command_buffer(self.cmd)?;
			self.device.reset_fences(&[self.fence])?;
			self.device.queue_submit(self.queue, &submits, self.fence)?;
			self.pending = true;
			self.device.wait_for_fences(&[self.fence], true, u64::MAX)?;
			self.pending = false;
		}
		Ok(())
	}

	// The source scope includes earlier submissions on this queue (notably KV
	// restores). The execution dependency also orders reads before overwrites.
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

	// Callers have checked the staging and destination ranges.
	fn record_upload(&self, binding: usize, src: usize, dst: usize, len: usize) {
		let region = vk::BufferCopy::default()
			.src_offset(bytes(src))
			.dst_offset(bytes(dst))
			.size(bytes(len));
		self.barrier(Stage::TRANSFER, Access::TRANSFER_READ | Access::TRANSFER_WRITE);
		// SAFETY: both ranges were checked; source and destination are distinct,
		// idle allocations. Only the weights and KV bindings are upload targets.
		unsafe {
			self.device.cmd_copy_buffer(
				self.cmd,
				self.buffers[IO].handle,
				self.buffers[binding].handle,
				&[region],
			);
		}
	}

	fn record_restores(&mut self) {
		let range = std::mem::take(&mut self.restores);
		if !range.is_empty() {
			self.record_upload(KV, CHUNK, range.start, range.len());
		}
	}

	pub(super) fn truncate(&mut self, words: usize) {
		self.snapshot = 0..0;
		self.restores.end = self.restores.end.min(words).max(self.restores.start);
	}

	pub(super) fn restore(&mut self, offset: usize, row: &[f32]) -> Result<()> {
		ensure!(!self.pending, "previous Vulkan submission did not complete");
		let capacity = self.buffers[KV].words;
		ensure!(offset <= capacity && row.len() <= capacity - offset, "Vulkan upload out of bounds");
		let staging = self.buffers[IO].words.saturating_sub(CHUNK);
		ensure!(row.len() <= staging, "Vulkan upload exceeds staging buffer");
		self.truncate(offset);
		// A long replay can exceed the IO allocation. Flush only a full run;
		// the final run travels with the next compute dispatch.
		if !self.restores.is_empty()
			&& (self.restores.end != offset || self.restores.len() > staging - row.len())
		{
			self.begin()?;
			self.record_restores();
			self.submit()?;
		}
		if self.restores.is_empty() {
			self.restores = offset..offset;
		}
		let start = CHUNK + self.restores.len();
		// SAFETY: the idle coherent mapping fits this additional row after
		// the reserved ids and any earlier staged rows. f32 and u32 have the
		// same alignment and size.
		unsafe { ptr::copy_nonoverlapping(row.as_ptr(), self.io.add(start).cast(), row.len()) };
		self.restores.end += row.len();
		self.snapshot = start..start + row.len();
		Ok(())
	}

	pub(super) fn last_kv(&self) -> Result<Box<[f32]>> {
		ensure!(!self.pending && !self.snapshot.is_empty(), "no KV snapshot since the last cut");
		// SAFETY: only a staged row or a fenced transfer publishes this
		// checked range. A new write invalidates it before touching IO.
		let row = unsafe {
			slice::from_raw_parts(self.io.add(self.snapshot.start).cast::<f32>(), self.snapshot.len())
		};
		Ok(row.into())
	}

	pub(super) fn run(
		&mut self,
		ids: &[u32],
		passes: &[Pass],
		output: &mut [f32],
		snapshot: Range<usize>,
	) -> Result<()> {
		let io_words = self.buffers[IO].words;
		let kv_words = self.buffers[KV].words;
		ensure!(
			ids.len() <= CHUNK
				&& ids.len() <= io_words
				&& output.len() <= io_words
				&& snapshot.len() <= io_words - output.len(),
			"Vulkan IO out of bounds"
		);
		ensure!(snapshot.is_empty() || snapshot.end <= kv_words, "Vulkan KV snapshot out of bounds");
		ensure!(!passes.is_empty(), "empty Vulkan dispatch");
		self.snapshot = 0..0;
		self.begin()?;
		// Transfer reads staged IO before the first compute barrier permits
		// shaders to read restored KV and reuse IO for logits.
		self.record_restores();
		let compute = vk::PipelineBindPoint::COMPUTE;
		// SAFETY: the idle mapping fits the input. The decoder emits passes
		// against the same fixed buffer plan used at allocation; params are
		// padding-free u32 words, and group counts are checked before recording
		// each dispatch.
		unsafe {
			ptr::copy_nonoverlapping(ids.as_ptr(), self.io, ids.len());
			self
				.device
				.cmd_bind_descriptor_sets(self.cmd, compute, self.layout, 0, &[self.set], &[]);
			for pass in passes {
				let [x, y, z] = pass.groups;
				let [mx, my, mz] = self.max_groups;
				if x == 0 || y == 0 || z == 0 || x > mx || y > my || z > mz {
					// Discard this recording without leaving the buffer in the
					// recording state: the next begin can reset an executable or
					// invalid buffer.
					self.device.end_command_buffer(self.cmd)?;
					anyhow::bail!("invalid Vulkan dispatch size {x} × {y} × {z}");
				}
				self.barrier(Stage::COMPUTE_SHADER, Access::SHADER_READ | Access::SHADER_WRITE);
				self
					.device
					.cmd_bind_pipeline(self.cmd, compute, self.pipelines[pass.kernel as usize]);
				let params = slice::from_raw_parts(pass.params.as_ptr().cast(), PUSH_BYTES);
				self.device.cmd_push_constants(
					self.cmd,
					self.layout,
					vk::ShaderStageFlags::COMPUTE,
					0,
					params,
				);
				self.device.cmd_dispatch(self.cmd, x, y, z);
			}
			if !snapshot.is_empty() {
				// Includes embed's IO reads even when no logits were requested and
				// the snapshot overwrites ids starting at word zero.
				self.barrier(Stage::TRANSFER, Access::TRANSFER_READ | Access::TRANSFER_WRITE);
				let region = vk::BufferCopy::default()
					.src_offset(bytes(snapshot.start))
					.dst_offset(bytes(output.len()))
					.size(bytes(snapshot.len()));
				self.device.cmd_copy_buffer(
					self.cmd,
					self.buffers[KV].handle,
					self.buffers[IO].handle,
					&[region],
				);
			}
		}
		if !output.is_empty() || !snapshot.is_empty() {
			self.barrier(Stage::HOST, Access::HOST_READ);
		}
		self.submit()?;
		self.snapshot = output.len()..output.len() + snapshot.len();
		// SAFETY: output fits the coherent mapping; the host barrier and
		// fence cover shader and transfer writes. All bit patterns are valid f32.
		unsafe {
			ptr::copy_nonoverlapping(self.io.cast(), output.as_mut_ptr(), output.len());
		}
		Ok(())
	}
}

impl Drop for Gpu {
	fn drop(&mut self) {
		// SAFETY: only this owner submits to the device. A failed wait is the
		// only way to reach drop with work pending. Vulkan permits null
		// destruction for partially initialized resources; pools own their
		// command buffer and set.
		unsafe {
			let device = &self.device;
			if self.pending {
				let _ = device.device_wait_idle();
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
