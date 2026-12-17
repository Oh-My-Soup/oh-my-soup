use std::{
	sync::{Condvar, Mutex, MutexGuard, PoisonError},
	thread,
	time::{Duration, Instant},
};

use anyhow::Result;

/// One independently configured GPU queue and its warmup/idle worker.
///
/// Initialization, submission and destruction are serialized by `device`;
/// settings never take that lock. When both locks are needed, take `device`
/// first and release `state` before entering the driver.
pub struct Resident<T: Send + 'static> {
	create:  fn() -> Option<T>,
	device:  Mutex<Option<T>>,
	state:   Mutex<State>,
	changed: Condvar,
}

struct State {
	enabled: bool,
	idle:    Duration,
	phase:   Phase,
}

enum Phase {
	Cold,
	// Every phase between Cold and Failed has exactly one worker. Scheduled
	// always requires a fresh device, even if a previous lease is still live.
	Scheduled,
	Creating,
	Ready(Instant),
	Retiring,
	Failed,
}

impl State {
	const fn refresh(&mut self, now: Instant) {
		if let Phase::Ready(last_used) = &mut self.phase {
			*last_used = now;
		}
	}

	fn expire_or_wait(&mut self, now: Instant) -> Option<Duration> {
		let Phase::Ready(last_used) = self.phase else {
			return None;
		};
		let remaining = self.idle.saturating_sub(now.duration_since(last_used));
		if remaining.is_zero() {
			self.phase = Phase::Retiring;
			None
		} else {
			Some(remaining)
		}
	}
}

impl<T: Send + 'static> Resident<T> {
	/// Start enabled and cold, with a 15-minute idle window. Returning `None`
	/// from `create` keeps future requests on the CPU.
	pub const fn new(create: fn() -> Option<T>) -> Self {
		Self {
			create,
			device: Mutex::new(None),
			state: Mutex::new(State {
				enabled: true,
				idle:    Duration::from_mins(15),
				phase:   Phase::Cold,
			}),
			changed: Condvar::new(),
		}
	}

	fn state(&self) -> MutexGuard<'_, State> {
		self.state.lock().unwrap_or_else(PoisonError::into_inner)
	}

	/// Recompute expiry from the last use without opening a device.
	pub fn set_idle_ms(&'static self, ms: u32) {
		self.state().idle = Duration::from_millis(u64::from(ms));
		self.changed.notify_one();
	}

	/// Disabling invalidates even a busy device. Re-enabling permits a new
	/// warmup but cannot cancel retirement of the old device.
	pub fn set_enabled(&'static self, enabled: bool) {
		let mut state = self.state();
		state.enabled = enabled;
		if !enabled && matches!(state.phase, Phase::Scheduled | Phase::Creating | Phase::Ready(_)) {
			state.phase = Phase::Retiring;
			self.changed.notify_one();
		}
	}

	fn schedule(&'static self, state: &mut State) {
		match state.phase {
			Phase::Cold => {
				state.phase = Phase::Scheduled;
				if thread::Builder::new()
					.spawn(move || self.warm_and_expire())
					.is_err()
				{
					// Without a reaper, stay on CPU rather than retry per request.
					state.phase = Phase::Failed;
				}
			},
			Phase::Retiring => state.phase = Phase::Scheduled,
			_ => {},
		}
	}

	/// Schedule initialization or extend an existing residency without
	/// waiting for the device.
	pub fn prewarm(&'static self) {
		let mut state = self.state();
		if state.enabled {
			self.schedule(&mut state);
			state.refresh(Instant::now());
		}
	}

	/// Lease the queue through readback. Automatic callers (`wait = false`)
	/// schedule a cold queue and fall back immediately if busy or not ready.
	/// `Err` permanently retires a failed queue; return `Ok(None)` instead
	/// for an input-specific miss.
	pub fn with<R>(&'static self, wait: bool, f: impl FnOnce(&mut T) -> Result<R>) -> Option<R> {
		let mut device = if wait {
			self.device.lock().ok()?
		} else {
			self.device.try_lock().ok()?
		};
		let mut state = self.state();
		if !state.enabled {
			return None;
		}
		self.schedule(&mut state);
		if wait {
			// Forced dispatch may win the lock before the scheduled worker.
			state = self.initialize(&mut device, state);
		}
		if !matches!(state.phase, Phase::Ready(_)) {
			return None;
		}
		drop(state);

		let Ok(result) = f(device.as_mut()?) else {
			// Never reuse a failed recording or a potentially in-flight mapping.
			self.state().phase = Phase::Failed;
			self.changed.notify_one();
			*device = None;
			return None;
		};
		// Activity only pushes the deadline later. No worker wakeup needed.
		self.state().refresh(Instant::now());
		Some(result)
	}

	fn initialize(
		&'static self,
		device: &mut Option<T>,
		mut state: MutexGuard<'static, State>,
	) -> MutexGuard<'static, State> {
		while matches!(state.phase, Phase::Scheduled) {
			if device.is_some() {
				// Disabled and re-requested during the previous lease.
				drop(state);
				*device = None;
				state = self.state();
				continue;
			}
			state.phase = Phase::Creating;
			drop(state);
			*device = (self.create)();
			state = self.state();
			if device.is_none() {
				state.phase = Phase::Failed;
			} else if matches!(state.phase, Phase::Creating) {
				// A concurrent disable may already have invalidated this result.
				state.phase = Phase::Ready(Instant::now());
			}
		}
		state
	}

	fn warm_and_expire(&'static self) {
		loop {
			let mut device = match self.device.lock() {
				Ok(device) => device,
				Err(poisoned) => {
					self.state().phase = Phase::Failed;
					*poisoned.into_inner() = None;
					return;
				},
			};
			let mut state = self.initialize(&mut device, self.state());
			if let Some(wait) = state.expire_or_wait(Instant::now()) {
				drop(device);
				drop(self.changed.wait_timeout(state, wait));
				continue;
			}
			if matches!(state.phase, Phase::Retiring) {
				if device.is_some() {
					drop(state);
					*device = None;
					continue;
				}
				state.phase = Phase::Cold;
			}
			return;
		}
	}
}

#[cfg(test)]
mod tests {
	use std::{
		sync::{
			OnceLock,
			atomic::{AtomicUsize, Ordering},
			mpsc::{RecvTimeoutError, Sender, TryRecvError, channel},
		},
		time::{Duration, Instant},
	};

	use super::{Phase, Resident, State};

	const DEADLINE: Duration = Duration::from_secs(5);

	#[test]
	fn recent_use_extends_residency_but_shortening_counts_elapsed_idle_time() {
		let start = Instant::now();
		let timeout = Duration::from_mins(15);
		let extension = Duration::from_mins(4);
		let mut state = State { enabled: true, idle: timeout, phase: Phase::Ready(start) };
		state.refresh(start + extension);
		assert_eq!(state.expire_or_wait(start + timeout), Some(extension));
		state.idle -= extension;
		assert_eq!(state.expire_or_wait(start + timeout), None);
	}

	#[test]
	fn idle_drops_the_device_and_allows_rewarm_but_disable_blocks_new_leases() {
		static QUEUE: Resident<Option<Sender<()>>> = Resident::new(|| Some(None));
		let (lease, released) = channel();
		QUEUE
			.with(true, |device| {
				*device = Some(lease);
				Ok(())
			})
			.unwrap();
		QUEUE.set_idle_ms(0);
		assert_eq!(released.recv_timeout(DEADLINE), Err(RecvTimeoutError::Disconnected));

		QUEUE.set_idle_ms(60_000);
		let (lease, released) = channel();
		QUEUE
			.with(true, |device| {
				assert!(device.replace(lease).is_none());
				Ok(())
			})
			.unwrap();
		QUEUE.set_enabled(false);
		assert_eq!(released.recv_timeout(DEADLINE), Err(RecvTimeoutError::Disconnected));
		QUEUE.prewarm();
		assert_eq!(QUEUE.with(true, |_| Ok(())), None);
	}

	#[test]
	fn disable_during_submission_retires_the_queue_before_a_requested_rewarm() {
		static CREATED: OnceLock<Sender<()>> = OnceLock::new();
		static QUEUE: Resident<Option<Sender<()>>> = Resident::new(|| {
			CREATED.get()?.send(()).ok()?;
			Some(None)
		});
		let (ready, created) = channel();
		CREATED.set(ready).unwrap();
		assert_eq!(QUEUE.with(false, |_| Ok(())), None);
		created.recv_timeout(DEADLINE).unwrap();
		QUEUE.prewarm();

		let (lease, released) = channel();
		QUEUE
			.with(true, |device| {
				*device = Some(lease);
				assert_eq!(QUEUE.with(false, |_| Ok(())), None);
				QUEUE.set_enabled(false);
				QUEUE.set_enabled(true);
				QUEUE.prewarm();
				assert_eq!(released.try_recv(), Err(TryRecvError::Empty));
				Ok(())
			})
			.unwrap();
		created.recv_timeout(DEADLINE).unwrap();
		assert_eq!(released.try_recv(), Err(TryRecvError::Disconnected));
		assert_eq!(QUEUE.with(true, |device| Ok(device.is_none())), Some(true));
		QUEUE.set_enabled(false);
	}

	#[test]
	fn failed_initialization_keeps_later_batches_on_cpu() {
		static ATTEMPTS: AtomicUsize = AtomicUsize::new(0);
		static QUEUE: Resident<()> = Resident::new(|| {
			ATTEMPTS.fetch_add(1, Ordering::Relaxed);
			None
		});
		assert_eq!(QUEUE.with(true, |_| Ok(())), None);
		assert_eq!(QUEUE.with(true, |_| Ok(())), None);
		assert_eq!(ATTEMPTS.load(Ordering::Relaxed), 1);
	}

	#[test]
	fn input_misses_keep_the_queue_but_submission_errors_discard_it() {
		static QUEUE: Resident<Option<Sender<()>>> = Resident::new(|| Some(None));
		let (lease, released) = channel();
		let miss = QUEUE.with(true, |device| {
			*device = Some(lease);
			Ok(None::<()>)
		});
		assert_eq!(miss, Some(None));
		let failure = QUEUE.with::<()>(true, |device| {
			assert!(device.is_some());
			anyhow::bail!("submission failed");
		});
		assert_eq!(failure, None);
		assert_eq!(released.try_recv(), Err(TryRecvError::Disconnected));
		assert_eq!(QUEUE.with(true, |_| Ok(())), None);
	}
}
