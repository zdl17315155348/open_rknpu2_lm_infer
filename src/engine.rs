use crate::{
    model::{self, LanguageModel, ModelInfo, ModelOptions},
    progress::{DecodeProgress, GenerationProgress, Phase, Reporter},
    sampling::{Sampler, SamplingParams},
    text::TextCodec,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, watch};
mod batch;
mod context;
mod generated_text;
#[cfg(test)]
mod tests;
use context::{PrefixCache, validate_request_tokens};
use generated_text::GeneratedText;

mod types;
pub use types::*;

struct Job {
    preserve_tool_markers: bool,
    input: crate::input::PreparedInput,
    request: GenerationRequest,
    events: mpsc::Sender<GenerationEvent>,
    cancel: Arc<AtomicBool>,
    queued: Instant,
}


/// Read and validate system memory watermarks in MiB.
pub(crate) fn reclaim_watermarks() -> Result<(u64, u64)> {
    use crate::npu::{
        RK_NPU_RECLAIM_LOW_MIB,
        RK_NPU_RECLAIM_HIGH_MIB,
        RK_NPU_RECLAIM_MIN_LOW_MIB,
        RK_NPU_RECLAIM_MAX_HIGH_MIB,
    };

    fn setting(name: &str, default: u64) -> Result<u64> {
        match std::env::var(name) {
            Ok(value) => value
                .parse::<u64>()
                .with_context(|| format!("invalid {name}")),

            Err(std::env::VarError::NotPresent) => Ok(default),

            Err(error) => Err(error.into()),
        }
    }

    let low = setting(
        "RKNPU_LOW_MIB",
        u64::from(RK_NPU_RECLAIM_LOW_MIB),
    )?;

    let high = setting(
        "RKNPU_HIGH_MIB",
        u64::from(RK_NPU_RECLAIM_HIGH_MIB),
    )?;

    ensure!(
        low >= u64::from(RK_NPU_RECLAIM_MIN_LOW_MIB)
            && low < high
            && high <= u64::from(RK_NPU_RECLAIM_MAX_HIGH_MIB),
        "invalid reclaim watermarks: low={low}, high={high}"
    );

    Ok((low, high))
}

/// Return the requested reclaim size after sustained low memory.
/// All memory arguments and the result use the same unit.
pub(crate) fn reclaim_target(
    below: &mut u32,
    available: u64,
    low: u64,
    high: u64,
) -> Option<u64> {
    use crate::npu::RK_NPU_RECLAIM_LOW_SAMPLES;

    if available >= low {
        *below = 0;
        return None;
    }

    *below = below.saturating_add(1);

    if *below < RK_NPU_RECLAIM_LOW_SAMPLES {
        return None;
    }

    *below = 0;

    Some(high.saturating_sub(available))
}


/// Read global available memory in bytes.
fn available_memory_bytes() -> Result<u64> {
    const BYTES_PER_KIB: u64 = 1024;

    let text = std::fs::read_to_string("/proc/meminfo")
        .context("failed to read /proc/meminfo")?;

    let available = text
        .lines()
        .find_map(|line| {
            line.strip_prefix("MemAvailable:")
        })
        .and_then(|value| {
            value.split_whitespace().next()
        })
        .context("missing MemAvailable")?
        .parse::<u64>()
        .context("invalid MemAvailable")?;

    available
        .checked_mul(BYTES_PER_KIB)
        .context("MemAvailable overflow")
}

/// Register a Linux memory PSI trigger.
/// The descriptor owns the subscription lifetime.
#[cfg(target_os = "linux")]
fn subscribe_memory_pressure()
    -> Result<tokio::io::unix::AsyncFd<std::fs::File>>
{
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    use tokio::io::Interest;
    use tokio::io::unix::AsyncFd;

    use crate::npu::{
        RK_NPU_RECLAIM_PSI_STALL_US,
        RK_NPU_RECLAIM_PSI_WINDOW_US,
    };

    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NONBLOCK)
        .open("/proc/pressure/memory")
        .context("failed to open memory PSI")?;

    let trigger = format!(
        "some {} {}\0",
        RK_NPU_RECLAIM_PSI_STALL_US,
        RK_NPU_RECLAIM_PSI_WINDOW_US,
    );

    file.write_all(trigger.as_bytes())
        .context("failed to register memory PSI trigger")?;

    let fd = AsyncFd::with_interest(
        file,
        Interest::PRIORITY,
    )
    .context("failed to register PSI descriptor")?;

    Ok(fd)
}


/// Memory reclamation state owned by the inference worker.
struct IdleReclaim {
    low: u64,
    high: u64,
    below: u32,
    initial_bytes: u64,
    enabled: bool,

    wait: tokio::runtime::Runtime,

    #[cfg(target_os = "linux")]
    psi: Option<tokio::io::unix::AsyncFd<std::fs::File>>,
}

impl IdleReclaim {
    const MIB: u64 = 1024 * 1024;

    /// Initialize reclamation only when explicitly enabled.
    fn start(
        model: &mut dyn LanguageModel,
    ) -> Result<Option<Self>> {
        let Some(path) = std::env::var_os(
            "RKNPU_RECLAIM_DIR"
        ) else {
            return Ok(None);
        };

        let path = std::path::Path::new(&path);

        ensure!(
            path.is_absolute() && path.is_dir(),
            "invalid RKNPU_RECLAIM_DIR"
        );

        let (low, high) = reclaim_watermarks()?;

        let wait = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;

        available_memory_bytes()?;

        model.prepare_reclaim(path)?;

        let initial_bytes = model.reclaimable_bytes();

        ensure!(
            initial_bytes > 0,
            "no reclaimable weight memory"
        );

        #[cfg(target_os = "linux")]
        let psi = {
            let _guard = wait.enter();

            match subscribe_memory_pressure() {
                Ok(fd) => {
                    eprintln!("W4 PSI subscription enabled");
                    Some(fd)
                }

                Err(error) => {
                    eprintln!(
                        "W4 PSI unavailable: {error:#}, using periodic sampling"
                    );
                    None
                }
            }
        };

        eprintln!(
            "W4 reclaim ready bytes={initial_bytes} low_MiB={low} high_MiB={high}"
        );

        Ok(Some(Self {
            low: low * Self::MIB,
            high: high * Self::MIB,
            below: 0,
            initial_bytes,
            enabled: true,
            wait,

            #[cfg(target_os = "linux")]
            psi,
        }))
    }

    /// Evaluate memory pressure while the model is idle.
    fn sample(
        &mut self,
        model: &mut dyn LanguageModel,
    ) -> Result<()> {
        let available = available_memory_bytes()?;

        let Some(target) = reclaim_target(
            &mut self.below,
            available,
            self.low,
            self.high,
        ) else {
            return Ok(());
        };

        let target = target.min(model.reclaimable_bytes());

        if target == 0 {
            return Ok(());
        }

        let start = Instant::now();

        let released = model.reclaim_memory(target)?;

        eprintln!(
            "W4 reclaim available_bytes={available} requested_bytes={target} released_bytes={released} free_ms={:.3}",
            start.elapsed().as_secs_f64() * 1000.0
        );

        Ok(())
    }

    /// Restore missing weights before accepting inference work.
    fn resume(
        &self,
        model: &mut dyn LanguageModel,
    ) -> Result<()> {
        let missing = self.initial_bytes
            .saturating_sub(model.reclaimable_bytes());

        if missing == 0 {
            return Ok(());
        }

        let reserve = u64::from(
            crate::npu::RK_NPU_RECLAIM_RESTORE_RESERVE_MIB
        ) * Self::MIB;

        let available = available_memory_bytes()?;

        ensure!(
            available >= missing.saturating_add(reserve),
            "insufficient memory to restore W4 weights"
        );

        let start = Instant::now();

        let restored = model.restore_memory()?;

        ensure!(
            restored == missing,
            "incomplete W4 weight restoration"
        );

        eprintln!(
            "W4 restore bytes={restored} restore_ms={:.3}",
            start.elapsed().as_secs_f64() * 1000.0
        );

        Ok(())
    }

    /// Wait for inference requests or memory pressure.
    fn recv(
        &mut self,
        rx: &mut mpsc::Receiver<Job>,
        model: &mut dyn LanguageModel,
    ) -> Option<Job> {
        let period = Duration::from_millis(
            u64::from(crate::npu::RK_NPU_RECLAIM_SAMPLE_MS)
        );

        self.below = 0;

        while self.enabled && model.reclaimable_bytes() > 0 {
            let mut psi_failed = false;

            let result = self.wait.block_on(async {
                #[cfg(target_os = "linux")]
                if self.below == 0 {
                    if let Some(fd) = self.psi.as_ref() {
                        tokio::select! {
                            biased;

                            job = rx.recv() => {
                                return Some(job);
                            }

                            event = fd.ready(
                                tokio::io::Interest::PRIORITY
                            ) => {
                                match event {
                                    Ok(mut guard) => {
                                        guard.clear_ready();
                                        eprintln!("W4 PSI event received");
                                    }

                                    Err(error) => {
                                        eprintln!(
                                            "W4 PSI wait failed: {error}"
                                        );
                                        psi_failed = true;
                                    }
                                }

                                return None;
                            }

                            _ = tokio::time::sleep(period) => {
                                return None;
                            }
                        }
                    }
                }

                tokio::time::timeout(
                    period,
                    rx.recv()
                ).await.ok()
            });

            #[cfg(target_os = "linux")]
            if psi_failed {
                self.psi = None;
            }

            if let Some(job) = result {
                return job;
            }

            // Avoid starting reclamation with queued requests.
            if !rx.is_empty() {
                continue;
            }

            if let Err(error) = self.sample(model) {
                eprintln!(
                    "W4 idle reclamation disabled: {error:#}"
                );

                self.enabled = false;
            }
        }

        rx.blocking_recv()
    }
}

enum JobSender {
    Single {
        sender: mpsc::Sender<Job>,
        tokens: Arc<Mutex<ServingTokens>>,
    },
    Batch(batch::Sender),
}

impl JobSender {
    fn wake(&self) {
        if let Self::Batch(sender) = self {
            sender.wake.notify_one();
        }
    }

    fn available(&self) -> bool {
        match self {
            Self::Single { sender, .. } => !sender.is_closed(),
            Self::Batch(sender) => sender.available(),
        }
    }
}

struct EngineInner {
    supports_vision: bool,
    sender: Option<JobSender>,
    info: ModelInfo,
    sampling_defaults: SamplingParams,
    codec: Arc<TextCodec>,
    stats: Arc<RwLock<EngineStats>>,
    active: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    shutdown: Arc<AtomicBool>,
    worker: Option<thread::JoinHandle<()>>,
    user_boundaries: bool,
    progress: watch::Sender<GenerationProgress>,
}

#[derive(Default)]
struct EngineStats {
    diagnostics: Value,
    serving: ServingSnapshot,
}

impl Drop for EngineInner {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Ok(active) = self.active.lock()
            && let Some(cancel) = active.as_ref()
        {
            cancel.store(true, Ordering::Relaxed);
        }
        if let Some(sender) = self.sender.take() {
            sender.wake();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[derive(Clone)]
pub struct Engine {
    inner: Arc<EngineInner>,
}

impl Engine {
    pub fn start(options: ModelOptions) -> Result<Self> {
        Self::start_with_cache_prompt(options, true)
    }

    pub fn start_with_cache_prompt(options: ModelOptions, cache_prompt: bool) -> Result<Self> {
        let root = crate::model::enabled_config(&options.path)?;
        let sampling_defaults = model::metadata::sampling_defaults(&options.path, Some(&root))?;
        let codec = Arc::new(TextCodec::from_config(&options.path, &root)?);
        let worker_codec = codec.clone();
        let (sender, mut receiver) = mpsc::channel::<Job>(4);
        let tokens = Arc::new(Mutex::new(ServingTokens::default()));
        let worker_tokens = tokens.clone();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let stats = Arc::new(RwLock::new(EngineStats::default()));
        let worker_stats = stats.clone();
        let active = Arc::new(Mutex::new(None));
        let worker_active = active.clone();
        let shutdown = Arc::new(AtomicBool::new(false));
        let worker_shutdown = shutdown.clone();
        let (progress, _) = watch::channel(GenerationProgress::default());
        let worker_progress = progress.clone();
        let speculation = if options.speculation.window() > 0 {
            options.speculation.kind.as_str()
        } else {
            "none"
        };
        let worker = thread::Builder::new()
            .name("rknpu-inference".into())
            .spawn(move || {
                let mut progress =
                    Reporter::new(worker_progress, speculation).with_token_counts(worker_tokens);
                let loaded = (|| -> Result<_> {
                    let chunk = options.chunk;
                    let mut options = options;
                    options.tune_search = false;
                    let tune_cache = options.tune.then(|| options.tune_cache.clone());
                    let mut model = model::load_from_config(options, root)?;
                    model.prepare(chunk)?;
                    if let Some(path) = tune_cache {
                        let stats = model.stats();
                        eprintln!(
                            "Tuning cache at startup: {}; hits={}, misses={}, fallback shapes={}",
                            path.display(),
                            stats["tune_cache_hits"],
                            stats["tune_cache_misses"],
                            stats["strategy_fallbacks"]
                        );
                    }
                    let reclaim = IdleReclaim::start(
                        model.as_mut()
                    )?;

                    Ok((model, reclaim))
                })();

                let (mut model, mut reclaim) = match loaded {
                    Ok(loaded) => loaded,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                if let Ok(mut latest) = worker_stats.write() {
                    latest.diagnostics = model.stats();
                }
                progress.phase(Phase::Ready);
                if ready_tx
                    .send(Ok((model.info().clone(), model.uses_user_boundaries())))
                    .is_err()
                {
                    return;
                }
                let mut cache = PrefixCache::default();
                loop {
                    let next = match &mut reclaim {
                        Some(policy) => policy.recv(
                            &mut receiver,
                            model.as_mut(),
                        ),

                        None => receiver.blocking_recv(),
                    };

                    let Some(job) = next else {
                        break;
                    };

                    if worker_shutdown.load(Ordering::Relaxed) || job.cancel.load(Ordering::Relaxed)
                    {
                        continue;
                    }
                    if let Ok(mut running) = worker_active.lock() {
                        *running = Some(job.cancel.clone());
                    }
                    // Restore weights before touching KV state.
                    if let Some(policy) = &reclaim {
                        if let Err(error) = policy.resume(
                            model.as_mut()
                        ) {
                            progress.phase(Phase::Error);

                            if let Ok(mut running) = worker_active.lock() {
                                *running = None;
                            }

                            let _ = send_event(
                                &job,
                                GenerationEvent::Error(
                                    format!("{error:#}")
                                ),
                            );

                            continue;
                        }
                    }

                    if worker_shutdown.load(Ordering::Relaxed)
                        || job.cancel.load(Ordering::Relaxed)
                    {
                        if let Ok(mut running) = worker_active.lock() {
                            *running = None;
                        }

                        continue;
                    }

                    let outcome = run_generation(
                        model.as_mut(),
                        &worker_codec,
                        &job,
                        &mut cache,
                        cache_prompt,
                        &mut progress,
                    );
                    if let Err(error) = outcome {
                        progress.phase(if job.cancel.load(Ordering::Relaxed) {
                            Phase::Cancelled
                        } else {
                            Phase::Error
                        });
                        let _ = model.reset();
                        cache.clear();
                        if !job.cancel.load(Ordering::Relaxed) {
                            let _ = send_event(&job, GenerationEvent::Error(format!("{error:#}")));
                        }
                    }
                    if let Ok(mut latest) = worker_stats.write() {
                        latest.diagnostics = model.stats();
                    }
                    if let Ok(mut running) = worker_active.lock() {
                        *running = None;
                    }
                }
            })?;
        let (info, user_boundaries) = ready_rx
            .recv()
            .context("inference worker stopped during loading")??;
        Ok(Self {
            inner: Arc::new(EngineInner {
                supports_vision: true,
                sender: Some(JobSender::Single { sender, tokens }),
                info,
                sampling_defaults,
                codec,
                stats,
                active,
                shutdown,
                worker: Some(worker),
                user_boundaries,
                progress,
            }),
        })
    }

    pub fn info(&self) -> &ModelInfo {
        &self.inner.info
    }
    pub(crate) fn sampling_defaults(&self) -> &SamplingParams {
        &self.inner.sampling_defaults
    }
    pub fn stats(&self) -> Value {
        self.inner
            .stats
            .read()
            .map(|stats| stats.diagnostics.clone())
            .unwrap_or(Value::Null)
    }
    pub(crate) fn serving_snapshot(&self) -> ServingSnapshot {
        self.snapshot(self.inner.stats.read().unwrap().serving)
    }

    fn snapshot(&self, batch: ServingSnapshot) -> ServingSnapshot {
        match self.inner.sender.as_ref().unwrap() {
            JobSender::Single { sender, tokens } => ServingSnapshot {
                tokens: *tokens.lock().unwrap(),
                speculation: self.inner.progress.borrow().speculation,
                active: u64::from(self.inner.active.lock().unwrap().is_some()),
                parallel: 1,
                waiting: (sender.max_capacity() - sender.capacity()) as u64,
                blocked: 0,
            },
            JobSender::Batch(sender) => ServingSnapshot {
                waiting: sender.waiting() as u64,
                ..batch
            },
        }
    }
    /// Latest active-request status; subscribers need not drain every update.
    /// Clone snapshots before doing IO so the watch read lock stays short.
    pub fn subscribe_progress(&self) -> watch::Receiver<GenerationProgress> {
        self.inner.progress.subscribe()
    }
    pub fn tokenize(&self, prompt: &Prompt) -> Result<Vec<u32>> {
        Ok(self.inner.codec.prepare(prompt, false)?.tokens)
    }
    pub fn prompt_opens_thinking(&self, prompt: &Prompt) -> Result<bool> {
        Ok(matches!(prompt, Prompt::Chat { .. })
            && self
                .inner
                .codec
                .format(prompt)?
                .trim_end()
                .ends_with("<think>"))
    }
    pub fn shutdown(&self) {
        self.inner.shutdown.store(true, Ordering::Release);
        self.inner.sender.as_ref().unwrap().wake();
        if let Ok(active) = self.inner.active.lock()
            && let Some(cancel) = active.as_ref()
        {
            cancel.store(true, Ordering::Relaxed);
        }
    }

    pub fn health(&self) -> (bool, Value) {
        let sender = self.inner.sender.as_ref().unwrap();
        let available = !self.inner.shutdown.load(Ordering::Acquire) && sender.available();
        let stats = self.inner.stats.read().unwrap();
        let serving = self.snapshot(stats.serving);
        let mut health = json!({"status": if available { "ok" } else { "unavailable" },
            "model": self.info().id, "parallel": serving.parallel, "active": serving.active,
            "waiting": serving.waiting, "blocked": serving.blocked});
        if matches!(sender, JobSender::Batch(_)) {
            for key in [
                "batch",
                "batch_prefix",
                "vision",
                "kv_payload_bytes",
                "kv_cpu_metadata_bytes_estimate",
                "rss_kib",
                "peak_rss_kib",
                "slot_reset",
            ] {
                health[key] = stats.diagnostics[key].clone();
            }
            if let Some(domains) = stats.diagnostics["domains"].as_array() {
                let pools: Vec<_> = domains
                    .iter()
                    .filter_map(|domain| domain.get("kv_pool").cloned())
                    .collect();
                if !pools.is_empty() {
                    health["kv_pools"] = pools.into();
                }
            }
        }
        (available, health)
    }

    pub fn generate(&self, request: GenerationRequest) -> Result<GenerationHandle> {
        self.generate_with_tool_markers(request, false)
    }

    pub(crate) fn generate_with_tool_markers(
        &self,
        request: GenerationRequest,
        preserve_tool_markers: bool,
    ) -> Result<GenerationHandle> {
        let sender = self.inner.sender.as_ref().unwrap();
        if self.inner.shutdown.load(Ordering::Acquire) || !sender.available() {
            return Err(EngineUnavailable.into());
        }
        request.sampling.validate()?;
        ensure!(
            request.stop.len() <= 16,
            "at most 16 stop sequences are supported"
        );
        ensure!(
            request.stop.iter().all(|stop| !stop.is_empty()),
            "stop sequences must not be empty"
        );
        let input = self
            .inner
            .codec
            .prepare(&request.prompt, self.inner.user_boundaries)?;
        if !self.inner.supports_vision {
            ensure!(
                input.images.is_empty(),
                "this model does not support images"
            );
        }
        validate_request_tokens(&input.tokens, request.max_tokens, self.info())?;
        let (events_tx, events) = mpsc::channel(32);
        let cancel = Arc::new(AtomicBool::new(false));
        let job = Job {
            preserve_tool_markers,
            input,
            request,
            events: events_tx,
            cancel: cancel.clone(),
            queued: Instant::now(),
        };
        match sender {
            JobSender::Batch(sender) => sender.send(job)?,
            JobSender::Single { sender, .. } => match sender.try_send(job) {
                Ok(()) => (),
                Err(mpsc::error::TrySendError::Full(_)) => return Err(EngineBusy.into()),
                Err(mpsc::error::TrySendError::Closed(_)) => return Err(EngineUnavailable.into()),
            },
        }
        Ok(GenerationHandle { events, cancel })
    }
}

fn send_event(job: &Job, mut event: GenerationEvent) -> Result<()> {
    loop {
        ensure!(!job.cancel.load(Ordering::Relaxed), "generation cancelled");
        match job.events.try_send(event) {
            Ok(()) => return Ok(()),
            Err(mpsc::error::TrySendError::Closed(_)) => anyhow::bail!("generation cancelled"),
            Err(mpsc::error::TrySendError::Full(returned)) => {
                event = returned;
                thread::sleep(Duration::from_millis(5));
            }
        }
    }
}

fn run_generation(
    model: &mut dyn LanguageModel,
    codec: &TextCodec,
    job: &Job,
    cache: &mut PrefixCache,
    cache_prompt: bool,
    progress: &mut Reporter,
) -> Result<()> {
    let start = Instant::now();
    progress.begin(job.input.tokens.len());
    let queue_ms = job.queued.elapsed().as_secs_f64() * 1000.0;
    let common_prefix_tokens = if job.request.cache_prompt.unwrap_or(cache_prompt) {
        cache.reusable(&job.input, model.position())
    } else {
        0
    };
    let mut cached_tokens = common_prefix_tokens.min(job.input.tokens.len() - 1);
    let restore_start = Instant::now();
    if cached_tokens > 0 && cached_tokens < model.position() {
        let restored = model.restore_prefix(cached_tokens)?;
        ensure!(
            restored <= cached_tokens,
            "restored prefix exceeds requested maximum"
        );
        cached_tokens = restored;
        if cached_tokens > 0 {
            cache.truncate(cached_tokens);
        }
    }
    if cached_tokens == 0 {
        model.reset()?;
        cache.clear();
    }
    let cache_restore_ms = restore_start.elapsed().as_secs_f64() * 1000.;
    progress.state.cached_tokens = cached_tokens;
    let prepare_start = Instant::now();
    model.reserve(job.input.tokens.len() + job.request.max_tokens)?;
    let prepared = model.prepare_prepared(&job.input, cached_tokens)?;
    let prepare_ms = prepare_start.elapsed().as_secs_f64() * 1000.0;
    let prefill_start = Instant::now();
    cache.logits.clear();
    cache
        .logits
        .extend_from_slice(model.forward_prepared_with_progress(
            prepared,
            &job.cancel,
            &mut |update| progress.model(update),
        )?);
    cache.extend_input(&job.input, cached_tokens);
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
    let mut sampler = Sampler::new(
        job.request.sampling.clone(),
        model.info().vocab_size,
        &job.input.tokens,
    )?;
    let mut output = GeneratedText::new(
        codec,
        job.preserve_tool_markers,
        job.request.max_tokens,
        job.request.stop.clone(),
    )?;
    let mut ttft_ms = None;
    let mut decode_calls = 0;
    let mut decode_model_ms = 0.0;
    let decode_start = Instant::now();
    let mut pending = None;
    let mut draft_ms = 0.;
    let mut verify_ms = 0.;
    let mut repair_ms = 0.;
    let mut proposed = 0;
    let mut draft_attempts = 0;
    let mut confidence_stops = 0;
    let mut accepted = 0;
    let mut consumed_tokens = 0;
    let mut accepted_histogram = vec![0usize; model.speculation_window() + 1];
    let mut spec_rounds = 0;
    let mut verify_input_rows = 0;
    let mut verify_physical_rows = 0;
    let mut replay_rows = 0;
    let mut repair_rows = 0;
    let mut events = Vec::new();
    progress.decoding();
    while output.reason().is_none() {
        ensure!(!job.cancel.load(Ordering::Relaxed), "generation cancelled");
        let before = output.generated();
        let call = Instant::now();
        let round = if let Some(anchor) = pending.filter(|_| model.speculation_window() > 0) {
            Some(crate::speculative::run_round(
                model,
                &mut sampler,
                anchor,
                job.request.max_tokens - before,
                &job.cancel,
            )?)
        } else {
            None
        };
        let sampled;
        let batch: &[u32] = if let Some(round) = &round {
            draft_ms += round.draft_ms;
            verify_ms += round.verify_ms;
            proposed += round.inputs.len() - 1;
            draft_attempts += round.draft_attempts;
            confidence_stops += usize::from(round.confidence_stopped);
            &round.output
        } else {
            let logits = if let Some(anchor) = pending {
                let logits = model.forward_cancellable(&[anchor], &job.cancel)?;
                cache.append_token(anchor);
                decode_calls += 1;
                consumed_tokens += 1;
                logits
            } else {
                &cache.logits
            };
            sampled = [sampler.sample(logits)?];
            &sampled
        };
        for &token in batch {
            ensure!(!job.cancel.load(Ordering::Relaxed), "generation cancelled");
            pending = Some(token);
            if let Some(piece) = output.push(token, &model.info().eos_tokens, &mut sampler)? {
                events.push(piece);
            }
            if output.reason().is_some() {
                break;
            }
        }
        let generated = output.generated();
        let emitted = generated - before;
        if let Some(round) = round {
            let repair_start = Instant::now();
            model.finish_verification(emitted)?;
            repair_ms += repair_start.elapsed().as_secs_f64() * 1000.;
            let vocab = model.info().vocab_size;
            cache.logits.clear();
            cache
                .logits
                .extend_from_slice(&round.logits[(emitted - 1) * vocab..emitted * vocab]);
            for &input in &round.inputs[..emitted] {
                cache.append_token(input);
            }
            accepted += round.accepted.min(emitted);
            accepted_histogram[round.accepted.min(emitted)] += 1;
            spec_rounds += 1;
            verify_input_rows += round.inputs.len();
            verify_physical_rows += round.inputs.len().next_power_of_two();
            if emitted < round.inputs.len() {
                replay_rows += emitted;
            }
            repair_rows += emitted;
            decode_calls += 1;
            consumed_tokens += emitted;
        }
        if before > 0 {
            decode_model_ms += call.elapsed().as_secs_f64() * 1000.;
        }
        progress.decode(DecodeProgress {
            generated,
            consumed: consumed_tokens,
            model_ms: decode_model_ms,
            rounds: spec_rounds,
            proposed,
            accepted,
            draft_ms,
            verify_ms,
            confidence_stops,
            ..Default::default()
        });
        for output in events.drain(..) {
            if ttft_ms.is_none() {
                ttft_ms = Some(start.elapsed().as_secs_f64() * 1000.);
            }
            send_event(job, GenerationEvent::Token(output))?;
        }
    }
    let tail = output.flush();
    if !tail.is_empty() {
        send_event(job, GenerationEvent::Token(tail))?;
    }
    let generated = output.generated();
    let reason = output.reason().unwrap();
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
    let result = GenerationResult {
        text: output.into_text(),
        finish_reason: reason.into(),
        prompt_tokens: job.input.tokens.len(),
        completion_tokens: generated,
        cached_tokens,
        timings: json!({"queue_ms":queue_ms,"prepare_ms":prepare_ms,"prefill_ms":prefill_ms,
            "common_prefix_tokens":common_prefix_tokens,"cache_restore_ms":cache_restore_ms,
            "prefix_recompute_tokens":common_prefix_tokens-cached_tokens,
            "ttft_ms":ttft_ms,"decode_ms":decode_ms,"decode_model_ms":decode_model_ms,"decode_calls":decode_calls,
            "decode_tokens_per_second": if decode_model_ms > 0.0 { Some(consumed_tokens as f64 * 1000.0 / decode_model_ms) } else { None },
            "mtp_proposed":proposed,"mtp_accepted":accepted,
            "spec_proposed":proposed,"spec_accepted":accepted,
            "spec_draft_attempts":draft_attempts,"spec_confidence_stops":confidence_stops,
            "spec_acceptance":if proposed>0 {Some(accepted as f64/proposed as f64)} else {None},
            "spec_accept_length":if spec_rounds>0 {Some(consumed_tokens as f64/spec_rounds as f64)} else {None},
            "spec_draft_ms":draft_ms,"spec_verify_ms":verify_ms,"spec_repair_ms":repair_ms,
            "mtp_draft_attempts":draft_attempts,"mtp_confidence_stops":confidence_stops,
            "mtp_accepted_per_attempt":if draft_attempts > 0 { Some(accepted as f64 / draft_attempts as f64) } else { None },
            "accepted_prefix_histogram":accepted_histogram,"spec_rounds":spec_rounds,
            "verify_input_rows":verify_input_rows,"verify_physical_rows":verify_physical_rows,
            "target_consumed_tokens":model.position(),"decode_consumed_tokens":consumed_tokens,"emitted_tokens":generated,
            "replay_rows":replay_rows,"draft_repair_rows":repair_rows,"fallback_reason":null,
            "mtp_draft_ms":draft_ms,"mtp_verify_ms":verify_ms,"mtp_repair_ms":repair_ms,
            "generation_ms":start.elapsed().as_secs_f64()*1000.0}),
        stats: model.stats(),
    };
    tracing::info!(prompt_tokens = result.prompt_tokens, cached_tokens = result.cached_tokens,
        completion_tokens = result.completion_tokens, timings = %result.timings,
        prefix_checkpoint_count = %result.stats["prefix_checkpoint_count"],
        prefix_checkpoint_bytes = %result.stats["prefix_checkpoint_bytes"],
        prefix_checkpoint_hits = %result.stats["prefix_checkpoint_hits"],
        prefix_checkpoint_save_ms = %result.stats["prefix_checkpoint_save_ms"],
        tune_cache_hits = %result.stats["tune_cache_hits"],
        tune_cache_misses = %result.stats["tune_cache_misses"],
        tune_calls = %result.stats["tune_calls"],
        weight_reload_calls = %result.stats["weight_reload_calls"],
        weight_profile_creations = %result.stats["weight_profile_creations"],
        strategy_fallback_calls = %result.stats["strategy_fallback_calls"],
        strategy_fallbacks = %result.stats["strategy_fallbacks"], "generation finished");
    progress.phase(Phase::Finished);
    send_event(job, GenerationEvent::Finished(result))
}
