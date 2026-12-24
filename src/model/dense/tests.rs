use super::*;
use crate::validation::BoardLock;
use clap::Parser;

fn equal(expected: &[f32], actual: &[f32], label: &str) -> Result<()> {
    ensure!(expected.len() == actual.len(), "{label}: logits shape");
    ensure!(
        expected.iter().chain(actual).all(|v| v.is_finite()),
        "{label}: nonfinite logits"
    );
    if let Some((index, (a, b))) = expected
        .iter()
        .zip(actual)
        .enumerate()
        .find(|(_, (a, b))| a.to_bits() != b.to_bits())
    {
        anyhow::bail!("{label}: logit {index}: {a} != {b}");
    }
    Ok(())
}

#[test]
#[ignore = "requires RK3588, RKNPU_MODEL=Qwen3-4B and RKNPU_TUNE_CACHE"]
fn paired_prefill_matches_serial_logits_and_cache() -> Result<()> {
    let _lock = BoardLock::acquire()?;
    let cli = crate::cli::Cli::try_parse_from([
        "infer",
        "--ctx-size",
        "4224",
        "--ubatch-size",
        "128",
        "--prefill-ubatches",
        "2",
        "run",
    ])?;
    let mut options = cli.model.options()?;
    options.tune_cache = std::env::var_os("RKNPU_TUNE_CACHE")
        .context("set RKNPU_TUNE_CACHE")?
        .into();
    crate::npu::configure_cpu(&mut options)?;
    let mut model = Dense::load(options)?;
    model.reserve(4224)?;
    model.prepare(128)?;
    let tokens: Vec<u32> = (1000..5224).collect();
    let continuation = [700, 701, 702, 703, 704, 705];
    for (history, prompt) in [
        (0, 256),
        (0, 257),
        (0, 384),
        (0, 512),
        (0, 513),
        (0, 1024),
        (0, 4096),
        (1, 256),
        (128, 256),
    ] {
        let mut reference = Vec::new();
        for lanes in [1, 2] {
            model.options.prefill_ubatches = lanes;
            model.reset()?;
            if history > 0 {
                model.prefill(&tokens[..history])?;
            }
            let mut values = vec![model.forward(&tokens[history..history + prompt])?.to_vec()];
            for token in continuation {
                values.push(model.forward(&[token])?.to_vec());
            }
            ensure!(
                model.position() == history + prompt + continuation.len(),
                "position mismatch"
            );
            if lanes == 1 {
                reference = values;
            } else {
                for (step, (a, b)) in reference.iter().zip(&values).enumerate() {
                    equal(
                        a,
                        b,
                        &format!("history={history}, prompt={prompt}, step={step}"),
                    )?;
                }
                ensure!(
                    model.work.dual_groups > 0,
                    "paired prefill was not exercised"
                );
            }
        }
        eprintln!(
            "PASS paired prefill history={history}, prompt={prompt}, seven full logit rows bit-exact"
        );
    }
    model.options.prefill_ubatches = 1;
    model.reset()?;
    model.prefill(&tokens[..129])?;
    let expected = model.forward(&tokens[129..385])?.to_vec();
    model.options.prefill_ubatches = 2;
    model.reset()?;
    model.prefill(&tokens[..512])?;
    ensure!(model.truncate(129)?, "truncate unsupported");
    equal(
        &expected,
        model.forward(&tokens[129..385])?,
        "truncate and paired suffix",
    )?;
    let stats = model.stats();
    for name in [
        "tune_cache_misses",
        "tune_calls",
        "strategy_fallback_calls",
        "weight_reload_calls",
    ] {
        ensure!(
            stats[name].as_u64() == Some(0),
            "unexpected {name}: {}",
            stats[name]
        );
    }
    eprintln!("PASS paired prefill reset/truncate and cached strategies");
    Ok(())
}

// EXP08: Single W4 matrix.
#[test]
#[ignore = "Requires exclusive RK3588 and mixed Qwen3-4B"]
fn w4_reclaim_single() -> Result<()> {
    fn snapshot(tag: &str, backend: &Backend) -> Result<u64> {
        let mem = std::fs::read_to_string("/proc/meminfo")?;
        let field = |k: &str| mem.lines().find_map(|s| s.strip_prefix(k))
            .and_then(|s| s.split_whitespace().next())
            .and_then(|s| s.parse::<i64>().ok()).unwrap_or(-1);
        let live = backend.domain_live_bytes();
        eprintln!("EXP08 {tag} live_bytes={live} unevictable_KiB={} shmem_KiB={} available_KiB={}",
            field("Unevictable:"),field("Shmem:"),field("MemAvailable:"));
        Ok(live)
    }
    fn probe(m: &mut Dense) -> Result<Vec<Vec<f32>>> {
        m.reset()?;
        m.prepare(16)?;
        let input: Vec<u32> = (1000..1016).collect();
        let mut out = vec![m.forward(&input)?.to_vec()];
        for id in [700,701,702,703] {
            out.push(m.forward(&[id])?.to_vec());
        }
        Ok(out)
    }
    let _lock = BoardLock::acquire()?;
    let cli = crate::cli::Cli::try_parse_from(["infer","--ctx-size","1024","--npu-mask","7","run"])?;
    let mut options = cli.model.options()?;
    crate::npu::configure_cpu(&mut options)?;
    let mut m = Dense::load(options)?;
    let (i,(backend,n,k)) = m.weights.layers.iter().enumerate()
        .find_map(|(i,l)| l.down.w4_weight_info().map(|x| (i,x)))
        .context("no W4 down projection")?;
    let name = format!("model.layers.{i}.mlp.down_proj");
    eprintln!("EXP08 pid={} name={name} domain={} n={n} k={k}", std::process::id(),backend.domain_id());
    let reference = probe(&mut m)?;
    let control = probe(&mut m)?;
    for (x,y) in reference.iter().zip(&control) { equal(x,y,"unmodified control")?; }
    eprintln!("EXP08 control PASS");
    let before = snapshot("before",&backend)?;
    let t = Instant::now();
    m.weights.layers.lock(i).down.release_w4_weights()?;
    let free_ms = t.elapsed().as_secs_f64()*1000.;
    let removed = snapshot("removed",&backend)?;
    std::thread::sleep(std::time::Duration::from_secs(10));
    let idle = snapshot("idle",&backend)?;
    let t = Instant::now();
    let matrix = m.loader.load(&name,n,k)?;
    let load_ms = t.elapsed().as_secs_f64()*1000.;
    m.weights.layers.lock(i).down.rebuild_w4_weights(matrix)?;
    let restore_ms = t.elapsed().as_secs_f64()*1000.;
    let restored = snapshot("restored",&backend)?;
    eprintln!("EXP08 released_MiB={:.4} free_ms={free_ms:.3} read_unpack_ms={load_ms:.3} restore_total_ms={restore_ms:.3}",
        (before as f64 - removed as f64)/1048576.);
    let actual = probe(&mut m)?;
    for (x,y) in reference.iter().zip(&actual) { equal(x,y,"after restore")?; }
    eprintln!("EXP08 logits PASS (5 rows, bit-exact)");
    ensure!(removed < before && idle==removed && restored==before, "unexpected domain accounting");
    eprintln!("EXP08 PASS");
    Ok(())
}

// EXP09: Batch release and rebuild.
#[test]
#[ignore = "Requires exclusive RK3588 and mixed Qwen3-4B"]
fn w4_reclaim_batch() -> Result<()> {
    const MIB: u64 = 1024 * 1024;
    fn probe(m: &mut Dense) -> Result<Vec<Vec<f32>>> {
        m.reset()?;
        m.prepare(16)?;
        let input: Vec<u32> = (1000..1016).collect();
        let mut rows = vec![m.forward(&input)?.to_vec()];
        for id in [700, 701, 702, 703] {
            rows.push(m.forward(&[id])?.to_vec());
        }
        Ok(rows)
    }
    fn memory(tag: &str) -> Result<(i64, i64)> {
        let mem = std::fs::read_to_string("/proc/meminfo")?;
        let field = |key: &str| -> Result<i64> {
            Ok(mem.lines().find_map(|s| s.strip_prefix(key))
                .and_then(|s| s.split_whitespace().next())
                .with_context(|| format!("missing {key}"))?.parse()?)
        };
        let u = field("Unevictable:")?;
        let a = field("MemAvailable:")?;
        eprintln!("EXP09 {tag} unevictable_KiB={u} available_KiB={a} shmem_KiB={}", field("Shmem:")?);
        Ok((u, a))
    }

    let target: u64 = std::env::var("RKNPU_BATCH_RECLAIM_MIB").unwrap_or_else(|_| "64".into()).parse()?;
    ensure!(matches!(target, 64 | 128 | 256 | 384), "invalid RKNPU_BATCH_RECLAIM_MIB");
    let _lock = BoardLock::acquire()?;
    let cli = crate::cli::Cli::try_parse_from([
        "infer", "--ctx-size", "1024", "--npu-mask", "7", "run",
    ])?;
    let mut options = cli.model.options()?;
    crate::npu::configure_cpu(&mut options)?;
    let mut m = Dense::load(options)?;
    let reference = probe(&mut m)?;
    let control = probe(&mut m)?;
    for (x, y) in reference.iter().zip(&control) {
        equal(x, y, "unmodified control")?;
    }
    drop(control);

    // Drop all layer guards before locking a layer for removal.
    let candidates: Vec<_> = m.weights.layers.iter().enumerate()
        .filter_map(|(i, l)| l.down.w4_weight_info().map(|(b, n, k)| (i, b, n, k)))
        .collect();
    eprintln!("EXP09 control PASS target_MiB={target} candidates={}", candidates.len());
    ensure!(!candidates.is_empty(), "no W4 down projections");
    let mut removed = Vec::with_capacity(candidates.len());
    let mut freed = 0u64;
    let before = memory("before")?;
    let start = Instant::now();
    for (i, b, n, k) in candidates {
        let old = b.domain_live_bytes();
        m.weights.layers.lock(i).down.release_w4_weights()?;
        let now = b.domain_live_bytes();
        ensure!(old > now, "layer {i}: live bytes did not fall");
        freed += old - now;
        removed.push((i, b, n, k, old, now));
        if freed >= target * MIB {
            break;
        }
    }
    let free_ms = start.elapsed().as_secs_f64() * 1000.0;
    memory("removed")?;
    for (i, b, _, _, old, now) in &removed {
        eprintln!("EXP09 layer={i} domain={} released_bytes={}", b.domain_id(), old - now);
    }
    std::thread::sleep(std::time::Duration::from_secs(10));
    let idle = memory("idle")?;
    let count = removed.len();
    eprintln!("EXP09 target_MiB={target} matrices={count} released_MiB={:.4} free_ms={free_ms:.3} unevictable_drop_MiB={:.3} available_gain_MiB={:.3}",
        freed as f64 / MIB as f64, (before.0 - idle.0) as f64 / 1024.0,
        (idle.1 - before.1) as f64 / 1024.0);

    // Reverse order reproduces each domain's previous accounting checkpoints.
    // Never run forward with missing weights. On error this test drops the model.
    let mut read_ms = 0.0;
    let start = Instant::now();
    for (i, b, n, k, old, now) in removed.into_iter().rev() {
        ensure!(b.domain_live_bytes() == now, "layer {i}: accounting drift before reload");
        let name = format!("model.layers.{i}.mlp.down_proj");
        let t = Instant::now();
        let matrix = m.loader.load(&name, n, k).with_context(|| format!("read {name}"))?;
        read_ms += t.elapsed().as_secs_f64() * 1000.0;
        m.weights.layers.lock(i).down.rebuild_w4_weights(matrix)
            .with_context(|| format!("restore {name}"))?;
        ensure!(b.domain_live_bytes() == old, "layer {i}: accounting drift after reload");
    }
    let restore_ms = start.elapsed().as_secs_f64() * 1000.0;
    eprintln!("EXP09 restore_total_ms={restore_ms:.3} read_unpack_ms={read_ms:.3}");
    memory("restored")?;
    let actual = probe(&mut m)?;
    ensure!(reference.len() == 5 && actual.len() == 5, "missing probe rows");
    for (x, y) in reference.iter().zip(&actual) {
        equal(x, y, "after restore")?;
    }
    eprintln!("EXP09 logits PASS (5 rows, bit-exact)");
    ensure!(freed >= target * MIB, "W4 down projections exhausted below target");
    eprintln!("EXP09 PASS target_MiB={target}");
    Ok(())
}

// EXP12: Packed weight cache.
#[test]
#[ignore = "Requires exclusive RK3588 and mixed Qwen3-4B"]
fn w4_reclaim_packed_cache() -> Result<()> {
    use sha2::{Digest, Sha256};
    use std::io::{Read, Seek, Write};
    use std::os::fd::AsRawFd;
    const MIB: u64 = 1024 * 1024;
    fn probe(m: &mut Dense) -> Result<Vec<Vec<f32>>> {
        m.reset()?;
        m.prepare(16)?;
        let input: Vec<u32> = (1000..1016).collect();
        let mut rows = vec![m.forward(&input)?.to_vec()];
        for id in [700, 701, 702, 703] {
            rows.push(m.forward(&[id])?.to_vec());
        }
        Ok(rows)
    }
    fn memory(tag: &str) -> Result<(i64, i64)> {
        let mem = std::fs::read_to_string("/proc/meminfo")?;
        let field = |key: &str| -> Result<i64> {
            Ok(mem.lines().find_map(|s| s.strip_prefix(key))
                .and_then(|s| s.split_whitespace().next())
                .with_context(|| format!("missing {key}"))?.parse()?)
        };
        let u = field("Unevictable:")?;
        let a = field("MemAvailable:")?;
        eprintln!("EXP12 {tag} unevictable_KiB={u} available_KiB={a} shmem_KiB={}", field("Shmem:")?);
        Ok((u, a))
    }

    let target: u64 = std::env::var("RKNPU_PACKED_RECLAIM_MIB").unwrap_or_else(|_| "64".into()).parse()?;
    ensure!(matches!(target, 64 | 128 | 256 | 384), "invalid RKNPU_PACKED_RECLAIM_MIB");
    let _lock = BoardLock::acquire()?;
    let cli = crate::cli::Cli::try_parse_from([
        "infer", "--ctx-size", "1024", "--npu-mask", "7", "run",
    ])?;
    let mut options = cli.model.options()?;
    crate::npu::configure_cpu(&mut options)?;
    let mut m = Dense::load(options)?;
    let reference = probe(&mut m)?;
    let control = probe(&mut m)?;
    for (x, y) in reference.iter().zip(&control) {
        equal(x, y, "unmodified control")?;
    }
    drop(control);

    // Drop all layer guards before locking a layer for removal.
    let candidates: Vec<_> = m.weights.layers.iter().enumerate()
        .filter_map(|(i, l)| l.down.w4_weight_info().map(|(b, n, k)| (i, b, n, k)))
        .collect();
    eprintln!("EXP12 control PASS target_MiB={target} candidates={}", candidates.len());
    ensure!(!candidates.is_empty(), "no W4 down projections");
    let mode = std::env::var("RKNPU_WEIGHT_CACHE_MODE")?;
    ensure!(matches!(mode.as_str(), "hot" | "cold"), "expected hot or cold");
    const BYTES: usize = 9728 * 2560 / 2;
    let count = (target * MIB).div_ceil(BYTES as u64) as usize;
    ensure!(candidates.len() >= count, "insufficient W4 layers");
    let mut file = tempfile::tempfile_in(std::env::var("RKNPU_WEIGHT_CACHE_DIR")?)?;
    let mut buf = vec![0u8; BYTES];
    let mut hashes = std::collections::BTreeMap::new();
    // Write in restore order, outside the timed release path.
    let start = Instant::now();
    for (i, _, n, k) in candidates.iter().take(count).rev() {
        ensure!((*n, *k) == (2560, 9728), "unexpected shape");
        m.weights.layers.lock(*i).down.copy_packed_weights(&mut buf)?;
        hashes.insert(*i, Sha256::digest(&buf));
        file.write_all(&buf)?;
    }
    file.sync_all()?;
    let total = count * BYTES;
    ensure!(file.metadata()?.len() == total as u64, "file length");
    let export_ms = start.elapsed().as_secs_f64()*1000.0;
    eprintln!("EXP12 mode={mode} matrices={count} bytes={total} export_sync_ms={:.3}",
              export_ms);
    let rounds: usize = std::env::var("RKNPU_RECLAIM_ROUNDS")
        .unwrap_or_else(|_| "1".into()).parse()?;
    ensure!((1..=100).contains(&rounds), "invalid RKNPU_RECLAIM_ROUNDS");
    let mut times = Vec::with_capacity(rounds);
    let mut free_sum = 0.0;
    let mut restore_sum = 0.0;
    // Same file, model, and in-memory digests across all cycles.
    for cycle in 1..=rounds {
        eprintln!("EXP12 cycle={cycle} rounds={rounds} pid={}", std::process::id());
        file.rewind()?;
        buf.fill(0);
        let mut removed = Vec::with_capacity(count);
        let before = memory("before")?;
        let start = Instant::now();
        for &(i, ref b, _, _) in candidates.iter().take(count) {
            let old = b.domain_live_bytes();
            m.weights.layers.lock(i).down.evict_packed_weights()?;
            let now = b.domain_live_bytes();
            ensure!(old.checked_sub(now) == Some(BYTES as u64), "release mismatch {i}");
            removed.push((i, b, old, now));
        }
        let free_ms = start.elapsed().as_secs_f64()*1000.0;
        std::thread::sleep(std::time::Duration::from_secs(10));
        if mode == "cold" {
            let rc = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
            ensure!(rc == 0, "fadvise failed {rc}");
        }
        // Mapping alone does not touch the file. Count pages before reading.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        ensure!(page > 0, "page size");
        let mut pages = vec![0u8; total.div_ceil(page as usize)];
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let rc = unsafe { libc::mincore(map.as_ptr() as *mut libc::c_void, total, pages.as_mut_ptr()) };
        ensure!(rc == 0, "mincore failed: {}", std::io::Error::last_os_error());
        drop(map);
        let resident = pages.iter().filter(|&&v| v & 1 != 0).count();
        let pct = 100.0 * resident as f64 / pages.len() as f64;
        let idle = memory("idle")?;
        eprintln!("EXP12 cached_pct={pct:.3} released_MiB={:.3} free_ms={free_ms:.3} unevictable_drop_MiB={:.3} available_gain_MiB={:.3}",
            total as f64/MIB as f64, (before.0-idle.0) as f64/1024.0, (idle.1-before.1) as f64/1024.0);
        let (mut read_ms, mut verify_ms, mut attach_ms) = (0.0, 0.0, 0.0);
        let start = Instant::now();
        for (i, b, old, now) in removed.into_iter().rev() {
            ensure!(b.domain_live_bytes() == now, "counter drift before {i}");
            let t = Instant::now();
            file.read_exact(&mut buf)?;
            read_ms += t.elapsed().as_secs_f64()*1000.0;
            let t = Instant::now();
            ensure!(Sha256::digest(&buf) == hashes[&i], "bad snapshot layer {i}");
            verify_ms += t.elapsed().as_secs_f64()*1000.0;
            let t = Instant::now();
            m.weights.layers.lock(i).down.restore_packed_weights(&buf)?;
            attach_ms += t.elapsed().as_secs_f64()*1000.0;
            ensure!(b.domain_live_bytes() == old, "counter drift after {i}");
        }
        let restore_ms = start.elapsed().as_secs_f64()*1000.0;
        eprintln!("EXP12 restore_total_ms={restore_ms:.3} read_ms={read_ms:.3} verify_ms={verify_ms:.3} attach_ms={attach_ms:.3}");
        memory("restored")?;
        let actual = probe(&mut m)?;
        ensure!(actual.len() == 5 && reference.len() == 5, "missing rows");
        for (x,y) in reference.iter().zip(&actual) { equal(x,y,"restored")?; }
        eprintln!("EXP12 logits PASS (5 rows, bit-exact)");
        ensure!(if mode == "cold" { pct <= 1.0 } else { pct >= 99.0 }, "cache state outside pilot threshold");
        times.push(restore_ms);
        free_sum += free_ms;
        restore_sum += restore_ms;
        eprintln!("EXP12 cycle_pass={cycle} restore_ms={restore_ms:.3} free_ms={free_ms:.3} cached_pct={pct:.3}");
    }
    times.sort_by(f64::total_cmp);
    let median = (times[(rounds-1)/2] + times[rounds/2]) / 2.0;
    let n = rounds as f64;
    // Excludes intentional sleeps, cache preparation and verification probes.
    eprintln!("EXP12 summary rounds={rounds} exports=1 median_restore_ms={median:.3} mean_restore_ms={:.3} mean_free_ms={:.3} amortized_export_free_restore_ms={:.3}",
        restore_sum/n, free_sum/n, (export_ms + free_sum + restore_sum)/n);
    eprintln!("EXP12 PASS mode={mode} target_MiB={target}");
    Ok(())
}

// EXP13: Adaptive reclamation while idle.
#[test]
#[ignore = "Requires exclusive RK3588 and mixed Qwen3-4B"]
fn w4_reclaim_on_idle_memory_pressure() -> Result<()> {
    run_idle_weight_reclaim(false)
}

// EXP13-B: the external workload owns pressure generation and teardown.
#[test]
#[ignore = "Requires exclusive RK3588 and a pressure controller"]
fn w4_reclaim_under_external_pressure() -> Result<()> {
    run_idle_weight_reclaim(true)
}

fn run_idle_weight_reclaim(external: bool) -> Result<()> {
    use sha2::{Digest, Sha256};
    use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
    use std::process::{Command, Stdio};
    use std::time::Duration;
    const MIB: f64 = 1048576.0;
    fn probe(m: &mut Dense) -> Result<Vec<Vec<f32>>> {
        m.reset()?;
        m.prepare(16)?;
        let input: Vec<u32> = (1000..1016).collect();
        let mut rows = vec![m.forward(&input)?.to_vec()];
        for id in [700, 701, 702, 703] {
            rows.push(m.forward(&[id])?.to_vec());
        }
        Ok(rows)
    }
    fn memory(tag: &str) -> Result<(i64, i64)> {
        let mem = std::fs::read_to_string("/proc/meminfo")?;
        let field = |key: &str| -> Result<i64> {
            Ok(mem.lines().find_map(|s| s.strip_prefix(key))
                .and_then(|s| s.split_whitespace().next())
                .with_context(|| format!("missing {key}"))?.parse()?)
        };
        let u = field("Unevictable:")?;
        let a = field("MemAvailable:")?;
        eprintln!("EXP13 {tag} unevictable_KiB={u} available_KiB={a} shmem_KiB={}", field("Shmem:")?);
        Ok((u, a))
    }

    let _lock = BoardLock::acquire()?;
    let cli = crate::cli::Cli::try_parse_from([
        "infer", "--ctx-size", "1024", "--npu-mask", "7", "run",
    ])?;
    let mut options = cli.model.options()?;
    crate::npu::configure_cpu(&mut options)?;
    let mut m = Dense::load(options)?;
    let reference = probe(&mut m)?;
    let control = probe(&mut m)?;
    for (x, y) in reference.iter().zip(&control) {
        equal(x, y, "unmodified control")?;
    }
    drop(control);

    // Drop all layer guards before locking a layer for removal.
    let candidates: Vec<_> = m.weights.layers.iter().enumerate()
        .filter_map(|(i, l)| l.down.w4_weight_info().map(|(b, n, k)| (i, b, n, k)))
        .collect();
    const BYTES: usize = 9728 * 2560 / 2;
    const TILE_KIB: i64 = (BYTES / 1024) as i64;
    ensure!(candidates.len() == 33, "expected 33 W4 down matrices");
    let mut file = tempfile::tempfile_in(std::env::var("RKNPU_IDLE_RECLAIM_CACHE_DIR")?)?;
    let mut buf = vec![0u8; BYTES];
    let mut hashes = std::collections::BTreeMap::new();
    let start = Instant::now();
    for (i, _, n, k) in candidates.iter().rev() {
        ensure!((*n, *k) == (2560, 9728), "unexpected shape");
        m.weights.layers.lock(*i).down.copy_packed_weights(&mut buf)?;
        hashes.insert(*i, Sha256::digest(&buf));
        file.write_all(&buf)?;
    }
    file.sync_all()?;
    ensure!(file.metadata()?.len() == (candidates.len()*BYTES) as u64, "snapshot length");
    eprintln!("EXP13 ready exports=1 export_ms={:.3}", start.elapsed().as_secs_f64()*1000.0);

    fn psi() -> Result<u64> {
        let raw = std::fs::read_to_string("/proc/pressure/memory")?;
        Ok(raw.lines().find(|l| l.starts_with("some ")).context("PSI some")?
            .split_whitespace().find_map(|v| v.strip_prefix("total="))
            .context("PSI total")?.parse()?)
    }

    if external {
        let dir = std::path::PathBuf::from(std::env::var("RKNPU_PRESSURE_DIR")?);
        let mode = std::env::var("RKNPU_RECLAIM_POLICY")?;
        ensure!(matches!(mode.as_str(), "baseline" | "adaptive"), "invalid policy");
        use crate::npu::{
            RK_NPU_RECLAIM_START_MARGIN_MIB,
            RK_NPU_RECLAIM_RESTORE_RESERVE_MIB,
            RK_NPU_RECLAIM_TIMEOUT_S,
        };

        const KIB_PER_MIB: i64 = 1024;

        let (low, high) = crate::engine::reclaim_watermarks()?;

        let low = i64::try_from(low)? * KIB_PER_MIB;
        let high = i64::try_from(high)? * KIB_PER_MIB;
        let done = dir.join("pressure.done");
        let abort = dir.join("pressure.abort");
        ensure!(!done.try_exists()? && !abort.try_exists()?, "stale control files");
        let mut removed = Vec::with_capacity(candidates.len());
        let mut below = 0;
        let mut free_ms = 0.0;
        let (_, base) = memory("baseline")?;
        ensure!(base > high + i64::from(RK_NPU_RECLAIM_START_MARGIN_MIB) * KIB_PER_MIB, "insufficient headroom");
        let mut minimum = base;
        let start = Instant::now();
        let p0 = psi()?;
        eprintln!("EXP13B ready policy={mode} low_KiB={low} high_KiB={high} available_KiB={base}");
        std::fs::File::create_new(dir.join("model.ready"))?;
        loop {
            ensure!(!abort.try_exists()?, "pressure aborted");
            if done.try_exists()? { break; }
            ensure!(start.elapsed() < Duration::from_secs(u64::from(RK_NPU_RECLAIM_TIMEOUT_S)), "pressure timeout");
            std::thread::sleep(Duration::from_millis(u64::from(crate::npu::RK_NPU_RECLAIM_SAMPLE_MS)));
            let raw = std::fs::read_to_string("/proc/meminfo")?;
            let avail = raw.lines().find_map(|l| l.strip_prefix("MemAvailable:"))
                .and_then(|v| v.split_whitespace().next()).context("missing MemAvailable")?
                .parse::<i64>()?;
            minimum = minimum.min(avail);
            let Some(target) = crate::engine::reclaim_target(
                &mut below,
                u64::try_from(avail)?,
                u64::try_from(low)?,
                u64::try_from(high)?,
            ) else {
                continue;
            };

            if removed.len() == candidates.len() {
                continue;
            }

            let count = usize::try_from(
                target.div_ceil(u64::try_from(TILE_KIB)?)
            )?.min(candidates.len() - removed.len());
            if done.try_exists()? || abort.try_exists()? { continue; }
            let t = Instant::now();
            if mode == "adaptive" {
                for &(i, ref b, _, _) in candidates.iter().skip(removed.len()).take(count) {
                    let old = b.domain_live_bytes();
                    m.weights.layers.lock(i).down.evict_packed_weights()?;
                    let now = b.domain_live_bytes();
                    ensure!(old.checked_sub(now) == Some(BYTES as u64), "release mismatch layer {i}");
                    removed.push((i, b, old, now));
                }
                free_ms += t.elapsed().as_secs_f64() * 1000.0;
            }
            eprintln!("EXP13B trigger elapsed_ms={} available_KiB={avail} requested={count} evicted={}",
                start.elapsed().as_millis(), removed.len());
        }
        let count = removed.len();
        let stall = psi()?.saturating_sub(p0);
        eprintln!("EXP13B policy={mode} min_available_KiB={minimum} psi_some_us={stall} matrices={count} released_MiB={:.3} free_ms={free_ms:.3}",
            (count * BYTES) as f64 / MIB);
        let (_, available) = memory("after_pressure")?;
        ensure!(available > i64::from(RK_NPU_RECLAIM_RESTORE_RESERVE_MIB) * KIB_PER_MIB + count as i64 * TILE_KIB, "insufficient restore headroom");
        let resume = Instant::now();
        if count > 0 {
            file.seek(SeekFrom::Start(((candidates.len() - count) * BYTES) as u64))?;
            for (i, b, old, now) in removed.into_iter().rev() {
                ensure!(b.domain_live_bytes() == now, "counter drift before {i}");
                file.read_exact(&mut buf)?;
                ensure!(Sha256::digest(&buf) == hashes[&i], "bad snapshot layer {i}");
                m.weights.layers.lock(i).down.restore_packed_weights(&buf)?;
                ensure!(b.domain_live_bytes() == old, "counter drift after {i}");
            }
        }
        let restore_ms = resume.elapsed().as_secs_f64() * 1000.0;
        m.reset()?;
        m.prepare(16)?;
        let input: Vec<u32> = (1000..1016).collect();
        let first = m.forward(&input)?;
        let resume_to_logits_ms = resume.elapsed().as_secs_f64() * 1000.0;
        ensure!(reference.len() == 5, "missing reference");
        equal(&reference[0], first, "first logits")?;
        for (row, id) in [700, 701, 702, 703].into_iter().enumerate() {
            equal(&reference[row + 1], m.forward(&[id])?, "decode logits")?;
        }
        eprintln!("EXP13B PASS policy={mode} restore_ms={restore_ms:.3} resume_to_logits_ms={resume_to_logits_ms:.3} logits=PASS");
        return Ok(());
    }

    // The independent process signals allocation completion, never a reclaim size.
    // Closing the parent pipe also releases its memory on any early return.
    const HOLD: &str = r#"
import mmap, sys
size = int(sys.argv[1]) * 1048576
assert 0 < size <= 512 * 1048576
buf = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
for offset in range(0, size, mmap.PAGESIZE):
    buf[offset] = 127
print("READY", flush=True)
sys.stdin.buffer.read(1)
buf.close()
"#;
    let mut previous = 0;
    for load in [128usize, 384, 512] {
        buf.fill(0);
        std::thread::sleep(Duration::from_secs(1));
        let base = memory("baseline")?.1;
        ensure!(base > 4096*1024, "insufficient headroom for pilot");
        let low = base - 256*1024;
        let high = base - 192*1024;
        let p0 = psi()?;
        let mut child = Command::new("python3").args(["-I", "-c", HOLD])
            .arg(load.to_string()).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
        let mut line = String::new();
        BufReader::new(child.stdout.take().context("child output")?).read_line(&mut line)?;
        ensure!(line.trim() == "READY", "allocation failed");
        let detection = Instant::now();
        let mut below = 0;
        let mut sample = (0, 0);
        // Monitor a bounded idle interval. No forward is allowed during detach.
        for _ in 0..10 {
            std::thread::sleep(Duration::from_millis(u64::from(crate::npu::RK_NPU_RECLAIM_SAMPLE_MS)));
            sample = memory("sample")?;
            below = if sample.1 < low { below+1 } else { 0 };
            if below == crate::npu::RK_NPU_RECLAIM_LOW_SAMPLES { break; }
        }
        let detect_ms = detection.elapsed().as_secs_f64()*1000.0;
        let deficit = if below == crate::npu::RK_NPU_RECLAIM_LOW_SAMPLES { high - sample.1 } else { 0 };
        let count = (((deficit + TILE_KIB-1) / TILE_KIB) as usize).min(candidates.len());
        let mut removed = Vec::with_capacity(count);
        let t = Instant::now();
        for &(i, ref b, _, _) in candidates.iter().take(count) {
            let old = b.domain_live_bytes();
            m.weights.layers.lock(i).down.evict_packed_weights()?;
            let now = b.domain_live_bytes();
            ensure!(old.checked_sub(now)==Some(BYTES as u64), "release mismatch layer {i}");
            removed.push((i, b, old, now));
        }
        let free_ms = t.elapsed().as_secs_f64()*1000.0;
        std::thread::sleep(Duration::from_millis(500));
        let held = memory("held")?;
        ensure!(child.try_wait()?.is_none(), "pressure child exited early");
        let stall = psi()?.saturating_sub(p0);
        eprintln!("EXP13 load_MiB={load} low_KiB={low} high_KiB={high} deficit_MiB={:.3} matrices={count} released_MiB={:.3} unevictable_drop_MiB={:.3} available_gain_MiB={:.3} detect_ms={detect_ms:.3} free_ms={free_ms:.3} psi_some_us={stall}",
            deficit as f64/1024.0, (count*BYTES) as f64/MIB,
            (sample.0-held.0) as f64/1024.0, (held.1-sample.1) as f64/1024.0);
        drop(child.stdin.take());
        ensure!(child.wait()?.success(), "pressure release failed");
        // Selected matrices are a prefix. The file stores all layers in reverse.
        let t = Instant::now();
        file.seek(SeekFrom::Start(((candidates.len()-count)*BYTES) as u64))?;
        for (i, b, old, now) in removed.into_iter().rev() {
            ensure!(b.domain_live_bytes()==now, "counter drift before {i}");
            file.read_exact(&mut buf)?;
            ensure!(Sha256::digest(&buf)==hashes[&i], "bad snapshot layer {i}");
            m.weights.layers.lock(i).down.restore_packed_weights(&buf)?;
            ensure!(b.domain_live_bytes()==old, "counter drift after {i}");
        }
        let restore_ms = t.elapsed().as_secs_f64()*1000.0;
        let actual = probe(&mut m)?;
        ensure!(actual.len()==5 && reference.len()==5, "missing rows");
        for (x,y) in reference.iter().zip(&actual) { equal(x,y,"restored")?; }
        eprintln!("EXP13 load_MiB={load} restore_ms={restore_ms:.3} logits=PASS");
        ensure!(if load==128 { count==0 } else { count>previous },
                "unexpected trigger or non-increasing release; inspect samples");
        previous=count;
    }
    eprintln!("EXP13 PASS");
    Ok(())
}

#[test]
fn w4_snapshot_rejects_corruption_and_short_read() -> Result<()> {
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::FileExt;

    let file = tempfile::tempfile()?;
    let original = b"packed";
    let offset = 7;

    file.write_all_at(original, offset)?;

    let entry = PackedEntry {
        layer: 0,
        offset,
        bytes: original.len() as u64,
        digest: Sha256::digest(original).into(),
    };

    let cache = PackedCache {
        file,
        entries: vec![entry],
        detached: 1,
        failed: false,
    };

    let mut buf = Vec::new();

    cache.read_entry(0, &mut buf)?;
    assert_eq!(buf.as_slice(), original);

    // Corrupted payload must be rejected.
    cache.file.write_all_at(b"x", offset)?;
    assert!(cache.read_entry(0, &mut buf).is_err());

    // Truncated snapshot must be rejected.
    cache.file.set_len(offset)?;
    assert!(cache.read_entry(0, &mut buf).is_err());

    // A repaired snapshot must remain usable.
    cache.file.write_all_at(original, offset)?;
    cache.read_entry(0, &mut buf)?;

    assert_eq!(buf.as_slice(), original);

    Ok(())
}

#[test]
#[ignore = "Requires exclusive RK3588 and mixed Qwen3-4B"]
fn w4_reclaim_live_decode() -> Result<()> {
    use std::os::unix::fs::FileExt;

    let _lock = BoardLock::acquire()?;

    let cli = crate::cli::Cli::try_parse_from([
        "infer",
        "--ctx-size", "1024",
        "--npu-mask", "7",
        "run",
    ])?;

    let mut options = cli.model.options()?;
    crate::npu::configure_cpu(&mut options)?;

    let mut m = Dense::load(options)?;

    let dir = std::path::PathBuf::from(
        std::env::var("RKNPU_RECLAIM_DIR")?
    );

    const MIB: f64 = 1048576.0;

    // Prepare reusable snapshots.
    let start = Instant::now();

    m.prepare_reclaim(&dir)?;

    let total = m.reclaimable_bytes();

    ensure!(total > 0, "no reclaimable weights");
    ensure!(m.reclaim_memory(0)? == 0, "zero request");

    eprintln!(
        "W4 snapshot PASS capacity_MiB={:.3} prepare_ms={:.3}",
        total as f64 / MIB,
        start.elapsed().as_secs_f64() * 1000.0
    );

    // Reference execution without reclamation.
    let prompt: Vec<u32> = (1000..1016).collect();

    m.prepare(prompt.len())?;

    let reference = m.forward(&prompt)?.to_vec();
    let next = m.forward(&[700])?.to_vec();
    let last = m.forward(&[701])?.to_vec();

    eprintln!("W4 reference PASS");

    // Start the experimental execution.
    m.reset()?;
    m.prepare(prompt.len())?;

    equal(
        &reference,
        m.forward(&prompt)?,
        "prefill"
    )?;

    let position = m.position();

    ensure!(
        position == prompt.len(),
        "unexpected prefill position"
    );

    eprintln!("W4 prefill PASS position={position}");

    // Reclaim one complete matrix.
    let first = m.reclaim_memory(1)?;

    ensure!(
        first > 0 && first < total,
        "invalid partial release"
    );

    ensure!(
        m.reclaimable_bytes() == total - first,
        "incorrect remaining capacity"
    );

    ensure!(
        m.position() == position,
        "position changed during reclamation"
    );

    eprintln!(
        "W4 partial reclaim PASS released_MiB={:.3}",
        first as f64 / MIB
    );

    // Corrupt one byte in the temporary snapshot.
    let cache = m.packed_cache.as_ref().unwrap();
    let offset = cache.entries[0].offset;

    let mut original = [0u8];

    cache.file.read_exact_at(&mut original, offset)?;

    cache.file.write_all_at(
        &[original[0] ^ 1],
        offset
    )?;

    let error = m.forward(&[700])
        .expect_err("corrupted snapshot was accepted");

    ensure!(
        format!("{error:#}").contains("corrupt W4 snapshot"),
        "unexpected restore error: {error:#}"
    );

    ensure!(
        m.position() == position,
        "failed restore changed position"
    );

    ensure!(
        m.reclaimable_bytes() == total - first,
        "failed restore changed capacity"
    );

    eprintln!("W4 corruption rejection PASS");

    // Repair the snapshot and retry with the original KV cache.
    m.packed_cache
        .as_ref()
        .unwrap()
        .file
        .write_all_at(&original, offset)?;

    let start = Instant::now();

    equal(
        &next,
        m.forward(&[700])?,
        "automatic restore with live KV"
    )?;

    ensure!(
        m.position() == position + 1,
        "incorrect decode position"
    );

    ensure!(
        m.reclaimable_bytes() == total,
        "incomplete automatic restore"
    );

    eprintln!(
        "W4 automatic restore PASS position={} resume_to_logits_ms={:.3}",
        m.position(),
        start.elapsed().as_secs_f64() * 1000.0
    );

    // Reclaim all remaining eligible matrices.
    let start = Instant::now();

    let released = m.reclaim_memory(u64::MAX)?;

    ensure!(released == total, "incomplete release");
    ensure!(m.reclaimable_bytes() == 0, "capacity not empty");
    ensure!(m.reclaim_memory(1)? == 0, "double release");

    ensure!(
        m.position() == position + 1,
        "full release changed position"
    );

    eprintln!(
        "W4 full reclaim PASS released_MiB={:.3} free_ms={:.3}",
        released as f64 / MIB,
        start.elapsed().as_secs_f64() * 1000.0
    );

    // Explicit restoration must be idempotent.
    let start = Instant::now();

    ensure!(
        m.restore_memory()? == total,
        "incomplete explicit restore"
    );

    ensure!(
        m.restore_memory()? == 0,
        "double restoration"
    );

    ensure!(
        m.reclaimable_bytes() == total,
        "incorrect restored capacity"
    );

    eprintln!(
        "W4 explicit restore PASS restore_ms={:.3}",
        start.elapsed().as_secs_f64() * 1000.0
    );

    // Continue decoding without resetting the model.
    equal(
        &last,
        m.forward(&[701])?,
        "decode after full restoration"
    )?;

    ensure!(
        m.position() == position + 2,
        "incorrect final position"
    );

    eprintln!(
        "W4 live decode PASS position={} logits=bit-exact",
        m.position()
    );

    Ok(())
}
