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

#[test]
#[ignore = "EXP08 requires exclusive RK3588 and mixed Qwen3-4B"]
fn exp08_single_down() -> Result<()> {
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
        .find_map(|(i,l)| l.down.exp08_info().map(|x| (i,x)))
        .context("no W4 down projection")?;
    let name = format!("model.layers.{i}.mlp.down_proj");
    eprintln!("EXP08 pid={} name={name} domain={} n={n} k={k}", std::process::id(),backend.domain_id());
    let reference = probe(&mut m)?;
    let control = probe(&mut m)?;
    for (x,y) in reference.iter().zip(&control) { equal(x,y,"unmodified control")?; }
    eprintln!("EXP08 control PASS");
    let before = snapshot("before",&backend)?;
    let t = Instant::now();
    m.weights.layers.lock(i).down.exp08_remove()?;
    let free_ms = t.elapsed().as_secs_f64()*1000.;
    let removed = snapshot("removed",&backend)?;
    std::thread::sleep(std::time::Duration::from_secs(10));
    let idle = snapshot("idle",&backend)?;
    let t = Instant::now();
    let matrix = m.loader.load(&name,n,k)?;
    let load_ms = t.elapsed().as_secs_f64()*1000.;
    m.weights.layers.lock(i).down.exp08_restore(matrix)?;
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

#[test]
#[ignore = "EXP09 requires exclusive RK3588 and mixed Qwen3-4B"]
fn exp09_batch_down() -> Result<()> {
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

    let target: u64 = std::env::var("EXP09_MIB").unwrap_or_else(|_| "64".into()).parse()?;
    ensure!(matches!(target, 64 | 128 | 256 | 384), "invalid EXP09_MIB");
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
        equal(x, y, "EXP09 unmodified control")?;
    }
    drop(control);

    // Drop all layer guards before locking a layer for removal.
    let candidates: Vec<_> = m.weights.layers.iter().enumerate()
        .filter_map(|(i, l)| l.down.exp08_info().map(|(b, n, k)| (i, b, n, k)))
        .collect();
    eprintln!("EXP09 control PASS target_MiB={target} candidates={}", candidates.len());
    ensure!(!candidates.is_empty(), "no W4 down projections");
    let mut removed = Vec::with_capacity(candidates.len());
    let mut freed = 0u64;
    let before = memory("before")?;
    let start = Instant::now();
    for (i, b, n, k) in candidates {
        let old = b.domain_live_bytes();
        m.weights.layers.lock(i).down.exp08_remove()?;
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
        m.weights.layers.lock(i).down.exp08_restore(matrix)
            .with_context(|| format!("restore {name}"))?;
        ensure!(b.domain_live_bytes() == old, "layer {i}: accounting drift after reload");
    }
    let restore_ms = start.elapsed().as_secs_f64() * 1000.0;
    eprintln!("EXP09 restore_total_ms={restore_ms:.3} read_unpack_ms={read_ms:.3}");
    memory("restored")?;
    let actual = probe(&mut m)?;
    ensure!(reference.len() == 5 && actual.len() == 5, "missing probe rows");
    for (x, y) in reference.iter().zip(&actual) {
        equal(x, y, "EXP09 after restore")?;
    }
    eprintln!("EXP09 logits PASS (5 rows, bit-exact)");
    ensure!(freed >= target * MIB, "W4 down projections exhausted below target");
    eprintln!("EXP09 PASS target_MiB={target}");
    Ok(())
}
