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
