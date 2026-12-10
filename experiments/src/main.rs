mod report;
mod runner;
mod tasks;

use std::env;
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::os::raw::{c_int, c_ulong};
use std::path::PathBuf;
use std::process::{Command, ExitCode, Stdio};
use std::time::Duration;

use rca::language::Language;
use rca::learner::LearnerOptions;

const MIB: u64 = 1024 * 1024;
const RLIMIT_AS: c_int = 9; // Linux resource number.
const USAGE: &str = "rca-experiments [--task ID] [--ram-mib N] [--time-ms N] [--output PATH]
Runs the complete suite by default. Use F01 for both regression variants or L01 for all transfer comparisons.";

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Copy)]
enum Variant {
    Full,
    NoAbstract,
    RootOnly,
}

impl Variant {
    const ALL: [Self; 3] = [Self::Full, Self::NoAbstract, Self::RootOnly];

    fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::NoAbstract => "no-abstract",
            Self::RootOnly => "root-only",
        }
    }

    fn options(self) -> LearnerOptions {
        LearnerOptions {
            abstract_enabled: !matches!(self, Self::NoAbstract),
            root_only_replace: matches!(self, Self::RootOnly),
        }
    }
}

struct Config {
    ram_mib: u64,
    time_ms: u64,
    task: Option<String>,
    output: PathBuf,
    worker: Option<String>,
    variant: Variant,
}

impl Config {
    fn parse() -> Result<Option<Self>> {
        let mut config = Self {
            ram_mib: 100,
            time_ms: 100,
            task: None,
            output: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("results.jsonl"),
            worker: None,
            variant: Variant::Full,
        };
        let mut args = env::args().skip(1);
        while let Some(flag) = args.next() {
            if flag == "--help" || flag == "-h" {
                println!("{USAGE}");
                return Ok(None);
            }
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {flag}"))?;
            match flag.as_str() {
                "--ram-mib" => config.ram_mib = value.parse()?,
                "--time-ms" => config.time_ms = value.parse()?,
                "--task" => config.task = Some(value),
                "--output" => config.output = value.into(),
                "--worker" => config.worker = Some(value),
                "--variant" => {
                    config.variant = Variant::ALL
                        .into_iter()
                        .find(|variant| variant.name() == value)
                        .ok_or("unknown variant")?;
                }
                _ => return Err(format!("unknown option {flag}").into()),
            }
        }
        if config.ram_mib == 0 || config.ram_mib.checked_mul(MIB).is_none() {
            return Err("RAM limit must be a positive number of whole MiB".into());
        }
        if std::time::Instant::now()
            .checked_add(Duration::from_millis(config.time_ms))
            .is_none()
        {
            return Err("time limit is too large".into());
        }
        Ok(Some(config))
    }
}

fn main() -> ExitCode {
    match entry() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn entry() -> Result<()> {
    let Some(config) = Config::parse()? else {
        return Ok(());
    };
    match config.worker.as_deref() {
        Some(id) => run_worker(&config, id),
        None => run_suite(&config),
    }
}

fn run_suite(config: &Config) -> Result<()> {
    let mut jobs = Vec::new();
    let requested = config.task.as_deref();
    for task in tasks::standard() {
        if requested.is_none()
            || requested == Some(task.id)
            || (requested == Some("F01") && task.id.starts_with("F01-"))
        {
            jobs.push((task.id, Variant::Full));
            if matches!(task.id, "B02" | "B04" | "G01") {
                jobs.push((task.id, Variant::NoAbstract));
                jobs.push((task.id, Variant::RootOnly));
            }
        }
    }
    if requested.is_none() || requested == Some("L01") {
        for variant in Variant::ALL {
            jobs.push(("L01-fresh", variant));
        }
        jobs.push(("L01-transfer", Variant::Full));
    }
    if jobs.is_empty() {
        return Err(format!("unknown task {}", requested.unwrap_or_default()).into());
    }

    let executable = env::current_exe()?;
    let mut records = BufWriter::new(File::create(&config.output)?);
    report::heading();
    let mut failures = 0;
    for (task, variant) in jobs {
        let output = Command::new(&executable)
            .args(["--worker", task, "--variant", variant.name()])
            .args(["--ram-mib", &config.ram_mib.to_string()])
            .args(["--time-ms", &config.time_ms.to_string()])
            .stderr(Stdio::inherit())
            .output()
            .map_err(|error| format!("could not launch the experiment worker: {error}"))?;
        records.write_all(&output.stdout)?;
        if !output.status.success() {
            failures += 1;
            report::worker_failure(
                &mut records,
                task,
                variant.name(),
                &output.status.to_string(),
            )?;
        }
        records.flush()?;
    }
    eprintln!(
        "Detailed results and traces written to {}",
        config.output.display()
    );
    if failures != 0 {
        return Err(
            format!("{failures} worker(s) exited before completing their assigned runs").into(),
        );
    }
    Ok(())
}

fn run_worker(config: &Config, id: &str) -> Result<()> {
    let language = Language::new();
    if id == "L01-transfer" {
        let [first, second, third] = tasks::transfer();
        let language = run_phase(config, &first, Variant::Full, "fresh", language)?;
        let language = run_phase(config, &second, Variant::Full, "transferred", language)?;
        // Hold the T1/T2 language fixed so T3 only varies the requested mechanism.
        for variant in Variant::ALL {
            run_phase(config, &third, variant, "transferred", language.clone())?;
        }
    } else {
        let task = if id == "L01-fresh" {
            let [_, _, task] = tasks::transfer();
            task
        } else {
            tasks::standard()
                .into_iter()
                .find(|task| task.id == id)
                .ok_or_else(|| format!("unknown worker task {id}"))?
        };
        run_phase(config, &task, config.variant, "fresh", language)?;
    }
    Ok(())
}

fn run_phase(
    config: &Config,
    task: &tasks::Task,
    variant: Variant,
    starting_language: &'static str,
    language: Language,
) -> Result<Language> {
    let per_phase_peak = fs::write("/proc/self/clear_refs", "5\n").is_ok();
    let original_limit = set_learning_limit(config.ram_mib * MIB)?;
    let (result, developed) = runner::run(
        task,
        language,
        variant.options(),
        Duration::from_millis(config.time_ms),
        || finish_learning_memory(original_limit),
    )?;
    report::emit(
        &mut io::stdout().lock(),
        report::RunLabel {
            task: task.id,
            variant: variant.name(),
            starting_language,
            limit_bytes: config.ram_mib * MIB,
            limit_ms: config.time_ms,
            per_phase_peak,
            train_rows: task.train.rows.len(),
            clean_rows: task.clean.as_ref().map(|data| data.rows.len()),
            test_rows: task.test.as_ref().map(|data| data.rows.len()),
        },
        &result,
    )?;
    Ok(developed)
}

fn finish_learning_memory(original_limit: ResourceLimit) -> io::Result<u64> {
    // Read the high-water mark before external evaluation or report generation.
    let peak = process_memory_bytes("VmHWM:");
    change_address_space_limit(&original_limit)?;
    peak
}

fn process_memory_bytes(field: &str) -> io::Result<u64> {
    let mut status = [0; 8192];
    let bytes = File::open("/proc/self/status")?
        .take(status.len() as u64)
        .read(&mut status)?;
    std::str::from_utf8(&status[..bytes])
        .map_err(io::Error::other)?
        .lines()
        .find_map(|line| line.strip_prefix(field))
        .and_then(|value| value.split_whitespace().next())
        .and_then(|value| value.parse::<u64>().ok())
        .map(|kib| kib * 1024)
        .ok_or_else(|| io::Error::other(format!("Linux /proc status has no {field} field")))
}

#[derive(Clone, Copy)]
#[repr(C)]
struct ResourceLimit {
    soft: c_ulong,
    hard: c_ulong,
}

unsafe extern "C" {
    fn getrlimit(resource: c_int, limit: *mut ResourceLimit) -> c_int;
    fn setrlimit(resource: c_int, limit: *const ResourceLimit) -> c_int;
}

fn set_learning_limit(bytes: u64) -> io::Result<ResourceLimit> {
    if process_memory_bytes("VmSize:")? > bytes {
        return Err(io::Error::other(
            "RAM limit is below the worker's existing virtual address space",
        ));
    }
    let mut original = ResourceLimit { soft: 0, hard: 0 };
    // The process limit uses Linux's struct rlimit ABI.
    if unsafe { getrlimit(RLIMIT_AS, &mut original) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let soft = bytes as c_ulong;
    if u128::from(soft) != u128::from(bytes) || soft > original.soft {
        return Err(io::Error::other(
            "requested RLIMIT_AS exceeds the inherited limit",
        ));
    }
    change_address_space_limit(&ResourceLimit { soft, ..original })?;
    Ok(original)
}

fn change_address_space_limit(limit: &ResourceLimit) -> io::Result<()> {
    // The pointer is valid for the duration of this synchronous syscall.
    if unsafe { setrlimit(RLIMIT_AS, limit) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}
