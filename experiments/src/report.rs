use std::fmt;
use std::io::{self, Write};
use std::time::Duration;

use crate::runner::{Evaluation, RunResult};

const ENFORCEMENT: &str = "Linux setrlimit RLIMIT_AS (virtual address space)";

pub struct RunLabel<'a> {
    pub task: &'a str,
    pub variant: &'a str,
    pub starting_language: &'a str,
    pub limit_bytes: u64,
    pub limit_ms: u64,
    pub per_phase_peak: bool,
    pub train_rows: usize,
    pub clean_rows: Option<usize>,
    pub test_rows: Option<usize>,
}

pub fn heading() {
    eprintln!("RAM enforcement: {ENFORCEMENT}. Peak RAM is Linux VmHWM (resident bytes).");
    eprintln!("Task / configuration | Train error | Clean/test error | Cost | Time | Peak RAM | Stop reason");
}

pub fn emit(out: &mut impl Write, label: RunLabel<'_>, run: &RunResult) -> io::Result<()> {
    let clean_test = match (&run.clean, &run.test) {
        (Some(clean), Some(test)) => format!("{}/{}", clean.error, test.error),
        (Some(clean), None) => format!("clean {}", clean.error),
        (None, Some(test)) => format!("test {}", test.error),
        (None, None) => "–".into(),
    };
    eprintln!(
        "{} / {} / {} | {} → {} | {} | {} → {} | {:.3} ms | {:.2} MiB | {}",
        label.task,
        label.variant,
        label.starting_language,
        run.initial_error,
        run.final_error,
        clean_test,
        run.initial_cost,
        run.final_cost,
        ms(run.elapsed),
        run.peak_rss_bytes as f64 / crate::MIB as f64,
        run.stop_reason,
    );
    for output in &run.outputs {
        eprintln!("  bit {} = {}", output.bit, output.program);
        for definition in &output.definitions {
            let source = if definition.inherited {
                " inherited"
            } else {
                ""
            };
            eprintln!(
                "    op{}{} = {}",
                definition.operation, source, definition.body
            );
        }
    }

    write!(
        out,
        concat!(
            "{{\"task\":{},\"variant\":{},\"starting_language\":{},",
            "\"ram_limit_bytes\":{},\"time_limit_ms\":{},\"enforcement\":{},",
            "\"per_phase_rss_peak\":{},\"peak_rss_bytes\":{},\"elapsed_ms\":{},\"stop_reason\":{},",
            "\"train_rows\":{},\"clean_rows\":{},\"test_rows\":{},",
            "\"initial_error\":{},\"final_error\":{},\"initial_cost\":{},\"final_cost\":{},",
            "\"first_zero_ms\":{},\"irreducible_error\":{},"
        ),
        Quoted(label.task),
        Quoted(label.variant),
        Quoted(label.starting_language),
        label.limit_bytes,
        label.limit_ms,
        Quoted(ENFORCEMENT),
        label.per_phase_peak,
        run.peak_rss_bytes,
        ms(run.elapsed),
        Quoted(run.stop_reason),
        label.train_rows,
        optional(label.clean_rows),
        optional(label.test_rows),
        run.initial_error,
        run.final_error,
        run.initial_cost,
        run.final_cost,
        optional(run.first_zero.map(ms)),
        optional(run.irreducible_error),
    )?;
    write!(out, "\"train\":")?;
    evaluation(out, Some(&run.train))?;
    write!(out, ",\"clean\":")?;
    evaluation(out, run.clean.as_ref())?;
    write!(out, ",\"test\":")?;
    evaluation(out, run.test.as_ref())?;

    let m = &run.metrics;
    write!(
        out,
        concat!(
            ",\"metrics\":{{\"compose_attempts\":{},\"compose_discoveries\":{},",
            "\"compose_duplicates\":{},\"semantic_signatures\":{},",
            "\"replacement_attempts\":{},\"improving_replacements\":{},",
            "\"root_attempts\":{},\"non_root_attempts\":{},",
            "\"root_replacements\":{},\"non_root_replacements\":{},",
            "\"abstract_attempts\":{},\"semantic_rejections\":{},\"acquired_definitions\":{},",
            "\"acquired_applications\":{},\"acquired_discoveries\":{},",
            "\"inherited_applications\":{},\"inherited_discoveries\":{},",
            "\"compose_ms\":{},\"replace_ms\":{},\"abstract_ms\":{}}}"
        ),
        m.compose_attempts,
        m.compose_discoveries,
        m.compose_duplicates,
        m.semantic_signatures,
        m.replacement_attempts,
        m.improving_replacements,
        m.root_attempts,
        m.non_root_attempts,
        m.root_replacements,
        m.non_root_replacements,
        m.abstract_attempts,
        m.abstract_attempts - m.acquired_definitions,
        m.acquired_definitions,
        m.acquired_applications,
        m.acquired_discoveries,
        m.inherited_applications,
        m.inherited_discoveries,
        ms(m.compose_time),
        ms(m.replace_time),
        ms(m.abstract_time),
    )?;

    write!(out, ",\"outputs\":[")?;
    for (i, output) in run.outputs.iter().enumerate() {
        comma(out, i)?;
        write!(
            out,
            "{{\"bit\":{},\"program\":{},\"best_discovery_error\":{},\"first_elementary_ms\":{},\"first_composite_join_ms\":{},\"incumbent_acquired_nodes\":{},\"definitions\":[",
            output.bit,
            Quoted(&output.program),
            output.best_discovery_error,
            optional(output.first_elementary.map(ms)),
            optional(output.first_join.map(ms)),
            output.incumbent_acquired_nodes,
        )?;
        for (j, def) in output.definitions.iter().enumerate() {
            comma(out, j)?;
            write!(
                out,
                "{{\"operation\":{},\"inherited\":{},\"body\":{}}}",
                def.operation,
                def.inherited,
                Quoted(&def.body),
            )?;
        }
        write!(out, "]}}")?;
    }

    write!(out, "],\"operations\":[")?;
    for (i, op) in run.operations.iter().enumerate() {
        comma(out, i)?;
        write!(
            out,
            concat!(
                "{{\"bit\":{},\"operation\":{},\"name\":{},\"attempts\":{},",
                "\"frontier\":{},\"new_nodes\":{},\"acquired\":{},\"inherited\":{}}}"
            ),
            op.bit,
            op.operation,
            Quoted(&op.name),
            op.attempts,
            op.frontier,
            op.new_nodes,
            op.acquired,
            op.inherited,
        )?;
    }

    write!(out, "],\"trace\":[")?;
    for (i, event) in run.trace.iter().enumerate() {
        comma(out, i)?;
        write!(
            out,
            "{{\"ms\":{},\"bit\":{},\"error\":{},\"cost\":{},\"kind\":{},\"detail\":{}}}",
            ms(event.elapsed),
            optional(event.bit),
            event.error,
            event.cost,
            Quoted(event.kind),
            Quoted(&event.detail),
        )?;
    }
    writeln!(out, "]}}")?;
    out.flush()
}

pub fn worker_failure(
    out: &mut impl Write,
    task: &str,
    variant: &str,
    status: &str,
) -> io::Result<()> {
    eprintln!("{task} / {variant} | – | – | – | – | – | worker exit ({status})");
    writeln!(
        out,
        "{{\"task\":{},\"variant\":{},\"stop_reason\":\"worker_exit\",\"status\":{}}}",
        Quoted(task),
        Quoted(variant),
        Quoted(status),
    )
}

fn evaluation(out: &mut impl Write, result: Option<&Evaluation>) -> io::Result<()> {
    if let Some(result) = result {
        write!(
            out,
            "{{\"error\":{},\"mae\":{},\"exact_accuracy\":{}}}",
            result.error,
            optional(result.mae),
            optional(result.exact_accuracy),
        )
    } else {
        write!(out, "null")
    }
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn optional<T: fmt::Display>(value: Option<T>) -> impl fmt::Display {
    struct Optional<T>(Option<T>);
    impl<T: fmt::Display> fmt::Display for Optional<T> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match &self.0 {
                Some(value) => value.fmt(f),
                None => f.write_str("null"),
            }
        }
    }
    Optional(value)
}

fn comma(out: &mut impl Write, index: usize) -> io::Result<()> {
    if index != 0 {
        out.write_all(b",")?;
    }
    Ok(())
}

struct Quoted<'a>(&'a str);

impl fmt::Display for Quoted<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use fmt::Write;
        f.write_char('"')?;
        for character in self.0.chars() {
            match character {
                '"' => f.write_str("\\\"")?,
                '\\' => f.write_str("\\\\")?,
                '\n' => f.write_str("\\n")?,
                '\r' => f.write_str("\\r")?,
                '\t' => f.write_str("\\t")?,
                c if c <= '\u{1f}' => write!(f, "\\u{:04x}", u32::from(c))?,
                c => f.write_char(c)?,
            }
        }
        f.write_char('"')
    }
}
