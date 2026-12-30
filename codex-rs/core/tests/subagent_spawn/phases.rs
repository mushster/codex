//! Correlate the controller's successful-spawn measurements with child POSTs.
//! The subscriber is process-wide because spawn tasks can migrate between Tokio workers.
use super::*;
use tracing::field::Field;
use tracing::field::Visit;
use tracing_subscriber::Layer;
use tracing_subscriber::layer::SubscriberExt;

static EVENTS: Mutex<BTreeMap<String, Phases>> = Mutex::new(BTreeMap::new());

#[derive(Default)]
pub(super) struct Phases {
    thread: String,
    operation: String,
    writes: Vec<Write>,
    times: BTreeMap<&'static str, u128>,
}

struct Write {
    at: Instant,
    operation: String,
    queue: u128,
    duration: u128,
    failed: u128,
}

impl Visit for Phases {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "operation" {
            self.operation = value.to_owned();
        }
    }

    fn record_u128(&mut self, field: &Field, value: u128) {
        self.times.insert(field.name(), value);
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "child_thread_id" {
            self.thread = format!("{value:?}");
        }
    }
}

struct Capture;

impl<S: tracing::Subscriber> Layer<S> for Capture {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        let at = Instant::now();
        let mut phases = Phases::default();
        event.record(&mut phases);
        let id = std::mem::take(&mut phases.thread);
        assert!(!id.is_empty());
        let mut events = EVENTS.lock().expect("phase lock");
        let entry = events.entry(id).or_default();
        if event.metadata().name() == "agent.spawn.sqlite" {
            entry.writes.push(Write {
                at,
                operation: phases.operation,
                queue: phases.times["queue_ns"],
                duration: phases.times["write_ns"],
                failed: phases.times.get("failed").copied().unwrap_or_default(),
            });
            return;
        }
        for (name, value) in phases.times {
            assert!(
                entry.times.insert(name, value).is_none(),
                "duplicate {name}"
            );
        }
    }
}

pub(super) fn install() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        let filter = tracing_subscriber::filter::filter_fn(|meta| {
            matches!(
                meta.name(),
                "agent.spawn.sqlite"
                    | "agent.spawn.attachments"
                    | "agent.spawn.phases"
                    | "agent.spawn.parent_history"
                    | "agent.spawn.session_init"
                    | "agent.spawn.fork_read"
            ) || meta.target() == "codex.spawn.schedule"
        });
        tracing::subscriber::set_global_default(
            tracing_subscriber::registry().with(filter).with(Capture),
        )
        .expect("spawn phase subscriber");
    });
}

pub(super) fn discard(thread: &str) {
    EVENTS.lock().expect("phase lock").remove(thread);
}

pub(super) fn take(
    thread: &str,
    fork: &str,
    parallel: bool,
    request: Instant,
    scenario: Option<&MixedHistory>,
) -> Result<Phases> {
    let ablated = |name: &str| scenario.is_some_and(|s| s.disabled.contains(name));
    let mut phases = EVENTS
        .lock()
        .expect("phase lock")
        .remove(thread)
        .context("missing spawn measurements")?;
    phases.writes.retain(|w| w.at <= request);
    // Metadata failures can be best-effort. A child POST alone cannot prove
    // that the storage work under measurement actually succeeded.
    for operation in ["edge", "metadata", "history"] {
        ensure!(
            phases
                .writes
                .iter()
                .any(|w| w.operation == operation && w.failed == 0),
            "missing successful SQLite {operation} write"
        );
    }
    let times = &phases.times;
    if let Some(options) = scenario {
        let skip = options.attachments == 0 && !ablated("empty");
        ensure!(
            times.get("attachment_skipped") == Some(&u128::from(skip)),
            "unexpected attachment path"
        );
    }
    ensure!(times.contains_key("fork_ns") == (fork == "all"));
    ensure!(
        times.contains_key("reused") == (parallel && fork == "all" && !ablated("reads")),
        "unexpected snapshot path"
    );
    let mut sum = times.get("fork_ns").copied().unwrap_or_default();
    for name in ["residency_ns", "create_ns", "durability_ns", "admission_ns"] {
        sum += times.get(name).with_context(|| format!("missing {name}"))?;
    }
    ensure!(
        sum <= *times.get("total_ns").context("missing total")?,
        "overlapping phases"
    );
    let mut init = 0;
    for name in INIT_PHASES {
        init += times.get(name).with_context(|| format!("missing {name}"))?;
    }
    ensure!(
        init <= times["create_ns"],
        "session init exceeds child creation"
    );
    ensure!(times.contains_key("flush_reused") == (parallel && fork == "all" && !ablated("flush")));
    ensure!(times["edge_ns"] <= times["durability_ns"]);
    if fork == "all" {
        ensure!(times["flush_ns"] + times["read_ns"] <= times["fork_ns"]);
    }
    ensure!(times["polls"] > 0 && times["longest_ready_ns"] <= times["ready_ns"]);
    ensure!(times["busy_ns"] + times["ready_ns"] + times["parked_ns"] >= times["total_ns"]);
    Ok(phases)
}

const INIT_PHASES: [&str; 5] = [
    "setup_ns",
    "join_ns",
    "services_ns",
    "history_ns",
    "finish_ns",
];

impl Phases {
    pub(super) fn sqlite_csv(&self) -> String {
        let mut failures = 0;
        let columns = ["edge", "metadata", "link", "history"].map(|op| {
            let mut count = 0;
            let mut queue = 0;
            let mut duration = 0;
            for w in self.writes.iter().filter(|w| w.operation == op) {
                count += 1;
                queue += w.queue;
                duration += w.duration;
                failures += w.failed;
            }
            format!("{count},{queue},{duration}")
        });
        format!("{},{failures}", columns.join(","))
    }

    pub(super) fn schedule_csv(&self) -> String {
        [
            "polls",
            "busy_ns",
            "ready_ns",
            "parked_ns",
            "longest_ready_ns",
            "edge_ns",
            "flush_ns",
            "read_ns",
            "flush_reused",
        ]
        .map(|name| {
            self.times
                .get(name)
                .map(u128::to_string)
                .unwrap_or_default()
        })
        .join(",")
    }

    pub(super) fn attachment_csv(&self, expected: usize) -> Result<String> {
        let t = &self.times;
        ensure!(
            t.get("attachment_rows") == Some(&(expected as u128)),
            "missing or incorrect attachment copy"
        );
        let probe = t["attachment_probe_ns"];
        let wait = t["attachment_wait_ns"];
        let write = t["attachment_write_ns"];
        let total = t["attachment_total_ns"];
        let skipped = t["attachment_skipped"];
        ensure!(probe + wait + write == total && total <= t["create_ns"]);

        ensure!(skipped == 0 || (expected == 0 && wait == 0 && write == 0));
        Ok(format!(
            "{probe},{wait},{write},{total},{expected},{skipped}"
        ))
    }

    pub(super) fn creation_csv(&self) -> String {
        let parts = INIT_PHASES.map(|name| self.times[name]);
        let other = self.times["create_ns"] - parts.iter().sum::<u128>();
        let [setup, join, services, history, finish] = parts;
        let reused = self
            .times
            .get("reused")
            .map(u128::to_string)
            .unwrap_or_default();
        format!("{setup},{join},{services},{history},{finish},{other},{reused}")
    }

    pub(super) fn csv(&self) -> String {
        let t = &self.times;
        // A fresh child has no fork measurement. Leave it blank rather than reporting zero.
        let fork = t.get("fork_ns").map(u128::to_string).unwrap_or_default();
        format!(
            "{},{fork},{},{},{},{}",
            t["residency_ns"], t["create_ns"], t["durability_ns"], t["admission_ns"], t["total_ns"]
        )
    }
}
