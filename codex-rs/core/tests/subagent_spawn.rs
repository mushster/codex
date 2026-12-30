//! Local V2 fan-out through the real dispatcher, with scripted Responses API streams.
//! Run from codex-rs with `cargo test -p codex-core --test subagent_spawn -- --ignored --nocapture`.
//! Each round interleaves serial and parallel admission in the same binary.
//! Set SPAWN_REPEATS to change the number of measured rounds. Filter stdout for ^spawn, to
//! extract per-child CSV in nanoseconds so close endpoints retain their ordering.
//! Each row uses the first dispatch in that batch as time zero.
//! Dispatch precedes admission. Start and finish bracket the handler inside the gate.
//! Request measures the arrival of the full child POST, including prompt serialization.
//! Filter for ^phase, for per-child controller durations in nanoseconds. The total
//! includes work outside the named phases. Concurrent children overlap in wall time.
//! Filter for ^creation, for the breakdown of create_ns. The join includes persistence,
//! state DB and auth/MCP startup. The remainder covers work outside session initialization.
//! snapshot_reused is 1 for a validated sibling read, 0 for a load, and blank when disabled.
//! flush_reused marks a sibling barrier covering this fork (blank when disabled).
//! ^schedule, splits controller wall time into polling, wake-to-poll delay and remaining
//! off-poll time (including waits on nested tasks). Edge is part of durability and parent
//! flush/read are part of fork. The probe starts at first poll. Set SPAWN_EIGHT_ONLY=1
//! for parallel eight-child cases, SPAWN_WORKERS to vary Tokio workers (default four)
//! or SPAWN_EVENT_INTERVAL to change how often workers check I/O and timers.
//! ^sqlite, reports counts and summed queue and execution times through each child's
//! first request. Execution includes SQLx pool and lock waits. SPAWN_SQLITE_WRITERS
//! sets the parallel state writer limit (default 1, 0 disables the gate). The separate
//! history database retains its existing writer. Serial controls bypass the new gate.
//! Set SPAWN_ATTACHMENTS=0 or a positive row count to benchmark parallel full forks
//! with 128 synthetic history items. ^attachments, splits copy time within creation
//! into the read probe, pool + BEGIN IMMEDIATE wait and transaction through commit.
//! SPAWN_ABLATE disables comma-separated optimizations with SPAWN_ATTACHMENTS.
//! dispatch, mode, reads, flush, replay, edge, checkpoint, empty. The writer
//! limit is independent. SPAWN_ADMIT_ATTACHMENTS=1 queues transactional copies
//! behind the same writer limit. These switches are only read by this test.
//! SPAWN_STUDY=1 rotates all variants inside every mixed-history case. A
//! variant,name marker precedes each batch of child rows and each summary.
//! SPAWN_WINDOW limits parallel spawn handlers in the benchmark observer only.
//! Admission is FIFO at the start callback. Permits return at handler completion,
//! before the child model responds. Queue delay is included in the batch time.
//! Filter for ^summary, for nearest-rank batch percentiles in microseconds. Pending
//! spans dispatch to finish, running spans start to finish. Both exclude the endpoint.

#![allow(clippy::expect_used)]

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;
use std::time::Instant;

use anyhow::Context;
use anyhow::Result;
use anyhow::ensure;
use codex_extension_api::ExtensionRegistryBuilder;
use codex_extension_api::ToolCallOutcome;
use codex_extension_api::ToolDispatchInput;
use codex_extension_api::ToolFinishInput;
use codex_extension_api::ToolLifecycleContributor;
use codex_extension_api::ToolLifecycleFuture;
use codex_extension_api::ToolStartInput;
use codex_features::Feature;
use codex_protocol::openai_models::ToolMode;
use codex_protocol::protocol::MultiAgentVersion;
use codex_protocol::protocol::ThreadHistoryMode;
use core_test_support::responses;
use core_test_support::streaming_sse::StreamingSseChunk;
use core_test_support::streaming_sse::StreamingSseServer;
use core_test_support::streaming_sse::start_streaming_sse_server;
use core_test_support::test_codex::TestCodexBuilder;
use core_test_support::test_codex::test_codex;
use core_test_support::wait_for_successful_turn;
use pretty_assertions::assert_eq;
use serde_json::Value;
use serde_json::json;
use tokio::sync::oneshot;

#[path = "subagent_spawn/phases.rs"]
mod phases;
#[path = "subagent_spawn/races.rs"]
mod races;

#[derive(Default)]
struct Trace {
    dispatched: Option<Instant>,
    started: Option<Instant>,
    finished: Option<Instant>,
    permit: Option<tokio::sync::OwnedSemaphorePermit>,
}

#[derive(Default)]
struct Observer {
    calls: Mutex<BTreeMap<String, Trace>>,
    window: Option<Arc<tokio::sync::Semaphore>>,
}

impl ToolLifecycleContributor for Observer {
    fn on_tool_dispatch(&self, input: ToolDispatchInput<'_>) {
        if input.tool_name.name == "spawn_agent" {
            let mut calls = self.calls.lock().expect("trace lock");
            let trace = calls.entry(input.call_id.to_owned()).or_default();
            assert!(trace.dispatched.replace(Instant::now()).is_none());
        }
    }

    fn on_tool_start<'a>(&'a self, input: ToolStartInput<'a>) -> ToolLifecycleFuture<'a> {
        if input.tool_name.name != "spawn_agent" {
            return Box::pin(std::future::ready(()));
        }
        let call_id = input.call_id;
        Box::pin(async move {
            let permit = match &self.window {
                Some(pool) => Some(Arc::clone(pool).acquire_owned().await.expect("open window")),
                None => None,
            };
            let mut calls = self.calls.lock().expect("trace lock");
            let trace = calls.get_mut(call_id).expect("dispatched call");
            trace.permit = permit;
            assert!(trace.started.replace(Instant::now()).is_none());
        })
    }

    fn on_tool_finish<'a>(&'a self, input: ToolFinishInput<'a>) -> ToolLifecycleFuture<'a> {
        if input.tool_name.name == "spawn_agent" {
            assert!(matches!(
                input.outcome,
                ToolCallOutcome::Completed { success: true }
            ));
            let mut calls = self.calls.lock().expect("trace lock");
            let trace = calls.get_mut(input.call_id).expect("dispatched call");
            assert!(trace.finished.replace(Instant::now()).is_none());
            drop(trace.permit.take());
        }
        Box::pin(std::future::ready(()))
    }
}

struct Sample {
    id: String,
    dispatch: Instant,
    start: Instant,
    end: Instant,
    request: Instant,
    phases: phases::Phases,
}

fn calls(
    count: usize,
    fork: &str,
    duplicate: bool,
    message: impl Fn(usize) -> String,
) -> Vec<Value> {
    let mut events = vec![responses::ev_response_created("parent")];
    for i in 0..count {
        let name = format!("worker_{i}");
        let args = serde_json::json!({
            "task_name": if duplicate { "shared" } else { &name },
            "message": message(i),
            "fork_turns": fork
        });
        events.push(responses::ev_function_call_with_namespace(
            &name,
            "collaboration",
            "spawn_agent",
            &args.to_string(),
        ));
    }
    events
}

fn parent_response(mut events: Vec<Value>) -> Vec<StreamingSseChunk> {
    events.push(responses::ev_completed("parent"));
    vec![StreamingSseChunk {
        gate: None,
        body: responses::sse(events),
    }]
}

async fn gated_server(
    count: usize,
    parent: Vec<StreamingSseChunk>,
) -> (StreamingSseServer, Vec<oneshot::Sender<()>>) {
    let mut streams = vec![parent];
    // Hold every child and the parent's next sample. A fast child must not finish,
    // wake the parent or free capacity while its siblings are still starting.
    let mut releases = Vec::new();
    for i in 0..=count * 2 {
        let gate = (i <= count).then(|| {
            let (tx, rx) = oneshot::channel();
            releases.push(tx);
            rx
        });
        // Extra ungated replies cover parent follow-ups after the barrier.
        streams.push(vec![StreamingSseChunk {
            gate,
            body: responses::sse(vec![
                responses::ev_assistant_message(&format!("msg_{i}"), "Ready."),
                responses::ev_completed(&format!("done_{i}")),
            ]),
        }]);
    }
    let (server, _) = start_streaming_sse_server(streams).await;
    (server, releases)
}

#[derive(Clone, Default)]
struct MixedHistory {
    attachments: usize,
    disabled: BTreeSet<String>,
    admit_attachments: bool,
    writers: Option<u16>,
}

impl MixedHistory {
    fn variants(scenario: Option<Self>) -> Result<Vec<(&'static str, Option<Self>)>> {
        if std::env::var("SPAWN_STUDY").as_deref() != Ok("1") {
            return Ok(vec![("default", scenario)]);
        }
        let base = scenario.context("study requires SPAWN_ATTACHMENTS")?;
        ensure!(
            base.disabled.is_empty()
                && !base.admit_attachments
                && std::env::var_os("SPAWN_SQLITE_WRITERS").is_none(),
            "study controls its own optimizations"
        );
        let mut variants = Vec::new();
        for (name, disabled) in [
            ("tip", ""),
            ("serial", "dispatch"),
            ("snapshot", "mode"),
            ("reads", "reads"),
            ("replay", "replay"),
            ("flush", "flush"),
            ("parent", "reads,flush"),
            ("unlimited", ""),
            ("two", ""),
            ("edge", "edge"),
            ("checkpoint", "checkpoint"),
            ("writes", "edge,checkpoint"),
            ("transaction", "empty"),
            ("unified", ""),
        ] {
            let mut options = base.clone();
            options.disabled = disabled.split_terminator(',').map(str::to_owned).collect();
            options.admit_attachments = name == "unified";
            options.writers = Some(match name {
                "unlimited" => 0,
                "two" => 2,
                _ => 1,
            });
            variants.push((name, Some(options)));
        }
        Ok(variants)
    }

    fn from_env() -> Result<Option<Self>> {
        let disabled = std::env::var("SPAWN_ABLATE").unwrap_or_default();
        let admission = std::env::var("SPAWN_ADMIT_ATTACHMENTS").unwrap_or_else(|_| "0".into());
        ensure!(matches!(admission.as_str(), "0" | "1"));
        let Ok(value) = std::env::var("SPAWN_ATTACHMENTS") else {
            ensure!(
                disabled.is_empty() && admission == "0",
                "ablations require SPAWN_ATTACHMENTS"
            );
            return Ok(None);
        };
        let attachments = value.parse()?;
        ensure!(attachments <= 100);
        let mut options = Self {
            attachments,
            admit_attachments: admission == "1",
            ..Default::default()
        };
        for key in disabled.split_terminator(',') {
            ensure!(
                matches!(
                    key,
                    "dispatch"
                        | "mode"
                        | "reads"
                        | "flush"
                        | "replay"
                        | "edge"
                        | "checkpoint"
                        | "empty"
                ),
                "unknown SPAWN_ABLATE option {key}"
            );
            options.disabled.insert(key.to_owned());
        }
        Ok(Some(options))
    }
}

fn fixture(parallel: bool) -> TestCodexBuilder {
    test_codex()
        // The shared fixture defaults to legacy history. Match local Codex instead.
        .with_history_mode(ThreadHistoryMode::Paginated)
        .with_model_info_override("test-gpt-5.1-codex", |model| {
            model.multi_agent_version = Some(MultiAgentVersion::V2);
            model.tool_mode = Some(ToolMode::Direct);
            model.context_window = Some(500_000);
            model.auto_compact_token_limit = Some(450_000);
        })
        .with_config(move |config| {
            if parallel {
                config.sqlite.check_spawn_edges = true;
                config.sqlite.probe_empty_attachments = true;
                let limit = std::env::var("SPAWN_SQLITE_WRITERS")
                    .unwrap_or_else(|_| "1".into())
                    .parse::<u16>()
                    .expect("SPAWN_SQLITE_WRITERS must be a u16");
                config
                    .sqlite
                    .set_spawn_write_limit(std::num::NonZeroU16::new(limit));
                config
                    .features
                    .enable(Feature::MultiAgentV2ParallelSpawn)
                    .expect("enable parallel spawn");
            }
            config.multi_agent_v2.max_concurrent_threads_per_session = 9;
            config.model_provider.include_internal_metadata = true;
            config
                .features
                .enable(Feature::Collab)
                .expect("enable collaboration");
            config
                .features
                .enable(Feature::MultiAgentV2)
                .expect("enable V2");
            config
                .features
                .disable(Feature::WakeOnAgentMessages)
                .expect("disable parent wakeups");
            config
                .features
                .disable(Feature::EnableRequestCompression)
                .expect("disable compression");
        })
}

// Split decimal kB of text across 32 turns. Exclude protocol framing and tool arguments.
// Cap each tool result so the fixture exercises replay without output truncation.
fn mixed_history(kb: usize) -> Result<Vec<codex_protocol::models::ResponseItem>> {
    let mut history = Vec::with_capacity(128);
    let bytes = kb * 1000 / 32;
    let tool = (bytes / 2).min(4000);
    let user = bytes / 4;
    let text = |size: usize| {
        let line = "let value = read_config(path)?; ";
        line.repeat(size.div_ceil(line.len()))[..size].to_owned()
    };
    for i in 0..32 {
        let id = format!("fixture_{i}");
        history.push(responses::user_message_item(&text(user)));
        history.push(serde_json::from_value(json!({
            "type":"function_call", "call_id":id, "name":"exec_command",
            "arguments":r#"{"cmd":"cat config.rs"}"#
        }))?);
        history.push(serde_json::from_value(json!({
            "type":"function_call_output", "call_id":id, "output":text(tool)
        }))?);
        history.push(serde_json::from_value(json!({
            "type":"message", "role":"assistant",
            "content":[{"type":"output_text","text":text(bytes - user - tool)}]
        }))?);
    }
    Ok(history)
}

async fn batch(
    count: usize,
    kb: usize,
    fork: &'static str,
    parallel: bool,
    window: Option<usize>,
    verify_checkpoint: bool,
    scenario: Option<&MixedHistory>,
) -> Result<Vec<Sample>> {
    phases::install();
    let (server, releases) = gated_server(
        count,
        parent_response(calls(count, fork, false, |_| "Report ready.".to_string())),
    )
    .await;
    let observer = Arc::new(Observer {
        window: window.map(|limit| Arc::new(tokio::sync::Semaphore::new(limit))),
        ..Default::default()
    });
    let mut extensions = ExtensionRegistryBuilder::new();
    extensions.tool_lifecycle_contributor(observer.clone());
    let mut builder = fixture(parallel);
    let attachments = scenario.map(|s| s.attachments);
    if let Some(options) = scenario.cloned() {
        builder = builder
            .with_config(move |config| {
                let opts = &mut config.spawn_optimizations;
                opts.parallel_dispatch = !options.disabled.contains("dispatch");
                opts.direct_history_mode = !options.disabled.contains("mode");
                opts.share_reads = !options.disabled.contains("reads");
                opts.share_flushes = !options.disabled.contains("flush");
                opts.lightweight_replay = !options.disabled.contains("replay");
                opts.batch_checkpoints = !options.disabled.contains("checkpoint");
                config.sqlite.check_spawn_edges = !options.disabled.contains("edge");
                config.sqlite.probe_empty_attachments = !options.disabled.contains("empty");
                config.sqlite.admit_attachment_writes = options.admit_attachments;
                if let Some(limit) = options.writers {
                    config
                        .sqlite
                        .set_spawn_write_limit(std::num::NonZeroU16::new(limit));
                }
            })
            .with_model_info_override("test-gpt-5.1-codex", |model| {
                model.context_window = Some(2_000_000);
                model.auto_compact_token_limit = Some(1_800_000);
            });
    }
    let test = builder
        .with_extensions(Arc::new(extensions.build()))
        .build_with_streaming_server(&server)
        .await?;
    let mut created = test.thread_manager.subscribe_thread_created();
    // Decimal kB of synthetic user context. Do not conflate bytes with billed tokens.
    let prompt = if let Some(n) = attachments {
        test.codex.ensure_rollout_materialized().await;
        let state = test.codex.state_db().context("missing state database")?;
        for i in 0..n {
            let key = format!("fixture-{i}");
            state
                .add_thread_attachment(
                    test.session_configured.thread_id,
                    "document",
                    &key,
                    &json!({"path":key}),
                )
                .await?;
        }
        test.codex.inject_response_items(mixed_history(kb)?).await?;
        "Start the workers.".to_owned()
    } else {
        format!("seed{}", " red".repeat(kb * 250 - 1))
    };
    test.start_text_turn(&prompt).await?;
    tokio::time::timeout(
        Duration::from_secs(30),
        server.wait_for_request_count(count + 2),
    )
    .await
    .context("missing child or parent request at barrier")?;
    let requests = server.timed_requests().await;
    ensure!(requests.len() == count + 2);
    let root = test.session_configured.thread_id.to_string();
    let mut arrivals = BTreeMap::new();
    let mut threads = BTreeSet::new();
    let mut outputs = Vec::new();
    for (at, bytes) in requests {
        let body: Value = serde_json::from_slice(&bytes)?;
        let meta = &body["client_metadata"];
        let thread = meta["thread_id"].as_str().context("missing thread id")?;
        let child = thread != root;
        let items = body["input"].as_array().context("missing input")?;
        let prompt_count = items
            .iter()
            .filter(|item| item["content"][0]["text"] == prompt)
            .count();
        ensure!(
            prompt_count == usize::from(!child || fork == "all"),
            "wrong inherited context for child={child} fork={fork}"
        );
        let fixture_output = |i: &Value| {
            i["call_id"]
                .as_str()
                .is_some_and(|id| id.starts_with("fixture_"))
        };
        if attachments.is_some() {
            let copied = items
                .iter()
                .filter(|i| i["type"] == "function_call_output" && fixture_output(i))
                .count();
            ensure!(
                copied == 32,
                "expected 32 inherited fixture results, got {copied}"
            );
        }
        if !child {
            for item in items
                .iter()
                .filter(|i| i["type"] == "function_call_output" && !fixture_output(i))
            {
                let id = item["call_id"].as_str().context("missing call id")?;
                let output: Value =
                    serde_json::from_str(item["output"].as_str().context("missing result")?)?;
                ensure!(
                    output["task_name"] == format!("/root/{id}"),
                    "misrouted spawn output"
                );
                outputs.push(id.to_owned());
            }
        } else {
            ensure!(threads.insert(thread.to_owned()), "duplicate thread");
            ensure!(meta["x-codex-parent-thread-id"] == root);
            let id = items
                .iter()
                .find(|item| item["type"] == "agent_message")
                .and_then(|item| item["recipient"].as_str())
                .and_then(|path| path.strip_prefix("/root/"))
                .context("missing child task path")?;
            ensure!(
                arrivals
                    .insert(id.to_owned(), (at, thread.to_owned()))
                    .is_none(),
                "duplicate child"
            );
        }
    }
    assert_eq!(
        outputs,
        (0..count)
            .map(|i| format!("worker_{i}"))
            .collect::<Vec<_>>()
    );
    for release in releases {
        release.send(()).expect("response still gated");
    }
    wait_for_successful_turn(&test.codex).await;
    for _ in 0..count {
        let child_id = created.try_recv()?;
        let child = test.thread_manager.get_thread(child_id).await?;
        wait_for_successful_turn(&child).await;
        if let Some(n) = attachments {
            let state = test.codex.state_db().context("missing state database")?;
            let page = state.list_thread_attachments(child_id, None, 100).await?;
            ensure!(page.attachments.len() == n && page.next_cursor.is_none());
            for i in 0..n {
                let key = format!("fixture-{i}");
                ensure!(
                    page.attachments.iter().any(|a| a.thread_id == child_id
                        && a.attachment_type == "document"
                        && a.identity_key == key
                        && a.payload == json!({"path":key})),
                    "missing copied attachment {key}"
                );
            }
        }
        if verify_checkpoint {
            use codex_rollout::RolloutItem;
            use codex_rollout::RolloutRecorder;

            let path = child.rollout_path().context("missing child rollout")?;
            let (items, _, errors) = RolloutRecorder::load_rollout_items(&path).await?;
            ensure!(errors == 0, "unreadable child checkpoint");
            let i = items
                .iter()
                .rposition(|item| matches!(item, RolloutItem::TurnContext(_)))
                .context("missing child turn context")?;
            ensure!(
                i > 0 && matches!(items[i - 1], RolloutItem::WorldState(_)),
                "world state must precede turn context"
            );
        }
    }
    let report = test
        .thread_manager
        .shutdown_all_threads_bounded(Duration::from_secs(10))
        .await;
    server.shutdown().await;
    ensure!(report.submit_failed.is_empty() && report.timed_out.is_empty());
    phases::discard(&root);
    let calls = std::mem::take(&mut *observer.calls.lock().expect("trace lock"));
    ensure!(calls.len() == count && arrivals.len() == count);
    calls
        .into_iter()
        .map(|(id, trace)| {
            let (request, thread) = arrivals.remove(&id).context("missing child request")?;
            let sample = Sample {
                request,
                phases: phases::take(&thread, fork, parallel, request, scenario)?,
                id,
                dispatch: trace.dispatched.context("missing dispatch")?,
                start: trace.started.context("missing start")?,
                end: trace.finished.context("missing finish")?,
            };
            ensure!(sample.dispatch <= sample.start && sample.start < sample.end);
            ensure!(sample.start <= sample.request);
            Ok(sample)
        })
        .collect()
}

fn peak(samples: &[Sample], from: impl Fn(&Sample) -> Instant) -> usize {
    samples
        .iter()
        .map(|s| {
            let t = from(s);
            samples
                .iter()
                .filter(|other| from(other) <= t && t < other.end)
                .count()
        })
        .max()
        .expect("nonempty batch")
}

#[test]
fn distinguishes_queued_and_overlapping_calls() {
    let zero = Instant::now();
    let at = |t| zero + Duration::from_millis(t);
    let call = |start, end| Sample {
        id: String::new(),
        dispatch: zero,
        start: at(start),
        end: at(end),
        request: at(end),
        phases: phases::Phases::default(),
    };
    let samples = [call(0, 2), call(2, 4), call(3, 5)];
    assert_eq!(peak(&samples, |s| s.dispatch), 3);
    assert_eq!(peak(&samples, |s| s.start), 2);
    assert_eq!(peak(&samples[..2], |s| s.start), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn verify_spawn_trace() -> Result<()> {
    core_test_support::skip_if_no_network!(Ok(()));
    for fork in ["none", "all"] {
        let serial = batch(
            2, 4, fork, false, None, /*verify_checkpoint*/ true, None,
        )
        .await?;
        assert_eq!(peak(&serial, |s| s.start), 1);
        batch(
            4, 4, fork, true, None, /*verify_checkpoint*/ true, None,
        )
        .await?;
        let limited = batch(
            4,
            4,
            fork,
            true,
            Some(2),
            /*verify_checkpoint*/ true,
            None,
        )
        .await?;
        assert!(peak(&limited, |s| s.start) <= 2);
    }
    for n in [0, 2] {
        let samples = batch(
            4,
            40,
            "all",
            true,
            None,
            /*verify_checkpoint*/ true,
            Some(&MixedHistory {
                attachments: n,
                ..Default::default()
            }),
        )
        .await?;
        for sample in samples {
            sample.phases.attachment_csv(n)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "local latency benchmark"]
fn spawn_scaling() -> Result<()> {
    let workers = std::env::var("SPAWN_WORKERS")
        .unwrap_or_else(|_| "4".into())
        .parse()?;
    ensure!(workers > 0);
    let mut runtime = tokio::runtime::Builder::new_multi_thread();
    runtime.worker_threads(workers).enable_all();
    if let Ok(value) = std::env::var("SPAWN_EVENT_INTERVAL") {
        let interval = value.parse()?;
        ensure!(interval > 0);
        runtime.event_interval(interval);
    }
    runtime.build()?.block_on(run_scaling())
}

async fn run_scaling() -> Result<()> {
    let repeats = std::env::var("SPAWN_REPEATS")
        .unwrap_or_else(|_| "30".into())
        .parse::<usize>()?;
    ensure!(repeats > 0);
    let window = std::env::var("SPAWN_WINDOW")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?;
    if let Some(limit) = window {
        ensure!((1..=tokio::sync::Semaphore::MAX_PERMITS).contains(&limit));
    }
    let scenario = MixedHistory::from_env()?;
    let attachments = scenario.as_ref().map(|s| s.attachments);
    let variants = MixedHistory::variants(scenario)?;
    let mut cases = Vec::new();
    for count in [1, 2, 4, 8] {
        if attachments.is_some() {
            for kb in [40, 200, 400, 800, 1600] {
                cases.push((count, kb, "all", true));
            }
            continue;
        }
        for kb in [4, 40, 200, 400] {
            for fork in ["none", "all"] {
                for parallel in [false, true] {
                    cases.push((count, kb, fork, parallel));
                }
            }
        }
    }
    if std::env::var("SPAWN_EIGHT_ONLY").as_deref() == Ok("1") {
        cases.retain(|(count, _, _, parallel)| *count == 8 && *parallel);
    }
    println!(
        "sqlite,round,children,kb,fork,worker,parallel,edge_count,edge_queue_ns,edge_write_ns,metadata_count,metadata_queue_ns,metadata_write_ns,link_count,link_queue_ns,link_write_ns,history_count,history_queue_ns,history_write_ns,failed_attempts"
    );
    println!(
        "schedule,round,children,kb,fork,worker,parallel,polls,busy_ns,ready_ns,parked_ns,longest_ready_ns,edge_ns,flush_ns,read_ns,flush_reused"
    );
    println!(
        "spawn,round,children,kb,fork,worker,dispatch_ns,start_ns,finish_ns,request_ns,pending_peak,handler_peak,parallel"
    );
    println!(
        "phase,round,children,kb,fork,worker,parallel,residency_ns,fork_ns,create_ns,durability_ns,admission_ns,total_ns"
    );
    println!(
        "creation,round,children,kb,fork,worker,parallel,setup_ns,join_ns,services_ns,history_ns,finish_ns,other_create_ns,snapshot_reused"
    );
    if attachments.is_some() {
        println!(
            "attachments,round,children,kb,fork,worker,parallel,probe_ns,wait_ns,write_ns,total_ns,rows,skipped"
        );
    }
    let mut results = BTreeMap::new();
    for round in 0..=repeats {
        // Interleave configurations and rotate their order. Discard one complete warm-up.
        for i in 0..cases.len() * variants.len() {
            let case = i / variants.len();
            let (count, kb, fork, parallel) = cases[(case * 13 + round * 7) % cases.len()];
            // Keep each comparison adjacent, reverse order on alternate rounds
            // and rotate who goes first across sizes.
            let position = if round % 2 == 0 {
                i
            } else {
                variants.len() - 1 - i % variants.len()
            };
            let (name, scenario) = &variants[(position + case + round / 2) % variants.len()];
            let samples = batch(
                count,
                kb,
                fork,
                parallel,
                if parallel { window } else { None },
                /*verify_checkpoint*/ false,
                scenario.as_ref(),
            )
            .await
            .with_context(|| {
                format!("round={round} children={count} kb={kb} fork={fork} parallel={parallel}")
            })?;
            if round == 0 {
                continue;
            }
            let zero = samples
                .iter()
                .map(|s| s.dispatch)
                .min()
                .expect("nonempty batch");
            let ns = |t: Instant| t.duration_since(zero).as_nanos();
            let parallel = parallel
                && !scenario
                    .as_ref()
                    .is_some_and(|s| s.disabled.contains("dispatch"));
            let pending = peak(&samples, |s| s.dispatch);
            let handlers = peak(&samples, |s| s.start);
            ensure!(window.is_none_or(|limit| handlers <= limit));
            ensure!(parallel || handlers == 1);
            if variants.len() > 1 {
                println!("variant,{name}");
            }
            for s in &samples {
                if let Some(n) = attachments {
                    println!(
                        "attachments,{round},{count},{kb},{fork},{},{parallel},{}",
                        s.id,
                        s.phases.attachment_csv(n)?
                    );
                }
                println!(
                    "spawn,{round},{count},{kb},{fork},{},{},{},{},{},{pending},{handlers},{parallel}",
                    s.id,
                    ns(s.dispatch),
                    ns(s.start),
                    ns(s.end),
                    ns(s.request)
                );
                println!(
                    "sqlite,{round},{count},{kb},{fork},{},{parallel},{}",
                    s.id,
                    s.phases.sqlite_csv()
                );
                println!(
                    "schedule,{round},{count},{kb},{fork},{},{parallel},{}",
                    s.id,
                    s.phases.schedule_csv()
                );
                println!(
                    "phase,{round},{count},{kb},{fork},{},{parallel},{}",
                    s.id,
                    s.phases.csv()
                );
                println!(
                    "creation,{round},{count},{kb},{fork},{},{parallel},{}",
                    s.id,
                    s.phases.creation_csv()
                );
            }
            let (requests, finishes, queued, overlap) = results
                .entry((count, kb, fork, parallel, name))
                .or_insert_with(|| (Vec::new(), Vec::new(), 0, 0));
            let last = |time: fn(&Sample) -> Instant| {
                ns(samples.iter().map(time).max().expect("nonempty batch")) / 1_000
            };
            requests.push(last(|s| s.request));
            finishes.push(last(|s| s.end));
            *queued += usize::from(pending > 1);
            *overlap += usize::from(handlers > 1);
        }
    }
    println!(
        "summary,children,kb,fork,last_request_p50_us,last_request_p95_us,last_finish_p50_us,last_finish_p95_us,batches_pending_together,batches_running_together,parallel"
    );
    for ((count, kb, fork, parallel, name), (mut requests, mut finishes, queued, overlap)) in
        results
    {
        if variants.len() > 1 {
            println!("variant,{name}");
        }
        requests.sort_unstable();
        finishes.sort_unstable();
        let quantile = |times: &[u128], p: usize| times[(repeats * p).div_ceil(100) - 1];
        println!(
            "summary,{count},{kb},{fork},{},{},{},{},{queued},{overlap},{parallel}",
            quantile(&requests, 50),
            quantile(&requests, 95),
            quantile(&finishes, 50),
            quantile(&finishes, 95)
        );
    }
    Ok(())
}
