//! Force contention after tool admission, without relying on elapsed-time thresholds.
use super::*;
use codex_core::config::Config;
use codex_extension_api::ExtensionFuture;
use codex_extension_api::ThreadLifecycleContributor;
use codex_extension_api::ThreadReadyInput;
use codex_protocol::protocol::EventMsg;
use codex_protocol::protocol::Op;
use core_test_support::wait_for_event;
use pretty_assertions::assert_eq;
use tokio::sync::Barrier;
use tokio::time::timeout;

const CALLS: usize = 8;
const DEADLINE: Duration = Duration::from_secs(15);

struct Together(Barrier);

impl ToolLifecycleContributor for Together {
    fn on_tool_start<'a>(&'a self, input: ToolStartInput<'a>) -> ToolLifecycleFuture<'a> {
        Box::pin(async move {
            if input.tool_name.name == "spawn_agent" {
                self.0.wait().await;
            }
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn contend_for_path_or_capacity() -> Result<()> {
    core_test_support::skip_if_no_network!(Ok(()));
    for duplicate in [true, false] {
        let slots = if duplicate { CALLS } else { 2 };
        let expected = if duplicate { 1 } else { slots };
        let events = calls(CALLS, "all", duplicate, |i| format!("task-{i}"));
        let (list, ready) = oneshot::channel();
        let mut parent = parent_response(vec![responses::ev_function_call_with_namespace(
            "roster",
            "collaboration",
            "list_agents",
            "{}",
        )]);
        parent[0].gate = Some(ready);
        parent.insert(
            0,
            StreamingSseChunk {
                gate: None,
                body: responses::sse(events),
            },
        );
        let (server, releases) = gated_server(expected, parent).await;
        let mut extensions = ExtensionRegistryBuilder::new();
        let starts = Arc::new(Together(Barrier::new(CALLS + 1)));
        extensions.tool_lifecycle_contributor(starts.clone());
        let test = fixture(true)
            .with_config(move |c| c.multi_agent_v2.max_concurrent_threads_per_session = slots + 1)
            .with_extensions(Arc::new(extensions.build()))
            .build_with_streaming_server(&server)
            .await?;
        let mut created = test.thread_manager.subscribe_thread_created();
        test.start_text_turn("Launch workers.").await?;
        // Only issue the list once every spawn holds its admission guard.
        timeout(DEADLINE, starts.0.wait()).await?;
        list.send(()).expect("release list call");
        timeout(DEADLINE, server.wait_for_request_count(expected + 2)).await?;
        let mut winners = BTreeSet::new();
        let mut tasks = BTreeSet::new();
        let mut outputs = 0;
        let mut paths = BTreeSet::from(["/root".to_string()]);
        let mut listed = false;
        for bytes in server.requests().await {
            let body: Value = serde_json::from_slice(&bytes)?;
            let items = body["input"].as_array().context("missing input")?;
            if body["client_metadata"]["thread_id"] != test.session_configured.thread_id.to_string()
            {
                let task = items
                    .iter()
                    .find(|item| item["type"] == "agent_message")
                    .context("missing task")?;
                let id = (0..CALLS)
                    .find(|i| task.to_string().contains(&format!("task-{i}")))
                    .context("incorrect task")?;
                ensure!(tasks.insert(id));
                continue;
            }
            for item in items
                .iter()
                .filter(|item| item["type"] == "function_call_output")
            {
                let i = outputs;
                let text = item["output"].as_str().context("missing tool output")?;
                if item["call_id"] == "roster" {
                    ensure!(!listed && outputs == CALLS);
                    let result: Value = serde_json::from_str(text)?;
                    let agents = result["agents"].as_array().context("missing agents")?;
                    assert_eq!(agents.len(), paths.len());
                    for agent in agents {
                        ensure!(
                            paths.remove(agent["agent_name"].as_str().context("missing name")?)
                        );
                    }
                    listed = true;
                    continue;
                }
                assert_eq!(item["call_id"], format!("worker_{i}"));
                if let Ok(result) = serde_json::from_str::<Value>(text) {
                    let path = if duplicate {
                        "/root/shared".to_string()
                    } else {
                        format!("/root/worker_{i}")
                    };
                    assert_eq!(result["task_name"], path);
                    paths.insert(path);
                    winners.insert(i);
                } else if duplicate {
                    assert!(text.contains("already exists"), "{text}");
                } else {
                    assert!(text.contains("thread limit reached"), "{text}");
                }
                outputs += 1;
            }
        }
        ensure!(listed);
        assert_eq!(winners.len(), expected);
        assert_eq!(tasks, winners);
        assert_eq!(
            test.thread_manager.list_thread_ids().await.len(),
            expected + 1
        );
        for tx in releases {
            tx.send(()).expect("release response");
        }
        wait_for_successful_turn(&test.codex).await;
        for _ in 0..expected {
            let child = test.thread_manager.get_thread(created.try_recv()?).await?;
            wait_for_successful_turn(&child).await;
        }
        assert!(matches!(
            created.try_recv(),
            Err(tokio::sync::broadcast::error::TryRecvError::Empty)
        ));
        let report = test
            .thread_manager
            .shutdown_all_threads_bounded(DEADLINE)
            .await;
        ensure!(report.submit_failed.is_empty() && report.timed_out.is_empty());
        server.shutdown().await;
    }
    Ok(())
}

struct HoldChildren(Barrier);

impl ThreadLifecycleContributor<Config> for HoldChildren {
    fn on_thread_ready<'a>(
        &'a self,
        input: ThreadReadyInput<'a, Config>,
    ) -> ExtensionFuture<'a, ()> {
        Box::pin(async move {
            if input.session_source.parent_thread_id().is_some() {
                self.0.wait().await;
                std::future::pending::<()>().await;
            }
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn interrupt_during_child_registration() -> Result<()> {
    core_test_support::skip_if_no_network!(Ok(()));
    let (server, _) =
        start_streaming_sse_server(vec![parent_response(calls(CALLS, "all", false, |_| {
            "Cancel.".into()
        }))])
        .await;
    let gate = Arc::new(HoldChildren(Barrier::new(CALLS + 1)));
    let mut extensions = ExtensionRegistryBuilder::new();
    extensions.thread_lifecycle_contributor(gate.clone());
    let test = fixture(true)
        .with_extensions(Arc::new(extensions.build()))
        .build_with_streaming_server(&server)
        .await?;
    let mut created = test.thread_manager.subscribe_thread_created();
    test.start_text_turn("Cancel before publishing.").await?;
    timeout(DEADLINE, gate.0.wait())
        .await
        .context("children failed to register concurrently")?;
    let mut children = Vec::new();
    for id in test.thread_manager.list_thread_ids().await {
        if id != test.session_configured.thread_id {
            children.push(test.thread_manager.get_thread(id).await?);
        }
    }
    assert_eq!(children.len(), CALLS);
    test.codex.submit(Op::Interrupt).await?;
    wait_for_event(&test.codex, |event| {
        matches!(event, EventMsg::TurnAborted(_))
    })
    .await;
    timeout(DEADLINE, async {
        for child in children {
            child.wait_until_terminated().await;
        }
    })
    .await
    .context("cancelled children did not terminate")?;
    assert_eq!(
        test.thread_manager.list_thread_ids().await,
        vec![test.session_configured.thread_id]
    );
    assert!(matches!(
        created.try_recv(),
        Err(tokio::sync::broadcast::error::TryRecvError::Empty)
    ));
    assert_eq!(server.requests().await.len(), 1);
    test.codex.shutdown_and_wait().await?;
    server.shutdown().await;
    Ok(())
}
