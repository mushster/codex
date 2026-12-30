use super::*;
use codex_protocol::error::CodexErr;
use pretty_assertions::assert_eq;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use tokio::sync::Barrier;

fn snapshot(parent: ThreadId, revision: Option<&str>, count: usize) -> StoredModelContext {
    StoredModelContext {
        thread_id: parent,
        revision: revision.map(str::to_owned),
        items: vec![
            RolloutItem::DynamicToolsUpdated {
                thread_id: parent,
                tools: Vec::new(),
            };
            count
        ],
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn simultaneous_forks_share_one_load_but_mutate_private_items() {
    let parent = ThreadId::new();
    let reads = Arc::new(ForkReads::default());
    let loads = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(Barrier::new(8));
    let mut children = tokio::task::JoinSet::new();
    for i in 0..8 {
        let reads = Arc::clone(&reads);
        let loads = Arc::clone(&loads);
        let barrier = Arc::clone(&barrier);
        children.spawn(async move {
            let group = reads.join().await;
            barrier.wait().await;
            let (mut items, reused) = read(
                group,
                parent,
                || async {
                    loads.fetch_add(1, Ordering::SeqCst);
                    tokio::task::yield_now().await;
                    Ok(snapshot(parent, Some("first"), 8))
                },
                |revision| async move { revision == "first" },
            )
            .await
            .expect("fork");
            assert_eq!(items.len(), 8);
            items.truncate(i);
            assert_eq!(items.len(), i);
            reused
        });
    }
    let mut hits = 0;
    while let Some(child) = children.join_next().await {
        hits += usize::from(child.expect("joined"));
    }
    assert_eq!(hits, 7);
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    assert!(reads.join().await[0].get().is_none(), "no retained history");
}

#[tokio::test]
async fn cancelled_initializer_hands_off_to_waiter_and_errors_can_retry() {
    let parent = ThreadId::new();
    let reads = ForkReads::default();
    let group = reads.join().await;
    let mut first = Box::pin(read(
        reads.join().await,
        parent,
        std::future::pending,
        |_| async { true },
    ));
    assert!(futures::poll!(&mut first).is_pending());
    let mut waiter = Box::pin(read(
        reads.join().await,
        parent,
        || async { Err(CodexErr::Fatal("read failed".into())) },
        |_| async { true },
    ));
    assert!(futures::poll!(&mut waiter).is_pending());
    drop(first);
    assert!(waiter.await.is_err());
    assert!(group[0].get().is_none());
    let (items, reused) = read(
        group,
        parent,
        || async { Ok(snapshot(parent, Some("retry"), 2)) },
        |_| async { true },
    )
    .await
    .expect("retry");
    assert!(!reused);
    assert_eq!(items.len(), 2);
}

#[tokio::test]
async fn parent_update_after_first_load_invalidates_waiting_sibling() {
    let parent = ThreadId::new();
    let reads = ForkReads::default();
    let group = reads.join().await;
    let (mut first, _) = read(
        reads.join().await,
        parent,
        || async { Ok(snapshot(parent, Some("old"), 1)) },
        |_| async { true },
    )
    .await
    .expect("first");
    first.clear();
    let changed = tokio::sync::Notify::new();
    let mut sibling = Box::pin(read(
        Arc::clone(&group),
        parent,
        || async { Ok(snapshot(parent, Some("new"), 2)) },
        |revision| {
            let changed = &changed;
            async move {
                changed.notified().await;
                revision == "new"
            }
        },
    ));
    assert!(futures::poll!(&mut sibling).is_pending());
    changed.notify_one();
    let (items, reused) = sibling.await.expect("fresh read");
    assert_eq!(items.len(), 2);
    assert!(!reused);
    let (items, reused) = read(
        Arc::clone(&group),
        parent,
        || async { panic!("reuse refreshed snapshot") },
        |revision| async move { revision == "new" },
    )
    .await
    .expect("reuse");
    assert!(reused);
    assert_eq!(items.len(), 2);
    let (items, reused) = read(
        group,
        parent,
        || async { Ok(snapshot(parent, Some("newer"), 3)) },
        |_| async { false },
    )
    .await
    .expect("independent read");
    assert!(!reused);
    assert_eq!(items.len(), 3);
}

#[tokio::test]
async fn missing_revision_or_wrong_parent_never_reuses_history() {
    let parent = ThreadId::new();
    for invalid in [
        snapshot(parent, None, 1),
        snapshot(ThreadId::new(), Some("other"), 1),
    ] {
        let group = ForkReads::default().join().await;
        assert!(group[0].set(invalid).is_ok());
        let (items, reused) = read(
            group,
            parent,
            || async { Ok(snapshot(parent, Some("current"), 2)) },
            |_| async { panic!("unrelated revision must not be checked") },
        )
        .await
        .expect("fresh read");
        assert_eq!(items.len(), 2);
        assert!(!reused);
    }
}

#[tokio::test]
async fn queued_forks_share_only_a_barrier_started_after_their_writes() {
    let reads = ForkReads::default();
    // Hold the writer until two siblings have registered their writes.
    let writer = reads.flushed.lock().await;
    let (release, gate) = tokio::sync::oneshot::channel();
    let mut first = Box::pin(reads.flush(async {
        gate.await.expect("release first flush");
        Ok(true)
    }));
    let mut second = Box::pin(reads.flush(async { panic!("already covered") }));
    assert!(futures::poll!(&mut first).is_pending());
    assert!(futures::poll!(&mut second).is_pending());
    drop(writer);
    assert!(futures::poll!(&mut first).is_pending());

    // Simulate another tool call appending to the parent during the first flush.
    let mut later = Box::pin(reads.flush(async { Ok(true) }));
    assert!(futures::poll!(&mut later).is_pending());
    release.send(()).expect("leader still waiting");
    assert!(!first.await.expect("first flush"));
    assert!(second.await.expect("covered by first"));
    assert!(!later.await.expect("requires a new flush"));
}

#[tokio::test]
async fn failed_or_cancelled_parent_barriers_do_not_cover_waiters() {
    let reads = ForkReads::default();
    let writer = reads.flushed.lock().await;
    let mut cancelled = Box::pin(reads.flush(std::future::pending()));
    let mut failed = Box::pin(reads.flush(async { Err(std::io::Error::other("flush failed")) }));
    let mut incomplete = Box::pin(reads.flush(async { Ok(false) }));
    let mut retry = Box::pin(reads.flush(async { Ok(true) }));
    assert!(futures::poll!(&mut cancelled).is_pending());
    assert!(futures::poll!(&mut failed).is_pending());
    assert!(futures::poll!(&mut incomplete).is_pending());
    assert!(futures::poll!(&mut retry).is_pending());
    drop(writer);
    assert!(futures::poll!(&mut cancelled).is_pending());
    drop(cancelled);
    assert!(failed.await.is_err());
    assert!(!incomplete.await.expect("materialization failed"));
    assert!(!retry.await.expect("retry succeeds"));
}
