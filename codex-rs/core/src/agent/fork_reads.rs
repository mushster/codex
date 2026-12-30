//! Coalesce overlapping reads of the same parent's paginated model context.
//! Each caller still flushes its own writes and sanitizes its own owned items.
use codex_history::RolloutItem;
use codex_protocol::ThreadId;
use codex_protocol::error::Result as CodexResult;
use codex_thread_store::StoredModelContext;
use std::sync::Arc;
use std::sync::Weak;
use tokio::sync::Mutex;
use tokio::sync::OnceCell;

// Parent writes can overlap the first read as additional tool calls arrive.
// Coalesce one refresh, then fall back independently if the parent is still moving.
type Reads = [OnceCell<StoredModelContext>; 2];

#[derive(Default)]
pub(super) struct ForkReads(Mutex<Weak<Reads>>);

impl ForkReads {
    // The parent never keeps rollout data alive between bursts of concurrent forks.
    pub(super) async fn join(&self) -> Arc<Reads> {
        let mut current = self.0.lock().await;
        if let Some(read) = current.upgrade() {
            return read;
        }
        let read = Arc::new(Reads::default());
        *current = Arc::downgrade(&read);
        read
    }
}

/// Call only after this fork's durability barrier. If the reader is cancelled or fails,
/// OnceCell lets another waiter initialize from its own store read.
pub(super) async fn read<L, V>(
    group: Arc<Reads>,
    parent: ThreadId,
    load: impl Fn() -> L,
    current: impl Fn(String) -> V,
) -> CodexResult<(Vec<RolloutItem>, bool)>
where
    L: Future<Output = CodexResult<StoredModelContext>>,
    V: Future<Output = bool>,
{
    for (index, cell) in group.iter().enumerate() {
        let mut leader = false;
        let context = cell
            .get_or_try_init(|| {
                leader = true;
                load()
            })
            .await?;
        if !leader {
            let valid = match &context.revision {
                Some(revision) if context.thread_id == parent => current(revision.clone()).await,
                _ => false,
            };
            if !valid {
                continue;
            }
        }
        // Only the last reader can take ownership. All other children need a private
        // copy before applying their own roles and instruction overrides.
        let items = match Arc::try_unwrap(group) {
            Ok(mut cells) => cells[index].take().expect("initialized fork read").items,
            Err(cells) => cells[index]
                .get()
                .expect("initialized fork read")
                .items
                .clone(),
        };
        return Ok((items, !leader));
    }
    Ok((load().await?.items, false))
}

#[cfg(test)]
#[path = "fork_reads_tests.rs"]
mod tests;
