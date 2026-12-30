//! Bounded retries for SQLite operations that can safely restart on external contention.
//! Callers must complete one atomic transaction (or only open a connection) per attempt.
//! Never retry cancellation: a commit whose result was not received may have succeeded.

use std::error::Error as StdError;
use std::future::Future;
use std::time::Duration;
use std::time::Instant;

use super::SqliteConfig;
use codex_protocol::ThreadId;

use sqlx::Execute;
use sqlx::Executor;
use sqlx::FromRow;
use sqlx::Sqlite;
use sqlx::SqlitePool;
use sqlx::Transaction;
use sqlx::error::DatabaseError;
use sqlx::query::Query;
use sqlx::query::QueryAs;
use sqlx::sqlite::SqliteArguments;
use sqlx::sqlite::SqliteError;
use sqlx::sqlite::SqliteQueryResult;
use sqlx::sqlite::SqliteRow;

/// SQLite writer admission for pools shared by the state and thread stores.
/// Implementations must acquire the writer slot before any read snapshot and
/// retry only admission, never an already-started transaction or external effects.
pub trait SqlitePoolWriteExt {
    fn begin_immediate(
        &self,
    ) -> impl Future<Output = Result<Transaction<'static, Sqlite>, sqlx::Error>> + Send;
}

impl SqlitePoolWriteExt for SqlitePool {
    async fn begin_immediate(&self) -> Result<Transaction<'static, Sqlite>, sqlx::Error> {
        retry_when(
            || self.begin_with("BEGIN IMMEDIATE"),
            |error| is_busy(error),
        )
        .await
    }
}

impl SqliteConfig {
    async fn spawn_permit(&self) -> Result<Option<tokio::sync::SemaphorePermit<'_>>, sqlx::Error> {
        match &self.spawn_writers {
            Some(gate) => Ok(Some(
                gate.acquire().await.map_err(|_| sqlx::Error::PoolClosed)?,
            )),
            None => Ok(None),
        }
    }

    /// Acquire before polling the pool. Only retry BEGIN, dropping the permit
    /// before backoff. The caller retains the successful permit through commit.
    pub(crate) async fn begin_attachment_copy(
        &self,
        pool: &SqlitePool,
    ) -> Result<
        (
            Transaction<'static, Sqlite>,
            Option<tokio::sync::SemaphorePermit<'_>>,
        ),
        sqlx::Error,
    > {
        if !self.admit_attachment_writes {
            return Ok((pool.begin_immediate().await?, None));
        }
        retry_when(
            || async {
                let permit = self.spawn_permit().await?;
                let tx = pool.begin_with("BEGIN IMMEDIATE").await?;
                Ok((tx, permit))
            },
            |error| is_busy(error),
        )
        .await
    }
}

/// Queue before polling SQLx so a waiting writer holds neither a pooled
/// connection nor a SQLite lock. Each busy retry acquires a fresh permit.
async fn spawn_attempt<T>(
    config: &SqliteConfig,
    thread: ThreadId,
    operation: &'static str,
    write: impl Future<Output = Result<T, sqlx::Error>>,
) -> Result<T, sqlx::Error> {
    let queued = Instant::now();
    let permit = config.spawn_permit().await?;
    let admitted = Instant::now();
    let result = write.await;
    let finished = Instant::now();
    drop(permit);
    tracing::trace!(
        name: "agent.spawn.sqlite",
        child_thread_id = %thread,
        operation,
        queue_ns = admitted.duration_since(queued).as_nanos(),
        write_ns = finished.duration_since(admitted).as_nanos(),
        failed = u128::from(result.is_err()),
    );
    result
}

/// Safe retry boundaries for single prepared SQLite writes, including RETURNING.
/// Implementations decode their row before committing, just as SQLx does in an
/// explicit transaction. Never use this for multiple statements or existing
/// transactions; those must keep using their transaction's connection.
pub(crate) trait SqliteWriteQueryExt<'q>: Execute<'q, Sqlite> + 'q {
    type Output: Send;

    fn decode_returning_row(row: SqliteRow) -> Result<Self::Output, sqlx::Error>;

    /// Retry a standalone autocommit write with exactly the same bound inputs.
    fn execute_with_busy_retry<'e>(
        self,
        pool: &'e SqlitePool,
    ) -> impl Future<Output = Result<SqliteQueryResult, sqlx::Error>> + Send + 'e
    where
        'q: 'e,
    {
        self.execute_with_admission(pool, None)
    }

    fn execute_with_admission<'e>(
        mut self,
        pool: &'e SqlitePool,
        spawn: Option<(&'e SqliteConfig, ThreadId, &'static str)>,
    ) -> impl Future<Output = Result<SqliteQueryResult, sqlx::Error>> + Send + 'e
    where
        'q: 'e,
    {
        async move {
            let persistent = Execute::persistent(&self);
            let arguments = self
                .take_arguments()
                .map_err(sqlx::Error::Encode)?
                .unwrap_or_default();
            let sql = self.sql();
            retry_when(
                || {
                    let query =
                        sqlx::query_with(sql.clone(), arguments.clone()).persistent(persistent);
                    async move {
                        let write = query.execute(pool);
                        match spawn {
                            Some((config, id, op)) => spawn_attempt(config, id, op, write).await,
                            None => write.await,
                        }
                    }
                },
                |error| is_busy(error),
            )
            .await
        }
    }

    /// Execute a single metadata upsert returning whether its spawn edge exists.
    /// Drain the statement through SQLITE_DONE before trusting the flag. A commit
    /// error may arrive after the RETURNING row, including a retryable BUSY.
    fn upsert_with_edge_check<'e>(
        mut self,
        pool: &'e SqlitePool,
        config: &'e SqliteConfig,
        id: ThreadId,
    ) -> impl Future<Output = Result<bool, sqlx::Error>> + Send + 'e
    where
        'q: 'e,
    {
        async move {
            let arguments = self
                .take_arguments()
                .map_err(sqlx::Error::Encode)?
                .unwrap_or_default();
            let sql = self.sql();
            let rows = retry_when(
                || {
                    let query =
                        sqlx::query_scalar_with::<_, bool, _>(sql.clone(), arguments.clone());
                    spawn_attempt(config, id, "metadata", query.fetch_all(pool))
                },
                |error| is_busy(error),
            )
            .await?;
            match rows.as_slice() {
                [exists] => Ok(*exists),
                _ => Err(sqlx::Error::Protocol("expected one spawn edge flag".into())),
            }
        }
    }

    /// Reserve the writer slot for a RETURNING write; expose its row only after commit.
    fn fetch_one_write<'e>(
        self,
        pool: &'e SqlitePool,
    ) -> impl Future<Output = Result<Self::Output, sqlx::Error>> + Send + 'e
    where
        'q: 'e,
    {
        async move {
            let mut tx = pool.begin_immediate().await?;
            let row = (&mut *tx).fetch_one(self).await?;
            let output = Self::decode_returning_row(row)?;
            tx.commit().await?;
            Ok(output)
        }
    }

    /// As with fetch_one_write, but commit a write that returns no row too.
    fn fetch_optional_write<'e>(
        self,
        pool: &'e SqlitePool,
    ) -> impl Future<Output = Result<Option<Self::Output>, sqlx::Error>> + Send + 'e
    where
        'q: 'e,
    {
        async move {
            let mut tx = pool.begin_immediate().await?;
            let row = (&mut *tx).fetch_optional(self).await?;
            let output = row.map(Self::decode_returning_row).transpose()?;
            tx.commit().await?;
            Ok(output)
        }
    }
}

impl<'q> SqliteWriteQueryExt<'q> for Query<'q, Sqlite, SqliteArguments> {
    type Output = SqliteRow;

    fn decode_returning_row(row: SqliteRow) -> Result<Self::Output, sqlx::Error> {
        Ok(row)
    }
}

impl<'q, O> SqliteWriteQueryExt<'q> for QueryAs<'q, Sqlite, O, SqliteArguments>
where
    O: Send + Unpin + for<'r> FromRow<'r, SqliteRow> + 'q,
{
    type Output = O;

    fn decode_returning_row(row: SqliteRow) -> Result<Self::Output, sqlx::Error> {
        O::from_row(&row)
    }
}

/// Retries only received SQLite BUSY errors. Each operation must drop or roll back
/// its transaction before returning an error so even BUSY_SNAPSHOT starts fresh.
/// SQLite already waits up to five seconds per lock; allow two more attempts.
pub async fn retry_on_busy<T, F, Fut>(operation: F) -> anyhow::Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = anyhow::Result<T>>,
{
    retry_when(operation, |error| error.chain().any(is_busy)).await
}

async fn retry_when<T, E, F, Fut>(
    mut operation: F,
    is_retryable: impl Fn(&E) -> bool,
) -> Result<T, E>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T, E>>,
{
    let mut delays = [Duration::from_millis(100), Duration::from_millis(200)].into_iter();
    loop {
        match operation().await {
            Ok(value) => return Ok(value),
            Err(error) => {
                if is_retryable(&error)
                    && let Some(delay) = delays.next()
                {
                    tokio::time::sleep(delay).await;
                    continue;
                }
                return Err(error);
            }
        }
    }
}

fn is_busy(source: &(dyn StdError + 'static)) -> bool {
    let Some(sqlite_error) = source
        .downcast_ref::<sqlx::Error>()
        .and_then(sqlx::Error::as_database_error)
        .and_then(|database_error| database_error.try_downcast_ref::<SqliteError>())
    else {
        return false;
    };
    matches!(
        sqlite_error
            .code()
            .and_then(|code| code.parse::<i32>().ok()),
        Some(
            libsqlite3_sys::SQLITE_BUSY
                | libsqlite3_sys::SQLITE_BUSY_RECOVERY
                | libsqlite3_sys::SQLITE_BUSY_SNAPSHOT
                | libsqlite3_sys::SQLITE_BUSY_TIMEOUT
        )
    )
}

#[cfg(test)]
#[path = "retry_tests.rs"]
mod tests;
