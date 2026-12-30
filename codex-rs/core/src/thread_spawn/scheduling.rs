//! Trace-only accounting for a native spawn future. This observes the controller,
//! not tasks it awaits. A wake during a poll counts only after that poll returns.
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::task::Context;
use std::task::Wake;
use std::task::Waker;
use std::time::Instant;

struct Probe {
    parent: Waker,
    origin: Instant,
    first_wake: AtomicU64,
}

impl Wake for Probe {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        let now = self.origin.elapsed().as_nanos() as u64;
        let _ =
            self.first_wake
                .compare_exchange(u64::MAX, now, Ordering::Relaxed, Ordering::Relaxed);
        self.parent.wake_by_ref();
    }
}

#[derive(Default)]
pub(super) struct Schedule {
    pub polls: u128,
    pub busy: u128,
    pub ready: u128,
    pub parked: u128,
    pub longest_ready: u128,
}

impl Schedule {
    pub(super) async fn measure<F: Future + Unpin>(&mut self, mut future: F) -> F::Output {
        let origin = Instant::now();
        let mut probe: Option<Arc<Probe>> = None;
        let mut previous = 0;
        std::future::poll_fn(|cx| {
            let start = origin.elapsed().as_nanos();
            if let Some(p) = &probe {
                // An outer future can also cause a poll without waking this future.
                let wake = u128::from(p.first_wake.swap(u64::MAX, Ordering::Relaxed));
                let ready = start - wake.clamp(previous, start);
                self.ready += ready;
                self.longest_ready = self.longest_ready.max(ready);
                self.parked += start - previous - ready;
            }
            if probe
                .as_ref()
                .is_some_and(|p| !p.parent.will_wake(cx.waker()))
            {
                probe = None;
            }
            let p = probe.get_or_insert_with(|| {
                Arc::new(Probe {
                    parent: cx.waker().clone(),
                    origin,
                    first_wake: AtomicU64::new(u64::MAX),
                })
            });
            let waker = Waker::from(Arc::clone(p));
            let result = std::pin::Pin::new(&mut future).poll(&mut Context::from_waker(&waker));
            previous = origin.elapsed().as_nanos();
            self.busy += previous - start;
            self.polls += 1;
            result
        })
        .await
    }
}
