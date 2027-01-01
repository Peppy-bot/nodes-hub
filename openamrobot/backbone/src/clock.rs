use arm_control_core::clock::{Clock, Schedule};
use peppygen::clock::PeppyClock;
use std::time::{Duration, Instant};

pub fn readings(clock: PeppyClock) -> Clock {
    let timer = clock.clone();
    Clock::new(
        move || timer.monotonic(),
        move || clock.now().map_err(|e| e.to_string()),
    )
}

pub struct Instance(pub PeppyClock);

impl Schedule for Instance {
    type Steps = peppygen::clock::Steps;

    async fn started(&self) {
        self.0.started().await;
    }

    fn steps(&self, period: Duration) -> Result<Self::Steps, String> {
        self.0.steps(period).map_err(|error| error.to_string())
    }

    async fn next_step(steps: &mut Self::Steps) -> Instant {
        steps.next_step().await.at
    }

    fn steps_back(&self) -> u64 {
        self.0.steps_back()
    }

    async fn next_tick(&mut self) {
        self.0.next_tick().await;
    }
}

pub fn now_ns() -> Option<i64> {
    peppygen::clock::now_ns()
        .ok()
        .and_then(|now| i64::try_from(now).ok())
}
