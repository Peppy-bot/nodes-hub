//! The setpoints the stick sends as drive_link's leader: the stream of each
//! base's target toward it, and the release burst of zeros that ends the
//! stream.
//!
//! A base gets its stream while the stick wants it streamed. When a base
//! that got the stream stops getting it, it gets control_core's release
//! burst while it stays paired, through any hold of the base, and a stream
//! to it ends its burst.

use control_core::release_burst::ReleaseBurst;
use control_core::twist::PlanarTwist;
use peppygen::PeerInfo;

/// A step of the stream (ns): base_state's limiter steps at least every
/// 0.05 s, so a setpoint every 0.05 s, 20 Hz, reaches each step of the
/// slowest loop it allows.
pub(super) const STEP_NS: i64 = 50_000_000;

/// The stream toward one pair: the setpoint after the last is due at
/// `due_ns`.
#[derive(Debug)]
struct Streaming {
    to: PeerInfo,
    due_ns: i64,
}

/// The release burst of zeros toward one pair, on the node's clock: the
/// next zero due at `due_ns`.
#[derive(Debug)]
struct Burst {
    to: PeerInfo,
    release: ReleaseBurst<i64>,
    due_ns: i64,
}

/// The step after a setpoint due at `due_ns` that left at `now_ns`: one
/// step on, or one step after `now_ns` once the stream fell a step behind.
fn next_due(due_ns: i64, now_ns: i64) -> i64 {
    let next_ns = due_ns + STEP_NS;
    if next_ns > now_ns {
        next_ns
    } else {
        now_ns + STEP_NS
    }
}

/// The stick's streams and their bursts, one of each per pair at most.
#[derive(Debug, Default)]
pub struct Streams {
    streaming: Vec<Streaming>,
    bursts: Vec<Burst>,
}

impl Streams {
    /// One step at `now_ns`, the stick wanting each setpoint of `wanted`
    /// streamed to its pair, `listed` the pairs of the base slot: each
    /// setpoint to send now, with the pair it goes to.
    pub fn step(
        &mut self,
        now_ns: i64,
        wanted: &[(PeerInfo, PlanarTwist)],
        listed: &[&PeerInfo],
    ) -> Vec<(PeerInfo, PlanarTwist)> {
        let wants = |to: &PeerInfo| wanted.iter().any(|(pair, _)| pair == to);

        // A stream the stick no longer wants ends with the burst.
        let (kept, ended): (Vec<_>, Vec<_>) = std::mem::take(&mut self.streaming)
            .into_iter()
            .partition(|streaming| wants(&streaming.to));
        self.bursts.extend(ended.into_iter().map(|ended| Burst {
            to: ended.to,
            release: ReleaseBurst::starting_at(now_ns),
            due_ns: now_ns,
        }));
        // A burst gives way to a stream to its own pair, and ends with its
        // base's pair.
        self.bursts
            .retain(|burst| !wants(&burst.to) && listed.contains(&&burst.to));

        let mut sent = Vec::new();
        self.streaming = wanted
            .iter()
            .map(|(to, setpoint)| {
                let due_ns = kept
                    .iter()
                    .find(|streaming| streaming.to == *to)
                    .map_or(now_ns, |streaming| streaming.due_ns);
                let due_now = now_ns >= due_ns;
                if due_now {
                    sent.push((to.clone(), *setpoint));
                }
                Streaming {
                    to: to.clone(),
                    due_ns: if due_now {
                        next_due(due_ns, now_ns)
                    } else {
                        due_ns
                    },
                }
            })
            .collect();
        self.bursts = std::mem::take(&mut self.bursts)
            .into_iter()
            .filter_map(|burst| {
                if now_ns < burst.due_ns {
                    let release = burst.release.after_step_without_send(now_ns)?;
                    return Some(Burst { release, ..burst });
                }
                sent.push((burst.to.clone(), PlanarTwist::ZERO));
                let release = burst.release.after_send(now_ns)?;
                Some(Burst {
                    release,
                    due_ns: next_due(burst.due_ns, now_ns),
                    ..burst
                })
            })
            .collect();
        sent
    }

    /// Whether `to` gets a stream, its burst left out.
    pub fn streams_to(&self, to: &PeerInfo) -> bool {
        self.streaming.iter().any(|streaming| streaming.to == *to)
    }

    /// Whether `to` gets a stream or a burst.
    pub fn sends_to(&self, to: &PeerInfo) -> bool {
        self.streaming.iter().any(|streaming| streaming.to == *to)
            || self.bursts.iter().any(|burst| burst.to == *to)
    }
}
