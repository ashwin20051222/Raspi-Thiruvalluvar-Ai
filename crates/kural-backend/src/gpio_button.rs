//! Optional Raspberry Pi hardware push-to-talk button (Input Way #2).
//!
//! Designed for a momentary normally-open SPST switch such as the **Green R13-507** wired between
//! **BCM GPIO 26 (physical Pin 37)** and **GND (physical Pin 39)**. Never wire to 5V. Internal
//! pull-up is enabled so the line idles `HIGH` (3.3V) and pulls `LOW` (0V) while physically held
//! down.
//!
//! Behaviour:
//! - **Boot guard**: if already `LOW` at startup, waits for stable `HIGH` before arming.
//! - **Press (`HIGH -> LOW`, stable for `gpio_debounce_ms`, default 40 ms)**: if Input Way #1 or
//!   voice processing does not already own the microphone, starts continuous Push-to-Talk capture
//!   immediately (interrupting any active TTS playback).
//! - **Hold (`LOW`)**: records continuously until release or `gpio_max_hold_secs` (default 30 s).
//! - **Release (`LOW -> HIGH`, stable for `gpio_debounce_ms`)**: stops capture immediately; taps
//!   shorter than `gpio_min_hold_ms` (default 250 ms) are discarded silently, while valid holds submit
//!   the `16 kHz` PCM buffer into the shared voice pipeline (Start-screen routing or active-screen
//!   STT -> LLM -> TTS / Practice).
//! - **Edge + Polling resilience**: requests `Bias::PullUp` + `BothEdges`, with clean fallback to
//!   periodic polling if kernel edge interrupts are rejected or fail at runtime, so a press or
//!   release can never get stuck.
//! - **Non-Pi fallback**: on laptops or systems lacking a Raspberry Pi header `/dev/gpiochip*`
//!   (or `gpio` group permissions), logs once and returns `None` so Input Way #1 works normally.
#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Kernel-side glitch filter applied when the GPIO controller supports hardware debounce.
const KERNEL_DEBOUNCE: Duration = Duration::from_millis(5);
/// Idle wait slice when waiting for an interrupt/edge event or periodic shutdown check.
const IDLE_POLL_INTERVAL: Duration = Duration::from_millis(200);
/// Fine poll interval during an active debounce settle or hold duration cap window.
const ACTIVE_POLL_INTERVAL: Duration = Duration::from_millis(5);
/// Active-hold watchdog wake interval so `max_hold` cuts off promptly even without edges.
const HOLD_WATCHDOG_INTERVAL: Duration = Duration::from_millis(50);
/// Periodic level-check interval when operating in polling fallback mode without edge IRQs.
const POLL_FALLBACK_INTERVAL: Duration = Duration::from_millis(15);
/// Maximum queued edge events drained per wake so a noisy contact bounce cannot loop forever.
const MAX_EDGE_DRAIN_EVENTS: usize = 64;
/// Consecutive GPIO pin-level read failures tolerated before disabling the hardware listener cleanly.
const MAX_CONSECUTIVE_ERRORS: u32 = 5;

/// Map a standard Raspberry Pi 40-pin header BCM GPIO number to its physical header pin.
#[must_use]
pub(crate) const fn physical_header_pin(bcm: u16) -> Option<u8> {
    match bcm {
        2 => Some(3),
        3 => Some(5),
        4 => Some(7),
        14 => Some(8),
        15 => Some(10),
        17 => Some(11),
        18 => Some(12),
        27 => Some(13),
        22 => Some(15),
        23 => Some(16),
        24 => Some(18),
        10 => Some(19),
        9 => Some(21),
        25 => Some(22),
        11 => Some(23),
        8 => Some(24),
        7 => Some(26),
        0 => Some(27),
        1 => Some(28),
        5 => Some(29),
        6 => Some(31),
        12 => Some(32),
        13 => Some(33),
        19 => Some(35),
        16 => Some(36),
        26 => Some(37),
        20 => Some(38),
        21 => Some(40),
        _ => None,
    }
}

/// Runtime configuration for the Raspberry Pi GPIO Push-to-Talk switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GpioButtonConfig {
    pub enabled: bool,
    pub pin: u16,
    pub debounce_ms: u64,
    pub min_hold_ms: u64,
    pub max_hold_secs: u64,
}

impl Default for GpioButtonConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            pin: 26,
            debounce_ms: 40,
            min_hold_ms: 250,
            max_hold_secs: 30,
        }
    }
}

/// Physical pin electrical level sampled from the active-low pull-up input line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PinLevel {
    High,
    Low,
}

/// Commands emitted by [`PttStateMachine`] into the backend voice controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PttCommand {
    StartCapture,
    FinishCapture { hold_ms: u64 },
    DiscardShortTap { hold_ms: u64 },
    MaxHoldReached { hold_ms: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PttState {
    BootWaitingHigh {
        high_since: Option<Instant>,
    },
    Idle,
    DebouncingPress {
        since: Instant,
    },
    Holding {
        pressed_at: Instant,
    },
    DebouncingRelease {
        pressed_at: Instant,
        release_since: Instant,
    },
    IgnoredHold {
        high_since: Option<Instant>,
    },
    MaxHoldWaitingRelease {
        high_since: Option<Instant>,
    },
}

/// Deterministic symmetric-debounce Push-to-Talk state machine for an active-low switch.
#[derive(Debug)]
pub(crate) struct PttStateMachine {
    state: PttState,
    debounce: Duration,
    min_hold_ms: u64,
    max_hold: Duration,
}

impl PttStateMachine {
    /// Construct a new state machine starting with the sampled boot-time [`PinLevel`].
    ///
    /// If the line already reads [`PinLevel::Low`] at startup, it stays unarmed in
    /// `BootWaitingHigh` until a stable [`PinLevel::High`] release is observed.
    pub(crate) fn new(initial_level: PinLevel, cfg: GpioButtonConfig) -> Self {
        let state = match initial_level {
            PinLevel::High => PttState::Idle,
            PinLevel::Low => PttState::BootWaitingHigh { high_since: None },
        };
        Self {
            state,
            debounce: Duration::from_millis(cfg.debounce_ms),
            min_hold_ms: cfg.min_hold_ms,
            max_hold: Duration::from_secs(cfg.max_hold_secs.clamp(1, 300)),
        }
    }

    /// Return `true` when a Push-to-Talk hold is currently capturing audio.
    pub(crate) fn is_holding(&self) -> bool {
        matches!(
            self.state,
            PttState::Holding { .. } | PttState::DebouncingRelease { .. }
        )
    }

    /// Suggested wait timeout before the next sample at `now`.
    pub(crate) fn next_poll_timeout(&self, now: Instant) -> Duration {
        match self.state {
            PttState::DebouncingPress { since } => {
                let remaining = self
                    .debounce
                    .saturating_sub(now.saturating_duration_since(since));
                remaining.clamp(Duration::from_millis(1), ACTIVE_POLL_INTERVAL)
            }
            PttState::DebouncingRelease { release_since, .. } => {
                let remaining = self
                    .debounce
                    .saturating_sub(now.saturating_duration_since(release_since));
                remaining.clamp(Duration::from_millis(1), ACTIVE_POLL_INTERVAL)
            }
            PttState::BootWaitingHigh {
                high_since: Some(since),
            }
            | PttState::IgnoredHold {
                high_since: Some(since),
            }
            | PttState::MaxHoldWaitingRelease {
                high_since: Some(since),
            } => {
                let remaining = self
                    .debounce
                    .saturating_sub(now.saturating_duration_since(since));
                remaining.clamp(Duration::from_millis(1), ACTIVE_POLL_INTERVAL)
            }
            PttState::Holding { pressed_at } => {
                let remaining = self
                    .max_hold
                    .saturating_sub(now.saturating_duration_since(pressed_at));
                remaining.clamp(Duration::from_millis(1), HOLD_WATCHDOG_INTERVAL)
            }
            PttState::Idle
            | PttState::BootWaitingHigh { high_since: None }
            | PttState::IgnoredHold { high_since: None }
            | PttState::MaxHoldWaitingRelease { high_since: None } => IDLE_POLL_INTERVAL,
        }
    }

    /// Advance the state machine with the latest sampled pin `level` at `now`.
    pub(crate) fn step(
        &mut self,
        level: PinLevel,
        now: Instant,
        is_mic_busy: bool,
    ) -> Option<PttCommand> {
        match self.state {
            PttState::BootWaitingHigh { mut high_since } => {
                if wait_stable_high(&mut high_since, level, now, self.debounce) {
                    tracing::info!("GPIO push-to-talk line released after boot; switch armed");
                    self.state = PttState::Idle;
                } else {
                    self.state = PttState::BootWaitingHigh { high_since };
                }
                None
            }
            PttState::Idle => {
                if level == PinLevel::Low {
                    if self.debounce.is_zero() {
                        return self.begin_hold_or_ignore(now, is_mic_busy);
                    }
                    self.state = PttState::DebouncingPress { since: now };
                }
                None
            }
            PttState::DebouncingPress { since } => match level {
                PinLevel::High => {
                    self.state = PttState::Idle;
                    None
                }
                PinLevel::Low => {
                    if now.saturating_duration_since(since) >= self.debounce {
                        self.begin_hold_or_ignore(now, is_mic_busy)
                    } else {
                        None
                    }
                }
            },
            PttState::IgnoredHold { mut high_since } => {
                if wait_stable_high(&mut high_since, level, now, self.debounce) {
                    self.state = PttState::Idle;
                } else {
                    self.state = PttState::IgnoredHold { high_since };
                }
                None
            }
            PttState::Holding { pressed_at } => {
                let held = now.saturating_duration_since(pressed_at);
                if held >= self.max_hold {
                    self.state = PttState::MaxHoldWaitingRelease { high_since: None };
                    return Some(PttCommand::MaxHoldReached {
                        hold_ms: duration_ms_u64(held),
                    });
                }
                if level == PinLevel::High {
                    if self.debounce.is_zero() {
                        return Some(self.complete_release(pressed_at, now));
                    }
                    self.state = PttState::DebouncingRelease {
                        pressed_at,
                        release_since: now,
                    };
                }
                None
            }
            PttState::DebouncingRelease {
                pressed_at,
                release_since,
            } => match level {
                PinLevel::Low => {
                    let held = now.saturating_duration_since(pressed_at);
                    if held >= self.max_hold {
                        self.state = PttState::MaxHoldWaitingRelease { high_since: None };
                        Some(PttCommand::MaxHoldReached {
                            hold_ms: duration_ms_u64(held),
                        })
                    } else {
                        self.state = PttState::Holding { pressed_at };
                        None
                    }
                }
                PinLevel::High => {
                    if now.saturating_duration_since(release_since) >= self.debounce {
                        Some(self.complete_release(pressed_at, now))
                    } else {
                        None
                    }
                }
            },
            PttState::MaxHoldWaitingRelease { mut high_since } => {
                if wait_stable_high(&mut high_since, level, now, self.debounce) {
                    self.state = PttState::Idle;
                } else {
                    self.state = PttState::MaxHoldWaitingRelease { high_since };
                }
                None
            }
        }
    }

    fn begin_hold_or_ignore(&mut self, now: Instant, is_mic_busy: bool) -> Option<PttCommand> {
        if is_mic_busy {
            tracing::debug!(
                "Ignoring GPIO push-to-talk press because Input Way #1 or voice processing already owns mic"
            );
            self.state = PttState::IgnoredHold { high_since: None };
            None
        } else {
            self.state = PttState::Holding { pressed_at: now };
            Some(PttCommand::StartCapture)
        }
    }

    fn complete_release(&mut self, pressed_at: Instant, now: Instant) -> PttCommand {
        let hold_ms = duration_ms_u64(now.saturating_duration_since(pressed_at));
        self.state = PttState::Idle;
        if hold_ms < self.min_hold_ms {
            PttCommand::DiscardShortTap { hold_ms }
        } else {
            PttCommand::FinishCapture { hold_ms }
        }
    }
}

fn wait_stable_high(
    high_since: &mut Option<Instant>,
    level: PinLevel,
    now: Instant,
    debounce: Duration,
) -> bool {
    match level {
        PinLevel::High => {
            let start = *high_since.get_or_insert(now);
            now.saturating_duration_since(start) >= debounce
        }
        PinLevel::Low => {
            *high_since = None;
            false
        }
    }
}

fn duration_ms_u64(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

/// Source of GPIO line levels and edge wakeups (the real GPIO line, or a fake in tests).
pub(crate) trait PttLineSource {
    /// Block up to `timeout` waiting for an edge interrupt, draining queued kernel events.
    fn wait_and_drain(&mut self, timeout: Duration) -> Result<(), String>;
    /// Read the authoritative current electrical pin level (`High` idle pull-up / `Low` pressed).
    fn read_level(&mut self) -> Result<PinLevel, String>;
}

/// Run the Push-to-Talk listener loop until `stop` is set or repeated errors occur.
#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
pub(crate) fn run_ptt_loop<S, D, B>(
    source: &mut S,
    stop: &AtomicBool,
    cfg: GpioButtonConfig,
    dispatch: &D,
    is_mic_busy: &B,
) where
    S: PttLineSource,
    D: Fn(PttCommand),
    B: Fn() -> bool,
{
    run_ptt_loop_with_clock(source, stop, cfg, dispatch, is_mic_busy, &Instant::now);
}

pub(crate) fn run_ptt_loop_with_clock<S, D, B, C>(
    source: &mut S,
    stop: &AtomicBool,
    cfg: GpioButtonConfig,
    dispatch: &D,
    is_mic_busy: &B,
    clock: &C,
) where
    S: PttLineSource,
    D: Fn(PttCommand),
    B: Fn() -> bool,
    C: Fn() -> Instant,
{
    let physical_pin = physical_header_pin(cfg.pin);
    let initial = match source.read_level() {
        Ok(level) => level,
        Err(err) => {
            tracing::warn!(%err, bcm_pin = cfg.pin, ?physical_pin, "GPIO PTT initial pin read failed; disabling hardware button");
            return;
        }
    };
    if initial == PinLevel::Low {
        tracing::warn!(
            bcm_pin = cfg.pin,
            ?physical_pin,
            "GPIO PTT switch already LOW at startup; waiting for stable HIGH release before arming"
        );
    }

    let mut machine = PttStateMachine::new(initial, cfg);
    let mut consecutive_read_errors = 0_u32;
    let mut wait_err_logged = false;

    while !stop.load(Ordering::Acquire) {
        let timeout = machine.next_poll_timeout(clock());
        if let Err(err) = source.wait_and_drain(timeout) {
            if !wait_err_logged {
                tracing::warn!(
                    %err,
                    bcm_pin = cfg.pin,
                    ?physical_pin,
                    "GPIO PTT wait error; falling back to direct pin level polling"
                );
                wait_err_logged = true;
            } else {
                tracing::debug!(%err, bcm_pin = cfg.pin, "GPIO PTT wait fallback poll");
            }
            thread::sleep(timeout.min(POLL_FALLBACK_INTERVAL));
        }
        if stop.load(Ordering::Acquire) {
            break;
        }

        match source.read_level() {
            Ok(level) => {
                consecutive_read_errors = 0;
                if let Some(cmd) = machine.step(level, clock(), is_mic_busy()) {
                    match cmd {
                        PttCommand::StartCapture => {
                            tracing::info!(
                                bcm_pin = cfg.pin,
                                ?physical_pin,
                                "GPIO push-to-talk pressed -> capture started"
                            );
                        }
                        PttCommand::FinishCapture { hold_ms } => {
                            tracing::info!(
                                bcm_pin = cfg.pin,
                                ?physical_pin,
                                hold_ms,
                                "GPIO push-to-talk released -> submitting speech"
                            );
                        }
                        PttCommand::DiscardShortTap { hold_ms } => {
                            tracing::info!(
                                bcm_pin = cfg.pin,
                                ?physical_pin,
                                hold_ms,
                                min_hold_ms = cfg.min_hold_ms,
                                "GPIO short tap discarded silently"
                            );
                        }
                        PttCommand::MaxHoldReached { hold_ms } => {
                            tracing::info!(
                                bcm_pin = cfg.pin,
                                ?physical_pin,
                                hold_ms,
                                "GPIO push-to-talk max hold reached -> submitting speech"
                            );
                        }
                    }
                    dispatch(cmd);
                }
            }
            Err(err) => {
                consecutive_read_errors += 1;
                tracing::warn!(
                    %err,
                    bcm_pin = cfg.pin,
                    ?physical_pin,
                    consecutive_read_errors,
                    "GPIO PTT pin read failed"
                );
                if consecutive_read_errors >= MAX_CONSECUTIVE_ERRORS {
                    tracing::warn!(
                        bcm_pin = cfg.pin,
                        ?physical_pin,
                        "GPIO PTT listener stopping after repeated read errors"
                    );
                    if machine.is_holding() {
                        dispatch(PttCommand::DiscardShortTap { hold_ms: 0 });
                    }
                    return;
                }
                thread::sleep(Duration::from_millis(20));
            }
        }
    }

    if machine.is_holding() {
        dispatch(PttCommand::DiscardShortTap { hold_ms: 0 });
    }
}

/// Handle to the running listener thread; stops and joins it on [`GpioButtonListener::stop`].
pub(crate) struct GpioButtonListener {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl GpioButtonListener {
    /// Ask the listener to stop and wait for the thread (bounded by the poll interval).
    pub(crate) fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(join) = self.thread.take() {
            let _ = join.join();
        }
    }
}

impl Drop for GpioButtonListener {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Whether a GPIO chip label identifies the Raspberry Pi 40-pin header controller.
///
/// Pi 5 exposes the header through the RP1 chip; earlier boards use the BCM2835/BCM2711 pin
/// controller. The Pi 5 SoC chip (`pinctrl-bcm2712`) is deliberately not matched because it does
/// not drive the header.
pub(crate) fn is_raspberry_pi_header_chip(label: &str) -> bool {
    matches!(
        label.trim(),
        "pinctrl-rp1" | "pinctrl-bcm2711" | "pinctrl-bcm2835"
    )
}

/// Start the Push-to-Talk GPIO listener if enabled and a Raspberry Pi header GPIO chip is available.
///
/// `dispatch` sends PTT events to the backend controller and `is_mic_busy` checks whether Input
/// Way #1 (or active voice processing) already owns the microphone. Returns `None` cleanly on any
/// non-Pi host or unavailable GPIO configuration.
pub(crate) fn spawn_listener<D, B>(
    cfg: GpioButtonConfig,
    dispatch: D,
    is_mic_busy: B,
) -> Option<GpioButtonListener>
where
    D: Fn(PttCommand) + Send + 'static,
    B: Fn() -> bool + Send + 'static,
{
    if !cfg.enabled {
        tracing::info!("GPIO push-to-talk button disabled in config");
        return None;
    }
    spawn_hardware_listener(cfg, dispatch, is_mic_busy)
}

#[cfg(not(target_os = "linux"))]
fn spawn_hardware_listener<D, B>(
    _cfg: GpioButtonConfig,
    _dispatch: D,
    _is_mic_busy: B,
) -> Option<GpioButtonListener>
where
    D: Fn(PttCommand) + Send + 'static,
    B: Fn() -> bool + Send + 'static,
{
    tracing::info!("GPIO push-to-talk unsupported on this OS; disabling hardware button");
    None
}

#[cfg(target_os = "linux")]
fn spawn_hardware_listener<D, B>(
    cfg: GpioButtonConfig,
    dispatch: D,
    is_mic_busy: B,
) -> Option<GpioButtonListener>
where
    D: Fn(PttCommand) + Send + 'static,
    B: Fn() -> bool + Send + 'static,
{
    let (mut source, chip_name, chip_label, mode) = match hardware::open(cfg.pin) {
        hardware::Opened::Armed {
            source,
            chip_name,
            chip_label,
            mode,
        } => (source, chip_name, chip_label, mode),
        hardware::Opened::NoHeaderChip => {
            tracing::info!(
                "No Raspberry Pi GPIO header chip found; hardware push-to-talk disabled"
            );
            return None;
        }
        hardware::Opened::Unavailable(reason) => {
            tracing::warn!(
                bcm_pin = cfg.pin,
                physical_pin = physical_header_pin(cfg.pin),
                %reason,
                "GPIO push-to-talk unavailable; continuing with on-screen mic only"
            );
            return None;
        }
    };
    let physical_pin = physical_header_pin(cfg.pin);
    tracing::info!(
        bcm_pin = cfg.pin,
        ?physical_pin,
        pull_up = true,
        mode,
        debounce_ms = cfg.debounce_ms,
        min_hold_ms = cfg.min_hold_ms,
        max_hold_secs = cfg.max_hold_secs,
        chip = %chip_name,
        chip_label = %chip_label,
        "GPIO push-to-talk armed (active-LOW pull-up between BCM GPIO{} / Physical Pin {} and GND)",
        cfg.pin,
        physical_pin.map_or_else(|| "?".to_string(), |p| p.to_string())
    );

    let stop = Arc::new(AtomicBool::new(false));
    let thread_stop = Arc::clone(&stop);
    let spawned = thread::Builder::new()
        .name("kural-gpio-button".to_string())
        .spawn(move || {
            run_ptt_loop(&mut source, &thread_stop, cfg, &dispatch, &is_mic_busy);
        });
    match spawned {
        Ok(join) => Some(GpioButtonListener {
            stop,
            thread: Some(join),
        }),
        Err(err) => {
            tracing::warn!(%err, "failed to spawn GPIO push-to-talk thread");
            None
        }
    }
}

#[cfg(target_os = "linux")]
mod hardware {
    use super::{
        KERNEL_DEBOUNCE, MAX_EDGE_DRAIN_EVENTS, POLL_FALLBACK_INTERVAL, PinLevel, PttLineSource,
        is_raspberry_pi_header_chip,
    };
    use gpiocdev::Request;
    use gpiocdev::chip::Chip;
    use gpiocdev::line::{Bias, EdgeDetection, Value};
    use std::path::PathBuf;
    use std::thread;
    use std::time::Duration;

    pub(super) enum Opened {
        Armed {
            source: GpioSource,
            chip_name: String,
            chip_label: String,
            mode: &'static str,
        },
        NoHeaderChip,
        Unavailable(String),
    }

    pub(super) struct GpioSource {
        request: Request,
        offset: u32,
        polling_only: bool,
    }

    impl PttLineSource for GpioSource {
        fn wait_and_drain(&mut self, timeout: Duration) -> Result<(), String> {
            if self.polling_only {
                thread::sleep(timeout.min(POLL_FALLBACK_INTERVAL));
                return Ok(());
            }
            match self.request.wait_edge_event(timeout) {
                Ok(true) => {
                    for _ in 0..MAX_EDGE_DRAIN_EVENTS {
                        match self.request.has_edge_event() {
                            Ok(true) => {
                                if let Err(err) = self.request.read_edge_event() {
                                    tracing::warn!(
                                        %err,
                                        bcm_pin = self.offset,
                                        "GPIO edge read failed; switching to polling fallback"
                                    );
                                    self.polling_only = true;
                                    break;
                                }
                            }
                            Ok(false) => break,
                            Err(err) => {
                                tracing::warn!(
                                    %err,
                                    bcm_pin = self.offset,
                                    "GPIO edge status check failed; switching to polling fallback"
                                );
                                self.polling_only = true;
                                break;
                            }
                        }
                    }
                    Ok(())
                }
                Ok(false) => Ok(()),
                Err(err) => {
                    tracing::warn!(
                        %err,
                        bcm_pin = self.offset,
                        "GPIO edge event wait failed; switching to polling fallback"
                    );
                    self.polling_only = true;
                    thread::sleep(timeout.min(POLL_FALLBACK_INTERVAL));
                    Ok(())
                }
            }
        }

        fn read_level(&mut self) -> Result<PinLevel, String> {
            self.request
                .value(self.offset)
                .map(|val| match val {
                    // Active-High polarity: pull-up idle (3.3V) = Active (High), pressed to GND = Inactive (Low).
                    Value::Active => PinLevel::High,
                    Value::Inactive => PinLevel::Low,
                })
                .map_err(|e| e.to_string())
        }
    }

    struct HeaderChip {
        path: PathBuf,
        name: String,
        label: String,
        num_lines: u32,
    }

    /// Find the Raspberry Pi header chip by label, remembering whether a chip was unreadable.
    fn find_header_chip() -> Result<Option<HeaderChip>, String> {
        let paths = gpiocdev::chip::chips().map_err(|e| e.to_string())?;
        let mut denied = false;
        for path in paths {
            let chip = match Chip::from_path(&path) {
                Ok(chip) => chip,
                Err(err) => {
                    if let gpiocdev::Error::Os(errno) = &err
                        && errno.0 == 13
                    {
                        denied = true;
                    }
                    continue;
                }
            };
            let Ok(info) = chip.info() else {
                continue;
            };
            if is_raspberry_pi_header_chip(&info.label) {
                return Ok(Some(HeaderChip {
                    path,
                    name: info.name,
                    label: info.label,
                    num_lines: info.num_lines,
                }));
            }
        }
        if denied {
            return Err(
                "permission denied opening /dev/gpiochip*; add the user to the `gpio` group"
                    .to_string(),
            );
        }
        Ok(None)
    }

    pub(super) fn open(pin: u16) -> Opened {
        let chip = match find_header_chip() {
            Ok(Some(chip)) => chip,
            Ok(None) => return Opened::NoHeaderChip,
            Err(reason) => return Opened::Unavailable(reason),
        };
        let offset = u32::from(pin);
        if offset >= chip.num_lines {
            return Opened::Unavailable(format!(
                "GPIO{pin} is out of range for {} ({} lines)",
                chip.name, chip.num_lines
            ));
        }

        let request_line = |with_edge: bool, with_kernel_debounce: bool| {
            let mut builder = Request::builder();
            builder
                .on_chip(chip.path.clone())
                .with_consumer("raspi-thiruvalluvar-ptt")
                .with_line(offset)
                .as_input()
                .with_bias(Bias::PullUp);
            if with_edge {
                builder.with_edge_detection(EdgeDetection::BothEdges);
                if with_kernel_debounce {
                    builder.with_debounce_period(KERNEL_DEBOUNCE);
                }
            }
            builder.request()
        };

        // 1. Both-edge interrupts + kernel debounce (optimal lowest-CPU path)
        // 2. Both-edge interrupts without kernel debounce (software 40 ms debounce still protects)
        // 3. Input pull-up polling fallback if kernel edge detection is unavailable
        let (request, polling_only, mode) = match request_line(true, true) {
            Ok(req) => (req, false, "edge+kernel-debounce+poll"),
            Err(_) => match request_line(true, false) {
                Ok(req) => (req, false, "edge+poll"),
                Err(_) => match request_line(false, false) {
                    Ok(req) => (req, true, "poll-fallback"),
                    Err(err) => {
                        let reason = match &err {
                            gpiocdev::Error::Os(errno) if errno.0 == 16 => format!(
                                "GPIO{pin} is already in use by another driver (for example an LCD or SPI device): {err}"
                            ),
                            other => other.to_string(),
                        };
                        return Opened::Unavailable(reason);
                    }
                },
            },
        };
        Opened::Armed {
            source: GpioSource {
                request,
                offset,
                polling_only,
            },
            chip_name: chip.name,
            chip_label: chip.label,
            mode,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU64;

    fn cfg_default() -> GpioButtonConfig {
        GpioButtonConfig::default()
    }

    #[test]
    fn boot_while_held_stays_unarmed_until_stable_high_release() {
        let t0 = Instant::now();
        let mut ptt = PttStateMachine::new(PinLevel::Low, cfg_default());

        // Still held low at boot -> never emits StartCapture.
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(500), false),
            None
        );

        // First High reading starts release debounce, not armed yet.
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(510), false),
            None
        );
        // Transient bounce back to Low resets boot release debounce.
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(530), false),
            None
        );
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(540), false),
            None
        );
        // Still only 30ms high -> not yet armed.
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(570), false),
            None
        );
        // 40ms stable High -> arms into Idle without firing any capture.
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(580), false),
            None
        );

        // A real press later now debounces cleanly and starts capture.
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(600), false),
            None
        );
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(640), false),
            Some(PttCommand::StartCapture)
        );
    }

    #[test]
    fn contact_bounce_on_press_and_release_is_rejected() {
        let t0 = Instant::now();
        let mut ptt = PttStateMachine::new(PinLevel::High, cfg_default());

        // Short 20ms press glitch bounces back High before 40ms debounce -> rejected.
        assert_eq!(ptt.step(PinLevel::Low, t0, false), None);
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(20), false),
            None
        );
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(25), false),
            None
        );
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(80), false),
            None
        );
        assert!(!ptt.is_holding());

        // Real press settles after 40ms.
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(100), false),
            None
        );
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(140), false),
            Some(PttCommand::StartCapture)
        );
        assert!(ptt.is_holding());

        // Release bounce for 15ms then back Low -> hold stays active!
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(500), false),
            None
        );
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(515), false),
            None
        );
        assert!(ptt.is_holding());

        // True release for >= 40ms finishes capture.
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(600), false),
            None
        );
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(640), false),
            Some(PttCommand::FinishCapture { hold_ms: 500 })
        );
        assert!(!ptt.is_holding());
    }

    #[test]
    fn short_tap_under_min_hold_is_discarded_silently() {
        let t0 = Instant::now();
        let mut ptt = PttStateMachine::new(PinLevel::High, cfg_default());

        assert_eq!(ptt.step(PinLevel::Low, t0, false), None);
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(40), false),
            Some(PttCommand::StartCapture)
        );
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(150), false),
            None
        );
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(190), false),
            Some(PttCommand::DiscardShortTap { hold_ms: 150 })
        );
    }

    #[test]
    fn valid_hold_and_release_emits_start_then_finish() {
        let t0 = Instant::now();
        let mut ptt = PttStateMachine::new(PinLevel::High, cfg_default());

        assert_eq!(ptt.step(PinLevel::Low, t0, false), None);
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(40), false),
            Some(PttCommand::StartCapture)
        );
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(800), false),
            None
        );
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(1200), false),
            None
        );
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(1240), false),
            Some(PttCommand::FinishCapture { hold_ms: 1200 })
        );
    }

    #[test]
    fn max_hold_cutoff_finishes_capture_and_waits_for_release() {
        let t0 = Instant::now();
        let mut cfg = cfg_default();
        cfg.max_hold_secs = 2;
        let mut ptt = PttStateMachine::new(PinLevel::High, cfg);

        assert_eq!(ptt.step(PinLevel::Low, t0, false), None);
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(40), false),
            Some(PttCommand::StartCapture)
        );
        // Reaching 2s cap cuts off capture immediately.
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(2040), false),
            Some(PttCommand::MaxHoldReached { hold_ms: 2000 })
        );
        assert!(!ptt.is_holding());
        // Still held Low -> never restarts or emits second Finish.
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(2500), false),
            None
        );
        // Released stably -> re-arms without extra command.
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(2600), false),
            None
        );
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(2640), false),
            None
        );

        // Subsequent press works cleanly.
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(2700), false),
            None
        );
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(2740), false),
            Some(PttCommand::StartCapture)
        );
    }

    #[test]
    fn mutual_exclusion_ignores_press_and_release_while_input_way_1_busy() {
        let t0 = Instant::now();
        let mut ptt = PttStateMachine::new(PinLevel::High, cfg_default());

        // Input Way #1 owns the mic (`is_mic_busy == true`).
        assert_eq!(ptt.step(PinLevel::Low, t0, true), None);
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(40), true),
            None
        );
        assert!(!ptt.is_holding());

        // Even if Input Way #1 finishes mid-hold, releasing that ignored hold must not emit Finish.
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(500), false),
            None
        );
        assert_eq!(
            ptt.step(PinLevel::High, t0 + Duration::from_millis(540), false),
            None
        );

        // Next press once idle works normally.
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(600), false),
            None
        );
        assert_eq!(
            ptt.step(PinLevel::Low, t0 + Duration::from_millis(640), false),
            Some(PttCommand::StartCapture)
        );
    }

    #[test]
    fn only_raspberry_pi_header_chips_are_matched() {
        assert!(is_raspberry_pi_header_chip("pinctrl-rp1"));
        assert!(is_raspberry_pi_header_chip("pinctrl-bcm2711"));
        assert!(is_raspberry_pi_header_chip("pinctrl-bcm2835\n"));
        assert!(!is_raspberry_pi_header_chip("pinctrl-bcm2712"));
        assert!(!is_raspberry_pi_header_chip("INT34C5:00"));
        assert!(!is_raspberry_pi_header_chip("pinctrl-sunxi"));
        assert!(!is_raspberry_pi_header_chip(""));
    }

    struct SimStep {
        advance_ms: u64,
        level: Result<PinLevel, &'static str>,
        wait_err: Option<&'static str>,
    }

    struct FakeLineSource {
        initial: PinLevel,
        initial_read: bool,
        steps: VecDeque<SimStep>,
        clock_ms: Arc<AtomicU64>,
        stop: Arc<AtomicBool>,
        last_level: PinLevel,
    }

    impl FakeLineSource {
        fn new(
            initial: PinLevel,
            steps: Vec<SimStep>,
            clock_ms: Arc<AtomicU64>,
            stop: Arc<AtomicBool>,
        ) -> Self {
            Self {
                initial,
                initial_read: false,
                steps: steps.into(),
                clock_ms,
                stop,
                last_level: initial,
            }
        }
    }

    impl PttLineSource for FakeLineSource {
        fn wait_and_drain(&mut self, _timeout: Duration) -> Result<(), String> {
            match self.steps.front() {
                None => {
                    self.stop.store(true, Ordering::Release);
                    Ok(())
                }
                Some(step) => {
                    self.clock_ms.fetch_add(step.advance_ms, Ordering::Relaxed);
                    if let Some(err) = step.wait_err {
                        self.steps.pop_front();
                        return Err(err.to_string());
                    }
                    Ok(())
                }
            }
        }

        fn read_level(&mut self) -> Result<PinLevel, String> {
            if !self.initial_read {
                self.initial_read = true;
                return Ok(self.initial);
            }
            if let Some(step) = self.steps.pop_front() {
                match step.level {
                    Ok(lvl) => {
                        self.last_level = lvl;
                        Ok(lvl)
                    }
                    Err(err) => Err(err.to_string()),
                }
            } else {
                Ok(self.last_level)
            }
        }
    }

    #[test]
    fn loop_drives_fake_line_source_and_gives_up_after_repeated_errors() {
        let base = Instant::now();
        let clock_ms = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let steps = vec![
            SimStep {
                advance_ms: 0,
                level: Ok(PinLevel::Low),
                wait_err: None,
            },
            SimStep {
                advance_ms: 40,
                level: Ok(PinLevel::Low),
                wait_err: None,
            },
            SimStep {
                advance_ms: 400,
                level: Ok(PinLevel::High),
                wait_err: None,
            },
            SimStep {
                advance_ms: 40,
                level: Ok(PinLevel::High),
                wait_err: None,
            },
        ];
        let mut source = FakeLineSource::new(
            PinLevel::High,
            steps,
            Arc::clone(&clock_ms),
            Arc::clone(&stop),
        );
        let cmds: Mutex<Vec<PttCommand>> = Mutex::new(Vec::new());
        run_ptt_loop_with_clock(
            &mut source,
            &stop,
            cfg_default(),
            &|cmd| cmds.lock().expect("lock").push(cmd),
            &|| false,
            &|| base + Duration::from_millis(clock_ms.load(Ordering::Relaxed)),
        );
        assert_eq!(
            cmds.into_inner().expect("cmds"),
            vec![
                PttCommand::StartCapture,
                PttCommand::FinishCapture { hold_ms: 440 },
            ]
        );

        let err_clock = Arc::new(AtomicU64::new(0));
        let err_stop = Arc::new(AtomicBool::new(false));
        let err_steps = (0..MAX_CONSECUTIVE_ERRORS)
            .map(|_| SimStep {
                advance_ms: 0,
                level: Ok(PinLevel::High),
                wait_err: Some("wait boom"),
            })
            .collect();
        let mut err_source = FakeLineSource::new(
            PinLevel::High,
            err_steps,
            Arc::clone(&err_clock),
            Arc::clone(&err_stop),
        );
        let err_cmds: Mutex<Vec<PttCommand>> = Mutex::new(Vec::new());
        run_ptt_loop_with_clock(
            &mut err_source,
            &err_stop,
            cfg_default(),
            &|cmd| err_cmds.lock().expect("lock").push(cmd),
            &|| false,
            &|| base + Duration::from_millis(err_clock.load(Ordering::Relaxed)),
        );
        assert!(err_cmds.into_inner().expect("err_cmds").is_empty());
    }

    #[test]
    fn default_pin_is_bcm_26_physical_pin_37() {
        let cfg = cfg_default();
        assert_eq!(cfg.pin, 26);
        assert_eq!(physical_header_pin(cfg.pin), Some(37));
        assert_eq!(physical_header_pin(26), Some(37));
    }

    #[test]
    fn polling_fallback_handles_edge_wait_failures_without_dropping_press_or_release() {
        let base = Instant::now();
        let clock_ms = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let steps = vec![
            SimStep {
                advance_ms: 0,
                level: Ok(PinLevel::Low),
                wait_err: Some("edge irq unavailable"),
            },
            SimStep {
                advance_ms: 40,
                level: Ok(PinLevel::Low),
                wait_err: Some("edge irq unavailable"),
            },
            SimStep {
                advance_ms: 400,
                level: Ok(PinLevel::High),
                wait_err: Some("edge irq unavailable"),
            },
            SimStep {
                advance_ms: 40,
                level: Ok(PinLevel::High),
                wait_err: Some("edge irq unavailable"),
            },
        ];
        // Build a wrapper source that keeps wait returning an error WITHOUT consuming the level step
        // so we prove run_ptt_loop_with_clock falls through to read_level() on wait errors.
        struct WaitErrPollingSource {
            inner: FakeLineSource,
        }
        impl PttLineSource for WaitErrPollingSource {
            fn wait_and_drain(&mut self, _timeout: Duration) -> Result<(), String> {
                match self.inner.steps.front() {
                    None => {
                        self.inner.stop.store(true, Ordering::Release);
                        Ok(())
                    }
                    Some(step) => {
                        self.inner
                            .clock_ms
                            .fetch_add(step.advance_ms, Ordering::Relaxed);
                        if let Some(err) = step.wait_err {
                            return Err(err.to_string());
                        }
                        Ok(())
                    }
                }
            }
            fn read_level(&mut self) -> Result<PinLevel, String> {
                self.inner.read_level()
            }
        }
        let mut source = WaitErrPollingSource {
            inner: FakeLineSource::new(
                PinLevel::High,
                steps,
                Arc::clone(&clock_ms),
                Arc::clone(&stop),
            ),
        };
        let cmds: Mutex<Vec<PttCommand>> = Mutex::new(Vec::new());
        run_ptt_loop_with_clock(
            &mut source,
            &stop,
            cfg_default(),
            &|cmd| cmds.lock().expect("lock").push(cmd),
            &|| false,
            &|| base + Duration::from_millis(clock_ms.load(Ordering::Relaxed)),
        );
        assert_eq!(
            cmds.into_inner().expect("cmds"),
            vec![
                PttCommand::StartCapture,
                PttCommand::FinishCapture { hold_ms: 440 },
            ]
        );
    }

    #[test]
    fn repeated_read_errors_stop_listener_and_discard_active_hold() {
        let base = Instant::now();
        let clock_ms = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let mut steps = vec![
            SimStep {
                advance_ms: 0,
                level: Ok(PinLevel::Low),
                wait_err: None,
            },
            SimStep {
                advance_ms: 40,
                level: Ok(PinLevel::Low),
                wait_err: None,
            },
        ];
        // Queue more than MAX_CONSECUTIVE_ERRORS read errors while holding.
        for _ in 0..(MAX_CONSECUTIVE_ERRORS + 4) {
            steps.push(SimStep {
                advance_ms: 15,
                level: Err("gpio read boom"),
                wait_err: None,
            });
        }
        let mut source = FakeLineSource::new(
            PinLevel::High,
            steps,
            Arc::clone(&clock_ms),
            Arc::clone(&stop),
        );
        let cmds: Mutex<Vec<PttCommand>> = Mutex::new(Vec::new());
        run_ptt_loop_with_clock(
            &mut source,
            &stop,
            cfg_default(),
            &|cmd| cmds.lock().expect("lock").push(cmd),
            &|| false,
            &|| base + Duration::from_millis(clock_ms.load(Ordering::Relaxed)),
        );
        assert_eq!(
            cmds.into_inner().expect("cmds"),
            vec![
                PttCommand::StartCapture,
                PttCommand::DiscardShortTap { hold_ms: 0 },
            ]
        );
    }

    #[test]
    fn disabled_or_absent_gpio_is_a_clean_noop() {
        let mut disabled_cfg = cfg_default();
        disabled_cfg.enabled = false;
        assert!(spawn_listener(disabled_cfg, |_| {}, || false).is_none());

        let listener = spawn_listener(cfg_default(), |_| {}, || false);
        if let Some(mut listener) = listener {
            listener.stop();
        }
    }
}
