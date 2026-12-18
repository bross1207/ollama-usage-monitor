//! Background threads: the poller that watches Ollama and the machine,
//! the benchmark runner, and one-off model actions. Each sends messages to
//! the UI over a channel and then asks it to repaint.

use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::metrics::{RequestRecord, Sniffer, Source};
use crate::ollama::{Client, InstalledModel, RunningModel};
use crate::sysmon::{SysMonitor, SysSample};

pub type Wake = Arc<dyn Fn() + Send + Sync>;

#[derive(Debug)]
pub enum Msg {
    /// Ollama's version, or why it can't be reached.
    Status(Result<String, String>),
    Running(Vec<RunningModel>),
    Installed(Vec<InstalledModel>),
    Sys(SysSample),
    Bench(BenchEvent),
    /// Outcome of a load or unload, as a sentence for the status line.
    Action(Result<String, String>),
}

#[derive(Debug)]
pub enum BenchEvent {
    Text { delta: String, chunks: u64, live_tokens_per_sec: Option<f64> },
    Finished(RequestRecord),
}

const TICK: Duration = Duration::from_secs(1);
/// Loaded models are checked every this many ticks.
const RUNNING_EVERY: u64 = 2;
/// Version and installed models change rarely.
const INSTALLED_EVERY: u64 = 30;

/// Starts the poller. Setting `refresh` makes the next tick fetch
/// everything. The thread ends when the receiving side is dropped.
pub fn spawn_poller(client: Client, tx: Sender<Msg>, wake: Wake, refresh: Arc<AtomicBool>) {
    thread::spawn(move || {
        let mut monitor = SysMonitor::new();
        let mut tick: u64 = 0;
        loop {
            let started = Instant::now();
            let forced = refresh.swap(false, Ordering::Relaxed);

            if let Some(monitor) = monitor.as_mut() {
                // The first reading has no interval to measure CPU over.
                if tick > 0 && tx.send(Msg::Sys(monitor.sample())).is_err() {
                    return;
                }
            }

            let mut messages = Vec::new();
            if forced || tick % INSTALLED_EVERY == 0 {
                let version = client.version();
                let reachable = version.is_ok();
                messages.push(Msg::Status(version));
                if reachable {
                    if let Ok(models) = client.installed() {
                        messages.push(Msg::Installed(models));
                    }
                }
            }
            if forced || tick % RUNNING_EVERY == 0 {
                match client.running() {
                    Ok(models) => messages.push(Msg::Running(models)),
                    Err(error) => {
                        messages.push(Msg::Running(Vec::new()));
                        messages.push(Msg::Status(Err(error)));
                    }
                }
            }
            for message in messages {
                if tx.send(message).is_err() {
                    return;
                }
            }
            wake();

            tick += 1;
            // Keep a steady beat, but wake early for a refresh request.
            while started.elapsed() < TICK && !refresh.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(50));
            }
        }
    });
}

/// Loads or unloads a model in the background and reports the outcome.
pub fn spawn_action(client: Client, model: String, load: bool, tx: Sender<Msg>, wake: Wake, refresh: Arc<AtomicBool>) {
    thread::spawn(move || {
        let result = if load { client.load(&model) } else { client.unload(&model) };
        let verb = if load { "Loaded" } else { "Unloaded" };
        let outcome = result
            .map(|()| format!("{verb} {model}"))
            .map_err(|error| format!("{model}: {error}"));
        let _ = tx.send(Msg::Action(outcome));
        refresh.store(true, Ordering::Relaxed);
        wake();
    });
}

/// Runs one streamed chat against `model` and reports text as it arrives,
/// then the finished record. Setting `cancel` stops it.
pub fn spawn_benchmark(
    client: Client,
    model: String,
    prompt: String,
    max_tokens: u32,
    tx: Sender<Msg>,
    wake: Wake,
    cancel: Arc<AtomicBool>,
) {
    thread::spawn(move || {
        let started = Instant::now();
        let started_unix_ms = chrono::Utc::now().timestamp_millis();
        let mut sniffer = Sniffer::new(started);
        let mut status = 0;
        let mut error = None;

        match client.chat_stream(&model, &prompt, max_tokens) {
            Err(message) => error = Some(message),
            Ok((code, reader)) => {
                status = code;
                let mut reader = BufReader::new(reader);
                let mut line = String::new();
                loop {
                    if cancel.load(Ordering::Relaxed) {
                        error = Some("stopped".into());
                        break; // dropping the reader closes the connection
                    }
                    line.clear();
                    match reader.read_line(&mut line) {
                        Ok(0) => break,
                        Ok(_) => {
                            sniffer.feed(line.as_bytes());
                            let delta = generated_text(&line);
                            let event = BenchEvent::Text {
                                delta,
                                chunks: sniffer.chunks,
                                live_tokens_per_sec: sniffer.live_rate(Instant::now()),
                            };
                            if tx.send(Msg::Bench(event)).is_err() {
                                return;
                            }
                            wake();
                        }
                        Err(read_error) => {
                            error = Some(read_error.to_string());
                            break;
                        }
                    }
                }
            }
        }

        let record = sniffer.finish(
            started_unix_ms,
            Source::Benchmark,
            "/api/chat",
            Some(model),
            status,
            error,
            Instant::now(),
        );
        let _ = tx.send(Msg::Bench(BenchEvent::Finished(record)));
        wake();
    });
}

/// The text one streamed chat line adds: thinking first, then the answer.
fn generated_text(line: &str) -> String {
    let Ok(value) = serde_json::from_str::<Value>(line.trim()) else {
        return String::new();
    };
    let message = &value["message"];
    let mut text = String::new();
    for field in ["thinking", "content"] {
        if let Some(part) = message[field].as_str() {
            text.push_str(part);
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pulls_text_out_of_stream_lines() {
        assert_eq!(generated_text(r#"{"message":{"role":"assistant","content":"Hello"},"done":false}"#), "Hello");
        assert_eq!(generated_text(r#"{"message":{"role":"assistant","content":"","thinking":"Hmm"},"done":false}"#), "Hmm");
        assert_eq!(generated_text(r#"{"message":{"content":""},"done":true,"eval_count":4}"#), "");
        assert_eq!(generated_text("not json"), "");
    }
}
