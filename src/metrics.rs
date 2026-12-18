//! What one request to Ollama cost and how fast it ran.
//!
//! `Sniffer` reads a response body as it streams past (from the proxy or
//! the benchmark) and pulls the numbers out of it. It understands Ollama's
//! native API (`/api/chat`, `/api/generate`), the OpenAI-compatible API
//! (`/v1/chat/completions`) and the Anthropic-compatible API
//! (`/v1/messages`). No UI or network code here.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Source {
    /// A request from one of your apps, seen by the built-in proxy.
    Proxy,
    /// A benchmark run from the dashboard.
    Benchmark,
}

impl Source {
    pub fn label(self) -> &'static str {
        match self {
            Source::Proxy => "proxy",
            Source::Benchmark => "benchmark",
        }
    }
}

/// One finished request. Durations are milliseconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestRecord {
    /// When the request started, Unix time in milliseconds.
    pub started_unix_ms: i64,
    pub source: Source,
    pub endpoint: String,
    pub model: String,
    /// HTTP status, or 0 if Ollama could not be reached.
    pub status: u16,
    pub error: Option<String>,
    pub streamed: bool,
    /// Wall-clock time for the whole request, measured here.
    pub total_ms: f64,
    /// Wall-clock time until the first generated text arrived (streaming only).
    pub ttft_ms: Option<f64>,
    /// Time Ollama spent loading the model, if it had to.
    pub load_ms: Option<f64>,
    pub prompt_tokens: Option<u64>,
    /// Prompt tokens Ollama reused from its cache instead of re-reading.
    pub cached_prompt_tokens: Option<u64>,
    pub prompt_ms: Option<f64>,
    pub output_tokens: Option<u64>,
    pub eval_ms: Option<f64>,
    /// Generation speed: output tokens per second.
    pub tokens_per_sec: Option<f64>,
    /// True when the speed comes from Ollama's own timings; false when it
    /// is estimated from token counts and wall-clock time.
    pub exact: bool,
}

impl RequestRecord {
    pub fn ok(&self) -> bool {
        (200..300).contains(&self.status) && self.error.is_none()
    }

    /// Prompt reading speed in tokens per second, when known.
    pub fn prompt_tokens_per_sec(&self) -> Option<f64> {
        let (tokens, ms) = (self.prompt_tokens? as f64, self.prompt_ms?);
        (ms > 0.0 && tokens > 0.0).then(|| tokens / (ms / 1000.0))
    }
}

/// Reads a response body in pieces and collects usage numbers from it.
#[derive(Debug)]
pub struct Sniffer {
    started: Instant,
    pending: Vec<u8>,
    first_content: Option<Instant>,
    last_content: Option<Instant>,
    /// Streamed pieces of generated text seen so far. Ollama streams about
    /// one token per piece, so this approximates tokens while in flight.
    pub chunks: u64,
    lines: u64,
    model: Option<String>,
    error: Option<String>,
    load_ms: Option<f64>,
    prompt_tokens: Option<u64>,
    cached_prompt_tokens: Option<u64>,
    prompt_ms: Option<f64>,
    output_tokens: Option<u64>,
    eval_ms: Option<f64>,
    reported_rate: Option<f64>,
}

/// Bodies larger than this without a newline are not worth buffering
/// (for example a huge non-streamed completion); the tail is still parsed.
const MAX_PENDING: usize = 4 * 1024 * 1024;

impl Sniffer {
    pub fn new(started: Instant) -> Self {
        Sniffer {
            started,
            pending: Vec::new(),
            first_content: None,
            last_content: None,
            chunks: 0,
            lines: 0,
            model: None,
            error: None,
            load_ms: None,
            prompt_tokens: None,
            cached_prompt_tokens: None,
            prompt_ms: None,
            output_tokens: None,
            eval_ms: None,
            reported_rate: None,
        }
    }

    /// Feeds the next piece of the (already de-chunked) response body.
    pub fn feed(&mut self, bytes: &[u8]) {
        self.feed_at(bytes, Instant::now());
    }

    pub fn feed_at(&mut self, bytes: &[u8], now: Instant) {
        self.pending.extend_from_slice(bytes);
        while let Some(newline) = self.pending.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.pending.drain(..=newline).collect();
            self.observe_line(&line, now);
        }
        if self.pending.len() > MAX_PENDING {
            self.pending.clear();
        }
    }

    /// Seconds since the first generated text, and pieces seen: for a live
    /// "tokens per second so far" readout.
    pub fn live_rate(&self, now: Instant) -> Option<f64> {
        let first = self.first_content?;
        let seconds = now.duration_since(first).as_secs_f64();
        (self.chunks > 1 && seconds > 0.05).then(|| (self.chunks - 1) as f64 / seconds)
    }

    fn observe_line(&mut self, raw: &[u8], now: Instant) {
        let text = String::from_utf8_lossy(raw);
        let mut line = text.trim();
        // Server-sent events: "data: {...}", "event: name", "data: [DONE]".
        if let Some(rest) = line.strip_prefix("data:") {
            line = rest.trim();
        }
        if !line.starts_with('{') {
            return;
        }
        let Ok(value) = serde_json::from_str::<Value>(line) else {
            return;
        };
        self.lines += 1;

        if self.model.is_none() {
            let model = value["model"].as_str().or(value["message"]["model"].as_str());
            self.model = model.map(str::to_string);
        }
        match &value["error"] {
            Value::String(message) => self.error = Some(message.clone()),
            Value::Object(object) => {
                let message = object.get("message").and_then(Value::as_str).unwrap_or("error");
                self.error = Some(message.to_string());
            }
            _ => {}
        }

        if has_generated_text(&value) {
            self.chunks += 1;
            self.first_content.get_or_insert(now);
            self.last_content = Some(now);
        }

        let ns_to_ms = |v: &Value| v.as_f64().map(|ns| ns / 1e6);
        let set = |slot: &mut Option<u64>, v: &Value| {
            if let Some(n) = v.as_u64() {
                *slot = Some(n);
            }
        };

        // Ollama native: the final object carries counts and durations in ns.
        if value["done"] == Value::Bool(true) || value.get("total_duration").is_some() {
            set(&mut self.prompt_tokens, &value["prompt_eval_count"]);
            set(&mut self.cached_prompt_tokens, &value["prompt_eval_cached_count"]);
            set(&mut self.output_tokens, &value["eval_count"]);
            self.load_ms = ns_to_ms(&value["load_duration"]).or(self.load_ms);
            self.prompt_ms = ns_to_ms(&value["prompt_eval_duration"]).or(self.prompt_ms);
            self.eval_ms = ns_to_ms(&value["eval_duration"]).or(self.eval_ms);
        }

        // OpenAI-compatible and Anthropic-compatible usage blocks.
        for usage in [&value["usage"], &value["message"]["usage"]] {
            if !usage.is_object() {
                continue;
            }
            set(&mut self.prompt_tokens, &usage["prompt_tokens"]);
            set(&mut self.prompt_tokens, &usage["input_tokens"]);
            set(&mut self.output_tokens, &usage["completion_tokens"]);
            set(&mut self.output_tokens, &usage["output_tokens"]);
            set(&mut self.cached_prompt_tokens, &usage["prompt_tokens_details"]["cached_tokens"]);
            set(&mut self.cached_prompt_tokens, &usage["cache_read_input_tokens"]);
        }

        // Ollama adds exact timings to the last OpenAI-style chunk.
        let timings = &value["timings"];
        if timings.is_object() {
            set(&mut self.prompt_tokens, &timings["prompt_n"]);
            set(&mut self.output_tokens, &timings["predicted_n"]);
            self.prompt_ms = timings["prompt_ms"].as_f64().or(self.prompt_ms);
            self.eval_ms = timings["predicted_ms"].as_f64().or(self.eval_ms);
            self.reported_rate = timings["predicted_per_second"].as_f64().or(self.reported_rate);
        }
    }

    /// Closes the request and produces its record.
    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        mut self,
        started_unix_ms: i64,
        source: Source,
        endpoint: &str,
        request_model: Option<String>,
        status: u16,
        transport_error: Option<String>,
        ended: Instant,
    ) -> RequestRecord {
        // A non-streamed body has no trailing newline: parse what is left.
        if !self.pending.is_empty() {
            let rest = std::mem::take(&mut self.pending);
            self.observe_line(&rest, ended);
        }

        let total = ended.duration_since(self.started);
        let streamed = self.lines > 1;
        let ttft = if streamed { self.first_content } else { None }
            .map(|first| first.duration_since(self.started));

        let (tokens_per_sec, exact) = self.rate(streamed, total);
        RequestRecord {
            started_unix_ms,
            source,
            endpoint: endpoint.to_string(),
            model: request_model
                .filter(|m| !m.is_empty())
                .or(self.model)
                .unwrap_or_else(|| "unknown".into()),
            status,
            error: transport_error.or(self.error),
            streamed,
            total_ms: millis(total),
            ttft_ms: ttft.map(millis),
            load_ms: self.load_ms,
            prompt_tokens: self.prompt_tokens,
            cached_prompt_tokens: self.cached_prompt_tokens,
            prompt_ms: self.prompt_ms,
            output_tokens: self.output_tokens,
            eval_ms: self.eval_ms,
            tokens_per_sec,
            exact,
        }
    }

    /// Generation speed, best source first.
    fn rate(&self, streamed: bool, total: Duration) -> (Option<f64>, bool) {
        if let Some(rate) = self.reported_rate.filter(|r| r.is_finite() && *r > 0.0) {
            return (Some(rate), true);
        }
        let Some(tokens) = self.output_tokens.filter(|&t| t > 0) else {
            return (None, false);
        };
        if let Some(eval_ms) = self.eval_ms.filter(|&ms| ms > 0.0) {
            return (Some(tokens as f64 / (eval_ms / 1000.0)), true);
        }
        // No server timings (plain OpenAI or Anthropic format): estimate
        // from the time between the first and last streamed text.
        let seconds = match (streamed, self.first_content, self.last_content) {
            (true, Some(first), Some(last)) if last > first => {
                last.duration_since(first).as_secs_f64()
            }
            _ => total.as_secs_f64(),
        };
        ((seconds > 0.0).then(|| tokens as f64 / seconds), false)
    }
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

/// Does this streamed object carry newly generated text (answer or thinking)?
fn has_generated_text(value: &Value) -> bool {
    let non_empty = |v: &Value| v.as_str().is_some_and(|s| !s.is_empty());
    // Ollama native
    non_empty(&value["response"])
        || non_empty(&value["thinking"])
        || non_empty(&value["message"]["content"])
        || non_empty(&value["message"]["thinking"])
        || value["message"]["tool_calls"].is_array()
        // OpenAI-compatible
        || value["choices"].as_array().is_some_and(|choices| {
            choices.iter().any(|choice| {
                let delta = &choice["delta"];
                non_empty(&delta["content"])
                    || non_empty(&delta["reasoning"])
                    || non_empty(&delta["reasoning_content"])
                    || delta["tool_calls"].is_array()
                    || non_empty(&choice["text"])
            })
        })
        // Anthropic-compatible
        || value["type"] == "content_block_delta"
}

/// Pulls `"model"` out of a JSON request body.
pub fn model_from_request(body: &[u8]) -> Option<String> {
    let value: Value = serde_json::from_slice(body).ok()?;
    value["model"].as_str().map(str::to_string)
}

/// Middle value of a list; `None` if empty.
pub fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = values.len() / 2;
    Some(if values.len() % 2 == 1 { values[mid] } else { (values[mid - 1] + values[mid]) / 2.0 })
}

/// Per-model roll-up of a set of requests.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelSummary {
    pub model: String,
    pub requests: usize,
    pub errors: usize,
    pub median_tokens_per_sec: Option<f64>,
    pub best_tokens_per_sec: Option<f64>,
    pub median_ttft_ms: Option<f64>,
    pub median_prompt_tokens_per_sec: Option<f64>,
    pub output_tokens: u64,
    pub prompt_tokens: u64,
}

/// Summaries for every model in `records`, busiest first.
pub fn summarize<'a>(records: impl IntoIterator<Item = &'a RequestRecord>) -> Vec<ModelSummary> {
    let mut by_model: std::collections::BTreeMap<&str, Vec<&RequestRecord>> = Default::default();
    for record in records {
        by_model.entry(&record.model).or_default().push(record);
    }
    let mut summaries: Vec<ModelSummary> = by_model
        .into_iter()
        .map(|(model, records)| {
            let collect = |f: &dyn Fn(&RequestRecord) -> Option<f64>| -> Vec<f64> {
                records.iter().filter(|r| r.ok()).filter_map(|r| f(r)).collect()
            };
            let mut rates = collect(&|r| r.tokens_per_sec);
            let mut ttfts = collect(&|r| r.ttft_ms);
            let mut prompt_rates = collect(&|r| r.prompt_tokens_per_sec());
            ModelSummary {
                model: model.to_string(),
                requests: records.len(),
                errors: records.iter().filter(|r| !r.ok()).count(),
                best_tokens_per_sec: rates.iter().copied().reduce(f64::max),
                median_tokens_per_sec: median(&mut rates),
                median_ttft_ms: median(&mut ttfts),
                median_prompt_tokens_per_sec: median(&mut prompt_rates),
                output_tokens: records.iter().filter_map(|r| r.output_tokens).sum(),
                prompt_tokens: records.iter().filter_map(|r| r.prompt_tokens).sum(),
            }
        })
        .collect();
    summaries.sort_by(|a, b| b.requests.cmp(&a.requests).then_with(|| a.model.cmp(&b.model)));
    summaries
}

#[cfg(test)]
mod tests {
    use super::*;

    // Real responses captured from Ollama 0.40.23 running qwen3.8:27b.
    const CHAT_STREAM: &str = concat!(
        r#"{"model":"qwen3.8:27b","created_at":"2026-12-17T16:30:15.817463Z","message":{"role":"assistant","content":"Hello"},"done":false}"#, "\n",
        r#"{"model":"qwen3.8:27b","created_at":"2026-12-17T16:30:15.817472Z","message":{"role":"assistant","content":" to"},"done":false}"#, "\n",
        r#"{"model":"qwen3.8:27b","created_at":"2026-12-17T16:30:15.920488Z","message":{"role":"assistant","content":"."},"done":false}"#, "\n",
        r#"{"model":"qwen3.8:27b","created_at":"2026-12-17T16:30:15.920511Z","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","total_duration":437590084,"load_duration":969334,"prompt_eval_count":18,"prompt_eval_cached_count":0,"prompt_eval_duration":188405917,"eval_count":4,"eval_duration":246964750}"#, "\n",
    );
    const GENERATE_ONCE: &str = r#"{"model":"qwen3.8:27b","created_at":"2026-12-17T16:30:16.398328Z","response":"Hi! How are you doing?","done":true,"done_reason":"stop","context":[1,2,3],"total_duration":475141542,"load_duration":2441084,"prompt_eval_count":15,"prompt_eval_cached_count":2,"prompt_eval_duration":72702208,"eval_count":7,"eval_duration":398939208}"#;
    const OPENAI_STREAM: &str = concat!(
        r#"data: {"id":"chatcmpl-6A6","object":"chat.completion.chunk","created":1797525016,"model":"qwen3.8:27b","system_fingerprint":"fp_ollama","choices":[{"index":0,"delta":{"role":"assistant","content":"","reasoning":"The"},"finish_reason":null}]}"#, "\n\n",
        r#"data: {"id":"chatcmpl-6A6","object":"chat.completion.chunk","created":1797525016,"model":"qwen3.8:27b","system_fingerprint":"fp_ollama","choices":[{"index":0,"delta":{"content":"","reasoning":" user"},"finish_reason":null}]}"#, "\n\n",
        r#"data: {"id":"chatcmpl-6A6","object":"chat.completion.chunk","created":1797525016,"model":"qwen3.8:27b","system_fingerprint":"fp_ollama","choices":[{"index":0,"delta":{},"finish_reason":"length"}]}"#, "\n\n",
        r#"data: {"id":"chatcmpl-6A6","object":"chat.completion.chunk","created":1797525016,"model":"qwen3.8:27b","system_fingerprint":"fp_ollama","choices":[],"usage":{"prompt_tokens":13,"prompt_tokens_details":{"cached_tokens":10},"completion_tokens":8,"total_tokens":21},"timings":{"prompt_n":13,"prompt_ms":60,"prompt_per_token_ms":4.615384615384615,"prompt_per_second":216.66666666666666,"predicted_n":8,"predicted_ms":102,"predicted_per_token_ms":12.75,"predicted_per_second":78.43137254901961}}"#, "\n\n",
        "data: [DONE]\n\n",
    );

    fn run(body: &str, piece: usize, request_model: Option<&str>) -> RequestRecord {
        let start = Instant::now();
        let mut sniffer = Sniffer::new(start);
        // Feed in small pieces, 10 ms apart, to exercise line reassembly.
        for (i, part) in body.as_bytes().chunks(piece).enumerate() {
            sniffer.feed_at(part, start + Duration::from_millis(100 + 10 * i as u64));
        }
        let pieces = body.len().div_ceil(piece) as u64;
        sniffer.finish(
            1_797_525_015_000,
            Source::Proxy,
            "/api/chat",
            request_model.map(str::to_string),
            200,
            None,
            start + Duration::from_millis(100 + 10 * pieces),
        )
    }

    #[test]
    fn reads_a_native_chat_stream() {
        for piece in [7, 64, 100_000] {
            let record = run(CHAT_STREAM, piece, Some("qwen3.8:27b"));
            assert_eq!(record.model, "qwen3.8:27b");
            assert!(record.ok() && record.streamed && record.exact);
            assert_eq!(record.prompt_tokens, Some(18));
            assert_eq!(record.cached_prompt_tokens, Some(0));
            assert_eq!(record.output_tokens, Some(4));
            assert!((record.load_ms.unwrap() - 0.969334).abs() < 1e-9);
            assert!((record.prompt_ms.unwrap() - 188.405917).abs() < 1e-6);
            assert!((record.eval_ms.unwrap() - 246.96475).abs() < 1e-6);
            // 4 tokens in 0.24696475 s
            assert!((record.tokens_per_sec.unwrap() - 16.1966).abs() < 0.001, "piece {piece}");
            assert!(record.ttft_ms.unwrap() >= 100.0);
            assert!((record.prompt_tokens_per_sec().unwrap() - 95.538).abs() < 0.01);
        }
    }

    #[test]
    fn reads_a_non_streamed_generate() {
        let record = run(GENERATE_ONCE, 50, None);
        assert_eq!(record.model, "qwen3.8:27b"); // taken from the response
        assert!(!record.streamed);
        assert_eq!(record.ttft_ms, None);
        assert_eq!(record.output_tokens, Some(7));
        assert_eq!(record.cached_prompt_tokens, Some(2));
        assert!((record.tokens_per_sec.unwrap() - 17.5465).abs() < 0.001);
        assert!(record.exact);
    }

    #[test]
    fn reads_an_openai_style_stream_with_ollama_timings() {
        let record = run(OPENAI_STREAM, 33, Some("qwen3.8:27b"));
        assert!(record.streamed && record.exact);
        assert_eq!(record.prompt_tokens, Some(13));
        assert_eq!(record.cached_prompt_tokens, Some(10));
        assert_eq!(record.output_tokens, Some(8));
        assert_eq!(record.prompt_ms, Some(60.0));
        assert_eq!(record.eval_ms, Some(102.0));
        assert!((record.tokens_per_sec.unwrap() - 78.431).abs() < 0.001);
        assert!(record.ttft_ms.is_some()); // reasoning text counts as output
    }

    #[test]
    fn estimates_speed_when_the_server_gives_only_token_counts() {
        // Plain OpenAI format: usage but no timings.
        let mut body = String::new();
        for word in ["a", "b", "c", "d", "e"] {
            body.push_str(&format!(
                "data: {{\"model\":\"m\",\"choices\":[{{\"delta\":{{\"content\":\"{word}\"}}}}]}}\n\n"
            ));
        }
        body.push_str("data: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":5}}\n\n");
        let start = Instant::now();
        let mut sniffer = Sniffer::new(start);
        for (i, line) in body.split_inclusive("\n\n").enumerate() {
            sniffer.feed_at(line.as_bytes(), start + Duration::from_millis(1000 + 250 * i as u64));
        }
        assert_eq!(sniffer.chunks, 5);
        // 4 intervals of 250 ms after the first piece -> 4 pieces per second.
        let live = sniffer.live_rate(start + Duration::from_millis(2000)).unwrap();
        assert!((live - 4.0).abs() < 1e-9);
        let record = sniffer.finish(0, Source::Proxy, "/v1/chat/completions", None, 200, None, start + Duration::from_millis(2300));
        assert!(!record.exact);
        assert_eq!(record.model, "m");
        assert_eq!(record.output_tokens, Some(5));
        // 5 tokens between first text (1.0 s) and last text (2.0 s).
        assert!((record.tokens_per_sec.unwrap() - 5.0).abs() < 1e-9);
        assert!((record.ttft_ms.unwrap() - 1000.0).abs() < 1e-6);
    }

    #[test]
    fn reads_an_anthropic_style_stream() {
        let body = concat!(
            "event: message_start\n",
            r#"data: {"type":"message_start","message":{"model":"qwen3.8:27b","usage":{"input_tokens":25,"output_tokens":1}}}"#, "\n\n",
            "event: content_block_delta\n",
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}"#, "\n\n",
            "event: content_block_delta\n",
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" there"}}"#, "\n\n",
            "event: message_delta\n",
            r#"data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":12}}"#, "\n\n",
            "event: message_stop\n",
            r#"data: {"type":"message_stop"}"#, "\n\n",
        );
        let record = run(body, 40, None);
        assert_eq!(record.model, "qwen3.8:27b");
        assert_eq!(record.prompt_tokens, Some(25));
        assert_eq!(record.output_tokens, Some(12));
        assert!(record.tokens_per_sec.is_some() && !record.exact);
    }

    #[test]
    fn records_errors_and_failed_requests() {
        let start = Instant::now();
        let mut sniffer = Sniffer::new(start);
        sniffer.feed(br#"{"error":"model 'nope' not found"}"#);
        let record = sniffer.finish(0, Source::Proxy, "/api/chat", Some("nope".into()), 404, None, start + Duration::from_millis(5));
        assert!(!record.ok());
        assert_eq!(record.error.as_deref(), Some("model 'nope' not found"));
        assert_eq!(record.tokens_per_sec, None);

        let record = Sniffer::new(start).finish(0, Source::Proxy, "/api/chat", None, 0, Some("connection refused".into()), start);
        assert!(!record.ok());
        assert_eq!(record.model, "unknown");

        let mut sniffer = Sniffer::new(start);
        sniffer.feed(br#"{"error":{"message":"bad request","type":"invalid_request_error"}}"#);
        let record = sniffer.finish(0, Source::Proxy, "/v1/chat/completions", None, 400, None, start);
        assert_eq!(record.error.as_deref(), Some("bad request"));
    }

    #[test]
    fn ignores_noise_between_events() {
        let mut sniffer = Sniffer::new(Instant::now());
        sniffer.feed(b"\n: keep-alive comment\nevent: ping\ndata: [DONE]\nnot json {\n{broken json\n");
        assert_eq!(sniffer.chunks, 0);
        assert_eq!(sniffer.lines, 0);
    }

    #[test]
    fn extracts_model_from_request_bodies() {
        assert_eq!(model_from_request(br#"{"model":"qwen3.8:27b","messages":[]}"#).as_deref(), Some("qwen3.8:27b"));
        assert_eq!(model_from_request(br#"{"prompt":"hi"}"#), None);
        assert_eq!(model_from_request(b"not json"), None);
    }

    #[test]
    fn median_and_summaries() {
        assert_eq!(median(&mut []), None);
        assert_eq!(median(&mut [3.0]), Some(3.0));
        assert_eq!(median(&mut [5.0, 1.0, 3.0]), Some(3.0));
        assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), Some(2.5));

        let record = |model: &str, rate: Option<f64>, status: u16, out: u64| RequestRecord {
            started_unix_ms: 0,
            source: Source::Proxy,
            endpoint: "/api/chat".into(),
            model: model.into(),
            status,
            error: None,
            streamed: true,
            total_ms: 1000.0,
            ttft_ms: Some(200.0),
            load_ms: None,
            prompt_tokens: Some(100),
            cached_prompt_tokens: None,
            prompt_ms: Some(500.0),
            output_tokens: Some(out),
            eval_ms: None,
            tokens_per_sec: rate,
            exact: true,
        };
        let records = vec![
            record("big", Some(20.0), 200, 50),
            record("big", Some(30.0), 200, 60),
            record("big", Some(99.0), 500, 0), // failed: not counted in speeds
            record("small", Some(80.0), 200, 10),
        ];
        let summaries = summarize(&records);
        assert_eq!(summaries.len(), 2);
        let big = &summaries[0];
        assert_eq!((big.model.as_str(), big.requests, big.errors), ("big", 3, 1));
        assert_eq!(big.median_tokens_per_sec, Some(25.0));
        assert_eq!(big.best_tokens_per_sec, Some(30.0));
        assert_eq!(big.median_ttft_ms, Some(200.0));
        assert_eq!(big.median_prompt_tokens_per_sec, Some(200.0));
        assert_eq!(big.output_tokens, 110);
        assert_eq!(summaries[1].model, "small");
    }
}
