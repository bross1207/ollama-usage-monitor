//! The egui user interface. Four tabs:
//!
//! * Overview: what is loaded, how fast it is generating, and what the
//!   machine is doing, as live charts.
//! * Requests: every request seen by the proxy or run as a benchmark.
//! * Benchmark: run a fixed prompt against a model and compare models.
//! * Models: what is installed, with load and unload buttons.

use std::collections::{BTreeMap, VecDeque};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::{Local, TimeZone, Utc};
use eframe::egui::{self, Color32, RichText};
use egui_extras::{Column, TableBuilder};
use egui_plot::{Bar, BarChart, HLine, Line, Plot, PlotPoints, Points};

use crate::history::History;
use crate::metrics::{self, RequestRecord, Source};
use crate::ollama::{Client, InstalledModel, RunningModel};
use crate::proxy::{self, Proxy, ProxyEvent};
use crate::sysmon::SysSample;
use crate::worker::{self, BenchEvent, Msg, Wake};

/// The version in Cargo.toml, shown in the top right corner.
const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Where that version label links to.
const RELEASES_URL: &str = "https://github.com/bross1207/ollama-usage-monitor/releases";

const GOOD: Color32 = Color32::from_rgb(110, 200, 120);
const BAD: Color32 = Color32::from_rgb(235, 90, 80);
const WARN: Color32 = Color32::from_rgb(240, 180, 60);
const BLUE: Color32 = Color32::from_rgb(90, 160, 245);
const PURPLE: Color32 = Color32::from_rgb(190, 140, 235);
const TEAL: Color32 = Color32::from_rgb(80, 200, 210);

/// How much chart history is kept (one system sample per second).
const MAX_HISTORY_SECS: f64 = 3600.0;
/// Sizes are shown in binary units (1 GiB = 1024^3 bytes), so a 48 GB Mac
/// reads as 48 GiB. Ollama's own tools use decimal GB, which makes the same
/// model look about 7% bigger there.
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// (name, prompt, max output tokens)
const PRESETS: [(&str, &str, u32); 4] = [
    (
        "Short answer",
        "Explain what a mutex is in two sentences.",
        128,
    ),
    (
        "Long generation",
        "Write a detailed explanation of how a hash map works, covering hashing, buckets, \
         collisions, resizing and typical performance. Aim for about 500 words.",
        768,
    ),
    (
        "Code",
        "Write a Rust function that splits one line of CSV into fields, handling quoted fields \
         and escaped quotes. Include unit tests.",
        768,
    ),
    (
        "Long prompt",
        "", // built by long_prompt(): measures how fast the model reads
        128,
    ),
];

/// About 2,500 tokens of text followed by a short task, to measure prompt
/// reading speed. A fresh number at the top keeps Ollama's prompt cache
/// from skipping the work on repeat runs.
fn long_prompt() -> String {
    let paragraph = "The maintenance crew inspected the turbine on the ridge at first light. \
        They logged wind speed, rotor speed, gearbox temperature and vibration, compared each \
        reading with the previous week, and noted any drift. Small changes were recorded and \
        left alone; larger ones were scheduled for a closer look during the next calm day. ";
    format!(
        "Report {}.\n\n{}\n\nIn three bullet points, summarize what the crew does.",
        Utc::now().timestamp_millis(),
        paragraph.repeat(40)
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Overview,
    Requests,
    Benchmark,
    Models,
}

struct TimedSample {
    at: f64,
    sys: SysSample,
    /// Memory of all loaded models as Ollama reports it, bytes.
    models_loaded: u64,
}

struct InFlight {
    endpoint: String,
    model: String,
    started: Instant,
    chunks: u64,
    live: Option<f64>,
}

struct BenchState {
    model: String,
    preset: usize,
    prompt: String,
    max_tokens: u32,
    running: bool,
    cancel: Arc<AtomicBool>,
    started: Option<Instant>,
    output: String,
    chunks: u64,
    live: Option<f64>,
    last: Option<RequestRecord>,
}

pub struct Config {
    pub ollama_host: String,
    /// `None` turns the proxy off.
    pub proxy_listen: Option<SocketAddr>,
}

pub struct DashApp {
    client: Client,
    proxy: Result<Option<Proxy>, String>,
    msgs: Receiver<Msg>,
    msg_tx: Sender<Msg>,
    proxy_events: Receiver<ProxyEvent>,
    wake: Wake,
    refresh: Arc<AtomicBool>,
    history: History,

    status: Option<Result<String, String>>,
    running: Vec<RunningModel>,
    installed: Vec<InstalledModel>,
    samples: VecDeque<TimedSample>,
    /// Saved history followed by this session's requests, oldest first.
    records: Vec<RequestRecord>,
    session_start: usize,
    in_flight: BTreeMap<u64, InFlight>,
    /// [unix seconds, tokens per second] while responses stream.
    live_rates: VecDeque<[f64; 2]>,
    action_note: Option<Result<String, String>>,

    tab: Tab,
    window_secs: f64,
    show_all_history: bool,
    bench: BenchState,
}

fn now_unix() -> f64 {
    Utc::now().timestamp_millis() as f64 / 1000.0
}

impl DashApp {
    pub fn new(cc: &eframe::CreationContext<'_>, config: Config) -> Self {
        let ctx = cc.egui_ctx.clone();
        let wake: Wake = Arc::new(move || ctx.request_repaint());
        let client = Client::new(&config.ollama_host);
        let (msg_tx, msgs) = mpsc::channel();
        let (proxy_tx, proxy_events) = mpsc::channel();
        let refresh = Arc::new(AtomicBool::new(false));

        worker::spawn_poller(client.clone(), msg_tx.clone(), wake.clone(), refresh.clone());
        let proxy = match config.proxy_listen {
            None => Ok(None),
            Some(listen) => proxy::spawn(listen, config.ollama_host.clone(), proxy_tx, wake.clone())
                .map(Some)
                .map_err(|error| format!("Proxy could not listen on {listen}: {error}")),
        };

        // OLLAMA_DASH_HISTORY overrides where finished requests are saved.
        let history = match std::env::var_os("OLLAMA_DASH_HISTORY") {
            Some(path) if !path.is_empty() => History::at(path.into()),
            _ => History::default_location(),
        };
        let records = history.load();
        let session_start = records.len();

        DashApp {
            client,
            proxy,
            msgs,
            msg_tx,
            proxy_events,
            wake,
            refresh,
            history,
            status: None,
            running: Vec::new(),
            installed: Vec::new(),
            samples: VecDeque::new(),
            records,
            session_start,
            in_flight: BTreeMap::new(),
            live_rates: VecDeque::new(),
            action_note: None,
            tab: Tab::Overview,
            window_secs: 300.0,
            show_all_history: false,
            bench: BenchState {
                model: String::new(),
                preset: 0,
                prompt: PRESETS[0].1.to_string(),
                max_tokens: PRESETS[0].2,
                running: false,
                cancel: Arc::new(AtomicBool::new(false)),
                started: None,
                output: String::new(),
                chunks: 0,
                live: None,
                last: None,
            },
        }
    }

    fn session_records(&self) -> &[RequestRecord] {
        &self.records[self.session_start..]
    }

    fn add_record(&mut self, record: RequestRecord) {
        self.history.append(&record);
        self.records.push(record);
    }

    fn push_live_rate(&mut self, rate: Option<f64>) {
        if let Some(rate) = rate.filter(|r| r.is_finite()) {
            self.live_rates.push_back([now_unix(), rate]);
        }
    }

    /// Applies everything the background threads sent since the last frame.
    fn receive(&mut self) {
        let messages: Vec<Msg> = self.msgs.try_iter().collect();
        for message in messages {
            match message {
                Msg::Status(status) => {
                    if status.is_err() {
                        self.running.clear();
                    }
                    self.status = Some(status);
                }
                Msg::Running(models) => self.running = models,
                Msg::Installed(models) => {
                    self.installed = models;
                    self.pick_default_bench_model();
                }
                Msg::Sys(sys) => {
                    let models_loaded = self.running.iter().map(|m| m.size).sum();
                    self.samples.push_back(TimedSample { at: now_unix(), sys, models_loaded });
                }
                Msg::Action(outcome) => self.action_note = Some(outcome),
                Msg::Bench(BenchEvent::Text { delta, chunks, live_tokens_per_sec }) => {
                    self.bench.output.push_str(&delta);
                    self.bench.chunks = chunks;
                    self.bench.live = live_tokens_per_sec;
                    self.push_live_rate(live_tokens_per_sec);
                }
                Msg::Bench(BenchEvent::Finished(record)) => {
                    self.bench.running = false;
                    self.bench.last = Some(record.clone());
                    self.add_record(record);
                    self.refresh.store(true, Ordering::Relaxed);
                }
            }
        }

        let events: Vec<ProxyEvent> = self.proxy_events.try_iter().collect();
        for event in events {
            match event {
                ProxyEvent::Started { id, endpoint, model } => {
                    self.in_flight.insert(
                        id,
                        InFlight {
                            endpoint,
                            model: model.unwrap_or_else(|| "unknown".into()),
                            started: Instant::now(),
                            chunks: 0,
                            live: None,
                        },
                    );
                }
                ProxyEvent::Progress { id, chunks, live_tokens_per_sec } => {
                    if let Some(request) = self.in_flight.get_mut(&id) {
                        request.chunks = chunks;
                        request.live = live_tokens_per_sec;
                    }
                    self.push_live_rate(live_tokens_per_sec);
                }
                ProxyEvent::Finished { id, record } => {
                    self.in_flight.remove(&id);
                    self.add_record(record);
                    // A request may have loaded a model: look right away.
                    self.refresh.store(true, Ordering::Relaxed);
                }
            }
        }

        let cutoff = now_unix() - MAX_HISTORY_SECS;
        while self.samples.front().is_some_and(|s| s.at < cutoff) {
            self.samples.pop_front();
        }
        while self.live_rates.front().is_some_and(|p| p[0] < cutoff) {
            self.live_rates.pop_front();
        }
    }

    /// Models that run on this machine and can generate text.
    fn benchmarkable(&self) -> Vec<&InstalledModel> {
        self.installed.iter().filter(|m| m.can_generate() && !m.is_cloud()).collect()
    }

    fn pick_default_bench_model(&mut self) {
        let candidates = self.benchmarkable();
        if candidates.iter().any(|m| m.name == self.bench.model) {
            return;
        }
        let loaded = candidates.iter().find(|m| self.running.iter().any(|r| r.name == m.name));
        let pick = loaded.or(candidates.first()).map(|m| m.name.clone()).unwrap_or_default();
        self.bench.model = pick;
    }

    fn start_action(&mut self, model: &str, load: bool) {
        self.action_note = Some(Ok(format!("{} {model}…", if load { "Loading" } else { "Unloading" })));
        worker::spawn_action(
            self.client.clone(),
            model.to_string(),
            load,
            self.msg_tx.clone(),
            self.wake.clone(),
            self.refresh.clone(),
        );
    }

    fn start_benchmark(&mut self) {
        if self.bench.running || self.bench.model.is_empty() {
            return;
        }
        let prompt = if PRESETS[self.bench.preset.min(PRESETS.len() - 1)].0 == "Long prompt"
            && self.bench.prompt.trim().is_empty()
        {
            long_prompt()
        } else {
            self.bench.prompt.clone()
        };
        self.bench.running = true;
        self.bench.cancel = Arc::new(AtomicBool::new(false));
        self.bench.started = Some(Instant::now());
        self.bench.output.clear();
        self.bench.chunks = 0;
        self.bench.live = None;
        self.bench.last = None;
        worker::spawn_benchmark(
            self.client.clone(),
            self.bench.model.clone(),
            prompt,
            self.bench.max_tokens,
            self.msg_tx.clone(),
            self.wake.clone(),
            self.bench.cancel.clone(),
        );
    }

    // -----------------------------------------------------------------
    // Top bar
    // -----------------------------------------------------------------

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("Ollama Dash");
            ui.separator();
            match &self.status {
                None => {
                    ui.spinner();
                    ui.label(format!("Connecting to {}…", self.client.host));
                }
                Some(Ok(version)) => {
                    ui.label(RichText::new("●").color(GOOD));
                    ui.label(format!("Ollama {version} at {}", self.client.host));
                }
                Some(Err(error)) => {
                    ui.label(RichText::new("●").color(BAD));
                    ui.label(
                        RichText::new(format!("Ollama not reachable at {}", self.client.host))
                            .color(BAD),
                    )
                    .on_hover_text(error);
                }
            }
            ui.separator();
            match &self.proxy {
                Ok(Some(proxy)) => {
                    ui.label("Proxy");
                    ui.label(RichText::new(format!("http://{}", proxy.addr)).monospace())
                        .on_hover_text(
                            "Point an app at this address instead of Ollama's and its requests \
                             show up here with speed and token counts.",
                        );
                }
                Ok(None) => {
                    ui.label(RichText::new("Proxy off").weak());
                }
                Err(error) => {
                    ui.label(RichText::new(error).color(WARN));
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                // Right to left: the version sits in the corner.
                ui.add(egui::Hyperlink::from_label_and_url(
                    RichText::new(format!("v{VERSION}")).weak(),
                    RELEASES_URL,
                ))
                .on_hover_text(format!("Ollama Dash {VERSION}. Click to see all releases on GitHub."));
                ui.separator();
                for (label, seconds) in [("60 min", 3600.0), ("15 min", 900.0), ("5 min", 300.0), ("1 min", 60.0)] {
                    ui.selectable_value(&mut self.window_secs, seconds, label);
                }
                ui.label(RichText::new("Charts show last").weak());
            });
        });
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.tab, Tab::Overview, "Overview");
            let session = self.session_records().len();
            ui.selectable_value(&mut self.tab, Tab::Requests, format!("Requests ({session})"));
            ui.selectable_value(&mut self.tab, Tab::Benchmark, "Benchmark");
            ui.selectable_value(&mut self.tab, Tab::Models, format!("Models ({})", self.installed.len()));
            if let Some(note) = &self.action_note {
                ui.separator();
                match note {
                    Ok(text) => ui.label(RichText::new(text).weak()),
                    Err(text) => ui.label(RichText::new(text).color(BAD)),
                };
            }
        });
    }

    // -----------------------------------------------------------------
    // Overview
    // -----------------------------------------------------------------

    fn overview(&mut self, ui: &mut egui::Ui) {
        let session = self.session_records();
        let latest = session.iter().rev().find(|r| r.ok() && r.tokens_per_sec.is_some());
        let mut rates: Vec<f64> =
            session.iter().filter(|r| r.ok()).filter_map(|r| r.tokens_per_sec).collect();
        let errors = session.iter().filter(|r| !r.ok()).count();
        let sys = self.samples.back().map(|s| s.sys);

        ui.horizontal_wrapped(|ui| {
            stat(
                ui,
                "Last request",
                &latest.and_then(|r| r.tokens_per_sec).map(fmt_rate).unwrap_or_else(|| "–".into()),
                latest.map(|r| r.model.as_str()).unwrap_or("no requests yet"),
                None,
            );
            stat(
                ui,
                "Median this session",
                &metrics::median(&mut rates).map(fmt_rate).unwrap_or_else(|| "–".into()),
                &format!("{} requests", session.len()),
                None,
            );
            stat(
                ui,
                "Errors",
                &errors.to_string(),
                "this session",
                (errors > 0).then_some(BAD),
            );
            if let Some(sys) = sys {
                let pressure = sys.mem_used as f64 / sys.mem_total.max(1) as f64;
                stat(
                    ui,
                    "Memory",
                    &format!("{} / {}", fmt_gib(sys.mem_used), fmt_gib(sys.mem_total)),
                    &if sys.swap_used > 0 {
                        format!("swap {}", fmt_gib(sys.swap_used))
                    } else {
                        "no swap in use".to_string()
                    },
                    (pressure > 0.92).then_some(WARN),
                );
                stat(
                    ui,
                    "GPU",
                    &sys.gpu_pct.map(|p| format!("{p:.0}%")).unwrap_or_else(|| "n/a".into()),
                    "utilization",
                    None,
                );
                stat(
                    ui,
                    "CPU",
                    &format!("{:.0}%", sys.cpu_pct),
                    &format!("Ollama {:.0}%", sys.ollama_cpu_pct),
                    None,
                );
            }
        });
        ui.add_space(6.0);

        self.loaded_models(ui);
        self.in_flight_list(ui);

        let proxied = self.session_records().iter().any(|r| r.source == Source::Proxy);
        if !proxied && self.in_flight.is_empty() {
            if let Ok(Some(proxy)) = &self.proxy {
                ui.add_space(4.0);
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.label(RichText::new("To see requests from your own apps").strong());
                    ui.label(
                        "Ollama doesn't report other programs' requests, so send them through \
                         this dashboard's proxy. It forwards everything unchanged.",
                    );
                    ui.label(RichText::new(format!("OLLAMA_HOST={} ollama run <model>", proxy.addr)).monospace());
                    ui.label(
                        RichText::new(format!(
                            "In code, use http://{} as the base URL instead of http://{}",
                            proxy.addr, self.client.host
                        ))
                        .weak(),
                    );
                });
            }
        }
        ui.add_space(6.0);

        self.charts(ui);
    }

    fn loaded_models(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("Loaded models").strong());
        if self.running.is_empty() {
            let text = match &self.status {
                Some(Err(_)) => "Ollama is not running, or not at this address.",
                _ => "Nothing loaded. Ollama loads a model on its first request.",
            };
            ui.label(RichText::new(text).weak());
            return;
        }
        let total_memory = self.samples.back().map(|s| s.sys.mem_total).unwrap_or(0);
        let now = Utc::now();
        let mut unload: Option<String> = None;
        for model in &self.running {
            ui.horizontal(|ui| {
                ui.label(RichText::new(&model.name).strong().size(15.0));
                let gpu = model.gpu_fraction();
                let placement = if gpu >= 0.999 {
                    RichText::new("100% GPU").color(GOOD)
                } else if gpu <= 0.001 {
                    RichText::new("100% CPU").color(WARN)
                } else {
                    RichText::new(format!("{:.0}% GPU / {:.0}% CPU", gpu * 100.0, (1.0 - gpu) * 100.0))
                        .color(WARN)
                };
                ui.label(placement).on_hover_text(
                    "Share of the model held in GPU memory. Anything on the CPU runs much slower.",
                );
                ui.label(fmt_gib(model.size));
                if let Some(context) = model.context_length {
                    ui.label(RichText::new(format!("context {}", fmt_int(context))).weak());
                }
                let mut tags = Vec::new();
                if let Some(runner) = model.runner_name() {
                    tags.push(runner.to_string());
                }
                if !model.details.quantization_level.is_empty() {
                    tags.push(model.details.quantization_level.clone());
                }
                if !model.details.parameter_size.is_empty() {
                    tags.push(model.details.parameter_size.clone());
                }
                if !tags.is_empty() {
                    ui.label(RichText::new(tags.join(" · ")).weak());
                }
                match model.seconds_until_unload(now) {
                    Some(seconds) if seconds > 0 => {
                        ui.label(RichText::new(format!("unloads in {}", fmt_duration(seconds as f64))).weak());
                    }
                    Some(_) => {
                        ui.label(RichText::new("unloading").weak());
                    }
                    None => {}
                }
                if ui.small_button("Unload").clicked() {
                    unload = Some(model.name.clone());
                }
            });
            if total_memory > 0 {
                let share = model.size as f32 / total_memory as f32;
                ui.add(
                    egui::ProgressBar::new(share.clamp(0.0, 1.0))
                        .desired_width(420.0)
                        .text(format!("{:.0}% of this machine's memory", share * 100.0)),
                );
            }
        }
        if let Some(model) = unload {
            self.start_action(&model, false);
        }
    }

    fn in_flight_list(&self, ui: &mut egui::Ui) {
        for request in self.in_flight.values() {
            ui.horizontal(|ui| {
                ui.spinner();
                let mut text = format!(
                    "{} on {} · {}",
                    request.endpoint,
                    request.model,
                    fmt_duration(request.started.elapsed().as_secs_f64())
                );
                if request.chunks > 0 {
                    text.push_str(&format!(" · about {} tokens", fmt_int(request.chunks)));
                }
                if let Some(rate) = request.live {
                    text.push_str(&format!(" · {}", fmt_rate(rate)));
                }
                ui.label(RichText::new(text).color(BLUE));
            });
        }
    }

    fn charts(&self, ui: &mut egui::Ui) {
        let now = now_unix();
        let window = self.window_secs;
        let visible = |at: f64| now - at <= window;

        let spacing = ui.spacing().item_spacing.y;
        let label_height = ui.text_style_height(&egui::TextStyle::Body) + spacing;
        let plot_height = ((ui.available_height() - 3.0 * (label_height + spacing)) / 3.0).max(90.0);
        let link = ui.scope_id().with("overview_time");
        let plot = |name: &'static str, show_x: bool| {
            Plot::new(name)
                .height(plot_height)
                .link_axis(link, [true, false])
                .include_x(-window)
                .include_x(0.0)
                .include_y(0.0)
                .y_axis_min_width(44.0)
                .show_axes([show_x, true])
                .allow_drag(false)
                .allow_zoom(false)
                .allow_scroll(false)
                .allow_boxed_zoom(false)
                .legend(egui_plot::Legend::default().position(egui_plot::Corner::LeftTop))
        };

        // --- Generation speed ---------------------------------------------
        ui.label(RichText::new("Generation speed (tokens per second)").strong());
        let finished = |source: Source| -> Vec<[f64; 2]> {
            self.session_records()
                .iter()
                .filter(|r| r.source == source && r.ok())
                .filter_map(|r| {
                    let at = (r.started_unix_ms as f64 + r.total_ms) / 1000.0;
                    visible(at).then_some([at - now, r.tokens_per_sec?])
                })
                .collect()
        };
        let live: Vec<[f64; 2]> = self
            .live_rates
            .iter()
            .filter(|p| visible(p[0]))
            .map(|p| [p[0] - now, p[1]])
            .collect();
        plot("speed", false).include_y(10.0).show(ui, |plot_ui| {
            // Live readings are separate bursts: draw dots, not a line
            // that would bridge the idle gaps between requests.
            plot_ui.points(Points::new("While streaming", PlotPoints::from(live)).color(BLUE.gamma_multiply(0.45)).radius(1.5));
            plot_ui.points(Points::new("Finished, via proxy", PlotPoints::from(finished(Source::Proxy))).color(GOOD).radius(5.0));
            plot_ui.points(Points::new("Finished, benchmark", PlotPoints::from(finished(Source::Benchmark))).color(WARN).radius(5.0));
        });

        // --- Memory ---------------------------------------------------------
        ui.label(RichText::new("Memory (GiB)").strong());
        let series = |value: &dyn Fn(&TimedSample) -> f64| -> Vec<[f64; 2]> {
            self.samples.iter().filter(|s| visible(s.at)).map(|s| [s.at - now, value(s)]).collect()
        };
        let total_gib = self.samples.back().map(|s| s.sys.mem_total as f64 / GIB);
        plot("memory", false).show(ui, |plot_ui| {
            if let Some(total) = total_gib {
                plot_ui.hline(HLine::new("Installed", total).color(Color32::GRAY.gamma_multiply(0.6)).width(1.0));
            }
            plot_ui.line(Line::new("In use, whole system", PlotPoints::from(series(&|s| s.sys.mem_used as f64 / GIB))).color(BLUE).width(1.5));
            plot_ui.line(Line::new("Loaded models", PlotPoints::from(series(&|s| s.models_loaded as f64 / GIB))).color(PURPLE).width(1.5));
        });

        // --- Load -----------------------------------------------------------
        ui.label(RichText::new("Load (%)").strong());
        let has_gpu = self.samples.iter().any(|s| s.sys.gpu_pct.is_some());
        plot("load", true).include_y(100.0).x_axis_label("seconds ago").show(ui, |plot_ui| {
            if has_gpu {
                let gpu: Vec<[f64; 2]> = self
                    .samples
                    .iter()
                    .filter(|s| visible(s.at))
                    .filter_map(|s| Some([s.at - now, s.sys.gpu_pct? as f64]))
                    .collect();
                plot_ui.line(Line::new("GPU", PlotPoints::from(gpu)).color(GOOD).width(1.5));
            }
            plot_ui.line(Line::new("CPU, whole system", PlotPoints::from(series(&|s| s.sys.cpu_pct as f64))).color(WARN).width(1.5));
            plot_ui.line(Line::new("CPU, Ollama", PlotPoints::from(series(&|s| s.sys.ollama_cpu_pct as f64))).color(TEAL).width(1.5));
        });
    }

    // -----------------------------------------------------------------
    // Requests
    // -----------------------------------------------------------------

    fn requests(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.show_all_history, false, "This session");
            ui.selectable_value(
                &mut self.show_all_history,
                true,
                format!("All saved ({})", self.records.len()),
            );
            if let Some(path) = self.history.path() {
                ui.label(RichText::new(format!("saved in {}", path.display())).weak().small());
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Clear saved history").clicked() {
                    self.history.clear();
                    self.records.clear();
                    self.session_start = 0;
                }
            });
        });
        let records: &[RequestRecord] =
            if self.show_all_history { &self.records } else { self.session_records() };
        if records.is_empty() {
            ui.add_space(8.0);
            ui.label(RichText::new("No requests yet. Run a benchmark, or send a request through the proxy.").weak());
            return;
        }

        ui.add_space(4.0);
        ui.label(RichText::new("By model").strong());
        let summaries = metrics::summarize(records);
        let row_height = ui.text_style_height(&egui::TextStyle::Body) + 6.0;
        ui.push_id("summary", |ui| {
            TableBuilder::new(ui)
                .striped(true)
                .column(Column::initial(240.0).at_least(120.0).clip(true).resizable(true))
                .columns(Column::exact(110.0), 7)
                .max_scroll_height(row_height * 5.0)
                .header(22.0, |mut header| {
                    for title in ["Model", "Requests", "Median speed", "Best speed", "Median first token", "Prompt speed", "Tokens out", "Tokens in"] {
                        header.col(|ui| {
                            ui.strong(title);
                        });
                    }
                })
                .body(|mut body| {
                    for summary in &summaries {
                        body.row(row_height, |mut row| {
                            row.col(|ui| {
                                ui.label(&summary.model);
                            });
                            row.col(|ui| {
                                let text = if summary.errors > 0 {
                                    RichText::new(format!("{} ({} failed)", summary.requests, summary.errors)).color(WARN)
                                } else {
                                    RichText::new(summary.requests.to_string())
                                };
                                ui.label(text);
                            });
                            row.col(|ui| {
                                ui.label(opt(summary.median_tokens_per_sec.map(fmt_rate)));
                            });
                            row.col(|ui| {
                                ui.label(opt(summary.best_tokens_per_sec.map(fmt_rate)));
                            });
                            row.col(|ui| {
                                ui.label(opt(summary.median_ttft_ms.map(fmt_ms)));
                            });
                            row.col(|ui| {
                                ui.label(opt(summary.median_prompt_tokens_per_sec.map(fmt_rate)));
                            });
                            row.col(|ui| {
                                ui.label(fmt_int(summary.output_tokens));
                            });
                            row.col(|ui| {
                                ui.label(fmt_int(summary.prompt_tokens));
                            });
                        });
                    }
                });
        });

        ui.add_space(8.0);
        ui.label(RichText::new("Requests, newest first").strong());
        TableBuilder::new(ui)
            .striped(true)
            .column(Column::exact(120.0))
            .column(Column::exact(78.0))
            .column(Column::initial(190.0).at_least(100.0).clip(true).resizable(true))
            .column(Column::initial(150.0).at_least(80.0).clip(true).resizable(true))
            .columns(Column::exact(86.0), 6)
            .column(Column::remainder().clip(true))
            .header(22.0, |mut header| {
                for (title, hint) in [
                    ("Time", ""),
                    ("Source", ""),
                    ("Model", ""),
                    ("Endpoint", ""),
                    ("Speed", "Output tokens per second. A leading ~ means it was estimated from wall-clock time because the response carried no timings."),
                    ("First token", "Time until the first generated text arrived."),
                    ("Tokens out", ""),
                    ("Tokens in", "Prompt tokens. The number in brackets was reused from Ollama's cache."),
                    ("Load", "Time spent loading the model for this request."),
                    ("Total", ""),
                    ("Result", ""),
                ] {
                    header.col(|ui| {
                        let label = ui.strong(title);
                        if !hint.is_empty() {
                            label.on_hover_text(hint);
                        }
                    });
                }
            })
            .body(|body| {
                body.rows(row_height, records.len(), |mut row| {
                    let record = &records[records.len() - 1 - row.index()];
                    row.col(|ui| {
                        ui.label(local_time(record.started_unix_ms));
                    });
                    row.col(|ui| {
                        let color = match record.source {
                            Source::Proxy => GOOD,
                            Source::Benchmark => WARN,
                        };
                        ui.label(RichText::new(record.source.label()).color(color));
                    });
                    row.col(|ui| {
                        ui.label(&record.model);
                    });
                    row.col(|ui| {
                        ui.label(RichText::new(&record.endpoint).weak());
                    });
                    row.col(|ui| {
                        let text = record
                            .tokens_per_sec
                            .map(|rate| format!("{}{}", if record.exact { "" } else { "~" }, fmt_rate(rate)));
                        ui.label(RichText::new(opt(text)).strong());
                    });
                    row.col(|ui| {
                        ui.label(opt(record.ttft_ms.map(fmt_ms)));
                    });
                    row.col(|ui| {
                        ui.label(opt(record.output_tokens.map(fmt_int)));
                    });
                    row.col(|ui| {
                        let text = record.prompt_tokens.map(|tokens| match record.cached_prompt_tokens {
                            Some(cached) if cached > 0 => format!("{} [{}]", fmt_int(tokens), fmt_int(cached)),
                            _ => fmt_int(tokens),
                        });
                        ui.label(opt(text));
                    });
                    row.col(|ui| {
                        // Loads under 50 ms are just "already in memory".
                        ui.label(opt(record.load_ms.filter(|&ms| ms >= 50.0).map(fmt_ms)));
                    });
                    row.col(|ui| {
                        ui.label(fmt_ms(record.total_ms));
                    });
                    row.col(|ui| {
                        if record.ok() {
                            ui.label(RichText::new("ok").color(GOOD));
                        } else {
                            let reason = record
                                .error
                                .clone()
                                .unwrap_or_else(|| format!("HTTP {}", record.status));
                            ui.label(RichText::new(reason).color(BAD));
                        }
                    });
                });
            });
    }

    // -----------------------------------------------------------------
    // Benchmark
    // -----------------------------------------------------------------

    fn benchmark(&mut self, ui: &mut egui::Ui) {
        let models: Vec<String> = self.benchmarkable().iter().map(|m| m.name.clone()).collect();
        let reachable = matches!(self.status, Some(Ok(_)));

        ui.horizontal(|ui| {
            ui.label("Model");
            egui::ComboBox::from_id_salt("bench_model")
                .selected_text(if self.bench.model.is_empty() { "none installed" } else { self.bench.model.as_str() })
                .width(240.0)
                .show_ui(ui, |ui| {
                    for name in &models {
                        ui.selectable_value(&mut self.bench.model, name.clone(), name);
                    }
                });
            ui.separator();
            for (index, (name, prompt, max_tokens)) in PRESETS.iter().enumerate() {
                if ui.selectable_label(self.bench.preset == index, *name).clicked() {
                    self.bench.preset = index;
                    self.bench.prompt = prompt.to_string();
                    self.bench.max_tokens = *max_tokens;
                }
            }
            ui.separator();
            ui.label("Max tokens out");
            ui.add(egui::DragValue::new(&mut self.bench.max_tokens).range(1..=8192).speed(8));
        });

        let is_long_preset = PRESETS[self.bench.preset].0 == "Long prompt" && self.bench.prompt.trim().is_empty();
        ui.add(
            egui::TextEdit::multiline(&mut self.bench.prompt)
                .desired_rows(3)
                .desired_width(f32::INFINITY)
                .hint_text(if is_long_preset {
                    "About 2,500 tokens of filler text and a short task are generated for you, to measure how fast the model reads a prompt. Type here to use your own prompt instead."
                } else {
                    "Prompt"
                }),
        );

        ui.horizontal(|ui| {
            if self.bench.running {
                if ui.button("Stop").clicked() {
                    self.bench.cancel.store(true, Ordering::Relaxed);
                }
                ui.spinner();
                let elapsed = self.bench.started.map(|s| s.elapsed().as_secs_f64()).unwrap_or(0.0);
                let mut text = format!("{} · about {} tokens", fmt_duration(elapsed), fmt_int(self.bench.chunks));
                if let Some(rate) = self.bench.live {
                    text.push_str(&format!(" · {}", fmt_rate(rate)));
                } else if self.bench.chunks == 0 {
                    text.push_str(" · waiting for first token (loading the model or reading the prompt)");
                }
                ui.label(RichText::new(text).color(BLUE));
            } else {
                let ready = reachable && !self.bench.model.is_empty();
                if ui.add_enabled(ready, egui::Button::new("Run benchmark")).clicked() {
                    self.start_benchmark();
                }
                if !reachable {
                    ui.label(RichText::new("Ollama is not reachable.").color(BAD));
                }
            }
        });

        if let Some(record) = &self.bench.last {
            ui.add_space(4.0);
            if record.ok() {
                ui.horizontal_wrapped(|ui| {
                    stat(ui, "Speed", &opt(record.tokens_per_sec.map(fmt_rate)), "generation", Some(GOOD));
                    stat(ui, "First token", &opt(record.ttft_ms.map(fmt_ms)), "after sending", None);
                    stat(ui, "Prompt speed", &opt(record.prompt_tokens_per_sec().map(fmt_rate)), &format!("{} tokens in", opt(record.prompt_tokens.map(fmt_int))), None);
                    stat(ui, "Tokens out", &opt(record.output_tokens.map(fmt_int)), "", None);
                    stat(ui, "Model load", &opt(record.load_ms.map(fmt_ms)), "", None);
                    stat(ui, "Total", &fmt_ms(record.total_ms), "", None);
                });
            } else {
                let reason = record.error.clone().unwrap_or_else(|| format!("HTTP {}", record.status));
                ui.label(RichText::new(format!("Benchmark did not finish: {reason}")).color(BAD));
            }
        }

        ui.separator();
        let benchmarks: Vec<&RequestRecord> =
            self.records.iter().filter(|r| r.source == Source::Benchmark && r.ok()).collect();
        let summaries = metrics::summarize(benchmarks.iter().copied());
        let chart_width = (ui.available_width() * 0.42).clamp(260.0, 520.0);

        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(ui.available_width() - chart_width - 12.0);
                ui.label(RichText::new("Output").strong());
                egui::ScrollArea::vertical()
                    .id_salt("bench_output")
                    .auto_shrink([false, false])
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        if self.bench.output.is_empty() {
                            ui.label(RichText::new("The model's answer streams here.").weak());
                        } else {
                            ui.add(egui::Label::new(RichText::new(&self.bench.output).monospace()).wrap());
                        }
                    });
            });
            ui.vertical(|ui| {
                ui.set_width(chart_width);
                ui.label(RichText::new("Median benchmark speed by model (tokens/s)").strong());
                if summaries.is_empty() {
                    ui.label(RichText::new("Run a benchmark to start comparing models. Results are kept between sessions.").weak());
                    return;
                }
                let bars: Vec<Bar> = summaries
                    .iter()
                    .enumerate()
                    .map(|(index, summary)| {
                        Bar::new(index as f64, summary.median_tokens_per_sec.unwrap_or(0.0))
                            .width(0.6)
                            .name(&summary.model)
                    })
                    .collect();
                let names: Vec<String> = summaries.iter().map(|s| s.model.clone()).collect();
                Plot::new("bench_bars")
                    .height((ui.available_height() - 4.0).clamp(140.0, 320.0))
                    .include_y(0.0)
                    .include_x(-0.6)
                    .include_x(names.len() as f64 - 0.4)
                    .allow_drag(false)
                    .allow_zoom(false)
                    .allow_scroll(false)
                    .allow_boxed_zoom(false)
                    .x_axis_formatter(move |mark, _range| {
                        let index = mark.value.round();
                        if (mark.value - index).abs() < 0.01 && index >= 0.0 {
                            names.get(index as usize).cloned().unwrap_or_default()
                        } else {
                            String::new()
                        }
                    })
                    .show(ui, |plot_ui| {
                        plot_ui.bar_chart(BarChart::new("Median speed", bars).color(WARN));
                    });
                for summary in &summaries {
                    ui.label(
                        RichText::new(format!(
                            "{}: {} over {} runs",
                            summary.model,
                            opt(summary.median_tokens_per_sec.map(fmt_rate)),
                            summary.requests
                        ))
                        .weak(),
                    );
                }
            });
        });
    }

    // -----------------------------------------------------------------
    // Models
    // -----------------------------------------------------------------

    fn models(&mut self, ui: &mut egui::Ui) {
        let local_bytes: u64 = self.installed.iter().filter(|m| !m.is_cloud()).map(|m| m.size).sum();
        ui.horizontal(|ui| {
            ui.label(format!(
                "{} models installed, {} on disk",
                self.installed.len(),
                fmt_gib(local_bytes)
            ));
            if ui.button("Refresh").clicked() {
                self.refresh.store(true, Ordering::Relaxed);
            }
        });
        if self.installed.is_empty() {
            ui.label(RichText::new("No models found.").weak());
            return;
        }
        ui.add_space(4.0);

        let row_height = ui.text_style_height(&egui::TextStyle::Body) + 8.0;
        let mut action: Option<(String, bool)> = None;
        TableBuilder::new(ui)
            .striped(true)
            .column(Column::initial(240.0).at_least(120.0).clip(true).resizable(true))
            .column(Column::exact(90.0))
            .column(Column::exact(90.0))
            .column(Column::exact(90.0))
            .column(Column::exact(110.0))
            .column(Column::exact(90.0))
            .column(Column::initial(200.0).at_least(80.0).clip(true).resizable(true))
            .column(Column::exact(110.0))
            .column(Column::remainder())
            .header(22.0, |mut header| {
                for title in ["Model", "Size", "Parameters", "Precision", "Format", "Context", "Can do", "Changed", ""] {
                    header.col(|ui| {
                        ui.strong(title);
                    });
                }
            })
            .body(|mut body| {
                for model in &self.installed {
                    let loaded = self.running.iter().any(|r| r.name == model.name);
                    body.row(row_height, |mut row| {
                        row.col(|ui| {
                            ui.label(RichText::new(&model.name).strong());
                        });
                        row.col(|ui| {
                            if model.is_cloud() {
                                ui.label(RichText::new("cloud").weak());
                            } else {
                                ui.label(fmt_gib(model.size));
                            }
                        });
                        row.col(|ui| {
                            ui.label(&model.details.parameter_size);
                        });
                        row.col(|ui| {
                            ui.label(&model.details.quantization_level);
                        });
                        row.col(|ui| {
                            let mut parts = vec![model.details.format.clone()];
                            if let Some(runner) = &model.details.runner {
                                parts.push(runner.clone());
                            }
                            parts.retain(|p| !p.is_empty());
                            ui.label(RichText::new(parts.join(" · ")).weak());
                        });
                        row.col(|ui| {
                            ui.label(opt(model.details.context_length.map(fmt_int)));
                        });
                        row.col(|ui| {
                            ui.label(RichText::new(model.capabilities.join(", ")).weak());
                        });
                        row.col(|ui| {
                            ui.label(RichText::new(date_only(&model.modified_at)).weak());
                        });
                        row.col(|ui| {
                            if model.is_cloud() {
                                ui.label(RichText::new("runs on Ollama's servers").weak());
                            } else if loaded {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("loaded").color(GOOD));
                                    if ui.small_button("Unload").clicked() {
                                        action = Some((model.name.clone(), false));
                                    }
                                });
                            } else if ui.small_button("Load").clicked() {
                                action = Some((model.name.clone(), true));
                            }
                        });
                    });
                }
            });
        if let Some((model, load)) = action {
            self.start_action(&model, load);
        }
    }
}

impl eframe::App for DashApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.receive();
        // Keep countdowns and elapsed times ticking between events.
        ui.ctx().request_repaint_after(Duration::from_millis(500));

        egui::Panel::top("top_bar").show(ui, |ui| self.top_bar(ui));
        egui::CentralPanel::default().show(ui, |ui| match self.tab {
            Tab::Overview => self.overview(ui),
            Tab::Requests => self.requests(ui),
            Tab::Benchmark => self.benchmark(ui),
            Tab::Models => self.models(ui),
        });
    }
}

// ---------------------------------------------------------------------------
// Shared pieces
// ---------------------------------------------------------------------------

/// A readout: small label, large value, small note underneath.
fn stat(ui: &mut egui::Ui, label: &str, value: &str, note: &str, color: Option<Color32>) {
    ui.vertical(|ui| {
        ui.label(RichText::new(label).small().weak());
        let text = RichText::new(value).size(19.0);
        ui.label(match color {
            Some(color) => text.color(color),
            None => text,
        });
        if !note.is_empty() {
            ui.label(RichText::new(note).small().weak());
        }
    });
    ui.add_space(20.0);
}

fn opt(text: Option<String>) -> String {
    text.unwrap_or_else(|| "–".to_string())
}

fn fmt_rate(tokens_per_sec: f64) -> String {
    if tokens_per_sec >= 100.0 {
        format!("{tokens_per_sec:.0} tok/s")
    } else {
        format!("{tokens_per_sec:.1} tok/s")
    }
}

fn fmt_gib(bytes: u64) -> String {
    let gib = bytes as f64 / GIB;
    if gib >= 10.0 {
        format!("{gib:.1} GiB")
    } else if gib >= 1.0 {
        format!("{gib:.2} GiB")
    } else {
        format!("{:.0} MiB", bytes as f64 / (1024.0 * 1024.0))
    }
}

fn fmt_ms(ms: f64) -> String {
    if ms < 1000.0 {
        format!("{ms:.0} ms")
    } else {
        fmt_duration(ms / 1000.0)
    }
}

fn fmt_duration(seconds: f64) -> String {
    if seconds < 60.0 {
        format!("{seconds:.1} s")
    } else if seconds < 3600.0 {
        format!("{}m {:02}s", (seconds / 60.0) as u64, (seconds % 60.0) as u64)
    } else {
        format!("{}h {:02}m", (seconds / 3600.0) as u64, ((seconds % 3600.0) / 60.0) as u64)
    }
}

/// 1234567 -> "1,234,567"
fn fmt_int(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn local_time(unix_ms: i64) -> String {
    match Local.timestamp_millis_opt(unix_ms).single() {
        Some(time) => time.format("%b %-d %H:%M:%S").to_string(),
        None => "–".to_string(),
    }
}

/// "2026-12-13T14:41:57.39-05:00" -> "2026-12-13"
fn date_only(timestamp: &str) -> &str {
    timestamp.split('T').next().unwrap_or(timestamp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_values_for_display() {
        assert_eq!(fmt_rate(16.1966), "16.2 tok/s");
        assert_eq!(fmt_rate(78.43), "78.4 tok/s");
        assert_eq!(fmt_rate(216.67), "217 tok/s");
        assert_eq!(fmt_gib(19_588_583_144), "18.2 GiB");
        assert_eq!(fmt_gib(5_333_539_264), "4.97 GiB");
        assert_eq!(fmt_gib(274_302_450), "262 MiB");
        assert_eq!(fmt_ms(437.59), "438 ms");
        assert_eq!(fmt_ms(2710.0), "2.7 s");
        assert_eq!(fmt_duration(240.0), "4m 00s");
        assert_eq!(fmt_duration(3725.0), "1h 02m");
        assert_eq!(fmt_int(0), "0");
        assert_eq!(fmt_int(32768), "32,768");
        assert_eq!(fmt_int(1_000_000), "1,000,000");
        assert_eq!(opt(None), "–");
        assert_eq!(date_only("2026-12-13T14:41:57.390028812-05:00"), "2026-12-13");
        assert_eq!(date_only(""), "");
    }

    #[test]
    fn long_prompt_is_long_and_changes_each_run() {
        let first = long_prompt();
        assert!(first.len() > 10_000);
        assert!(first.ends_with("summarize what the crew does."));
        std::thread::sleep(Duration::from_millis(3));
        assert_ne!(first, long_prompt());
    }

    #[test]
    fn presets_are_usable() {
        assert_eq!(PRESETS.len(), 4);
        assert!(PRESETS.iter().all(|(name, _, max)| !name.is_empty() && *max > 0));
        assert!(PRESETS.iter().filter(|(_, prompt, _)| prompt.is_empty()).count() == 1);
    }
}
