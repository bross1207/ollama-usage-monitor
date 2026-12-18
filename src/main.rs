// Don't open a console window alongside the app on Windows release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod history;
mod metrics;
mod ollama;
mod proxy;
mod sysmon;
mod worker;

use std::net::{Ipv4Addr, SocketAddr};

use eframe::egui;

const DEFAULT_PROXY_PORT: u16 = 11435;

/// Settings come from the environment:
///
/// * `OLLAMA_HOST`: where Ollama is (default 127.0.0.1:11434), the same
///   variable Ollama's own tools read.
/// * `OLLAMA_DASH_PROXY_PORT`: port for the built-in proxy (default 11435),
///   or `off` to disable it.
fn config() -> app::Config {
    let ollama_host = ollama::normalize_host(&std::env::var("OLLAMA_HOST").unwrap_or_default());
    let proxy_listen = match std::env::var("OLLAMA_DASH_PROXY_PORT") {
        Ok(value) if value.eq_ignore_ascii_case("off") || value == "0" => None,
        Ok(value) => Some(value.parse().unwrap_or(DEFAULT_PROXY_PORT)),
        Err(_) => Some(DEFAULT_PROXY_PORT),
    }
    // Loopback only: the proxy is for programs on this machine.
    .map(|port| SocketAddr::from((Ipv4Addr::LOCALHOST, port)));
    app::Config { ollama_host, proxy_listen }
}

/// The app icon, embedded in the binary. It shows in the Dock while the app
/// runs; without it eframe would show its own default icon there.
fn app_icon() -> egui::IconData {
    eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon-256.png"))
        .expect("assets/icon-256.png is a valid PNG")
}

fn main() -> eframe::Result {
    let config = config();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Ollama Dash")
            .with_icon(app_icon())
            .with_inner_size([1280.0, 860.0])
            .with_min_inner_size([980.0, 640.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Ollama Dash",
        options,
        Box::new(move |cc| Ok(Box::new(app::DashApp::new(cc, config)))),
    )
}
