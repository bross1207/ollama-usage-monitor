//! Ollama's HTTP API: the response shapes the dashboard reads, and a small
//! blocking client. Field lists are deliberately partial; unknown fields
//! are ignored so newer Ollama versions keep working.

use std::time::Duration;

use serde::Deserialize;
use serde_json::{json, Value};

pub const DEFAULT_HOST: &str = "127.0.0.1:11434";

#[derive(Debug, Clone, Deserialize)]
pub struct VersionResponse {
    pub version: String,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct ModelDetails {
    pub format: String,
    pub family: String,
    pub parameter_size: String,
    pub quantization_level: String,
    pub context_length: Option<u64>,
    pub runner: Option<String>,
}

/// One entry of `GET /api/tags`: a model on disk (or a cloud model stub).
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct InstalledModel {
    pub name: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub modified_at: String,
    #[serde(default)]
    pub details: ModelDetails,
    #[serde(default)]
    pub capabilities: Vec<String>,
    /// Set for models that run on Ollama's servers, not this machine.
    #[serde(default)]
    pub remote_host: Option<String>,
}

impl InstalledModel {
    pub fn is_cloud(&self) -> bool {
        self.remote_host.is_some()
    }

    pub fn can_generate(&self) -> bool {
        self.capabilities.is_empty() || self.capabilities.iter().any(|c| c == "completion")
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct TagsResponse {
    #[serde(default)]
    pub models: Vec<InstalledModel>,
}

/// One entry of `GET /api/ps`: a model loaded in memory right now.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct RunningModel {
    pub name: String,
    /// Total memory the loaded model occupies, in bytes.
    #[serde(default)]
    pub size: u64,
    /// The part of `size` that is on the GPU.
    #[serde(default)]
    pub size_vram: u64,
    #[serde(default)]
    pub expires_at: String,
    #[serde(default)]
    pub context_length: Option<u64>,
    #[serde(default)]
    pub details: ModelDetails,
    #[serde(default)]
    pub runner: Option<String>,
}

impl RunningModel {
    /// Share of the model on the GPU, 0.0..=1.0.
    pub fn gpu_fraction(&self) -> f64 {
        if self.size == 0 {
            0.0
        } else {
            (self.size_vram as f64 / self.size as f64).clamp(0.0, 1.0)
        }
    }

    /// Seconds until Ollama unloads the model, if it says.
    pub fn seconds_until_unload(&self, now: chrono::DateTime<chrono::Utc>) -> Option<i64> {
        let expires = chrono::DateTime::parse_from_rfc3339(&self.expires_at).ok()?;
        Some((expires.with_timezone(&chrono::Utc) - now).num_seconds())
    }

    pub fn runner_name(&self) -> Option<&str> {
        self.runner.as_deref().or(self.details.runner.as_deref())
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct PsResponse {
    #[serde(default)]
    pub models: Vec<RunningModel>,
}

/// Turns an `OLLAMA_HOST`-style value into "host:port".
/// Accepts "host", "host:port", "http://host:port/", and maps the bind-all
/// addresses a server might be configured with to localhost.
pub fn normalize_host(raw: &str) -> String {
    let mut host = raw.trim();
    for scheme in ["http://", "https://"] {
        host = host.strip_prefix(scheme).unwrap_or(host);
    }
    let host = host.split('/').next().unwrap_or("").trim();
    if host.is_empty() {
        return DEFAULT_HOST.to_string();
    }
    let (name, port) = match host.rsplit_once(':') {
        Some((name, port)) if port.chars().all(|c| c.is_ascii_digit()) && !port.is_empty() => {
            (name, port)
        }
        _ => (host, "11434"),
    };
    let name = match name {
        "" | "0.0.0.0" | "[::]" => "127.0.0.1",
        other => other,
    };
    format!("{name}:{port}")
}

/// Blocking client for the calls the dashboard makes itself.
#[derive(Clone)]
pub struct Client {
    pub host: String,
    quick: ureq::Agent,
    slow: ureq::Agent,
}

impl Client {
    pub fn new(host: &str) -> Self {
        let agent = |total: Option<Duration>| -> ureq::Agent {
            ureq::Agent::new_with_config(
                ureq::Agent::config_builder()
                    .timeout_connect(Some(Duration::from_secs(3)))
                    .timeout_global(total)
                    // Read error bodies ourselves; Ollama explains failures in JSON.
                    .http_status_as_error(false)
                    .build(),
            )
        };
        Client {
            host: host.to_string(),
            quick: agent(Some(Duration::from_secs(5))),
            // Generations can run for minutes; loading a big model too.
            slow: agent(None),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.host)
    }

    fn get<T: serde::de::DeserializeOwned>(&self, path: &str) -> Result<T, String> {
        let mut response = self.quick.get(self.url(path)).call().map_err(|e| e.to_string())?;
        if !response.status().is_success() {
            return Err(format!("HTTP {} from {path}", response.status().as_u16()));
        }
        let text = response.body_mut().read_to_string().map_err(|e| e.to_string())?;
        serde_json::from_str(&text).map_err(|e| format!("unexpected response from {path}: {e}"))
    }

    pub fn version(&self) -> Result<String, String> {
        self.get::<VersionResponse>("/api/version").map(|v| v.version)
    }

    pub fn installed(&self) -> Result<Vec<InstalledModel>, String> {
        self.get::<TagsResponse>("/api/tags").map(|t| t.models)
    }

    pub fn running(&self) -> Result<Vec<RunningModel>, String> {
        self.get::<PsResponse>("/api/ps").map(|p| p.models)
    }

    /// Loads a model into memory (an empty generate request does that).
    pub fn load(&self, model: &str) -> Result<(), String> {
        self.generate_control(json!({ "model": model }))
    }

    /// Unloads a model from memory right away.
    pub fn unload(&self, model: &str) -> Result<(), String> {
        self.generate_control(json!({ "model": model, "keep_alive": 0 }))
    }

    fn generate_control(&self, body: Value) -> Result<(), String> {
        let mut response = self
            .slow
            .post(self.url("/api/generate"))
            .header("Content-Type", "application/json")
            .send(body.to_string())
            .map_err(|e| e.to_string())?;
        let status = response.status();
        let text = response.body_mut().read_to_string().unwrap_or_default();
        if status.is_success() {
            return Ok(());
        }
        let message = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| v["error"].as_str().map(str::to_string))
            .unwrap_or_else(|| format!("HTTP {}", status.as_u16()));
        Err(message)
    }

    /// Starts a streamed chat. Returns the HTTP status and a reader over
    /// the newline-delimited JSON body.
    pub fn chat_stream(
        &self,
        model: &str,
        prompt: &str,
        max_tokens: u32,
    ) -> Result<(u16, impl std::io::Read + use<>), String> {
        let body = json!({
            "model": model,
            "messages": [{ "role": "user", "content": prompt }],
            "stream": true,
            "options": { "num_predict": max_tokens },
        });
        let response = self
            .slow
            .post(self.url("/api/chat"))
            .header("Content-Type", "application/json")
            .send(body.to_string())
            .map_err(|e| e.to_string())?;
        let status = response.status().as_u16();
        Ok((status, response.into_body().into_reader()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Real responses captured from Ollama 0.40.23.
    const TAGS: &str = r#"{"models":[{"name":"qwen3.8:27b","model":"qwen3.8:27b","modified_at":"2026-12-13T14:41:57.390028812-05:00","size":18174721847,"digest":"47951e4a666180bc2aedfc93c169472f2de783696fe196efbf063f5730ecf163","details":{"parent_model":"","format":"safetensors","family":"","families":null,"parameter_size":"","quantization_level":"nvfp4","runner":"mlx"},"capabilities":["completion","vision","tools","thinking"]},{"name":"nomic-embed-text:latest","model":"nomic-embed-text:latest","modified_at":"2026-11-01T12:26:06.527808474-05:00","size":274302450,"digest":"0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f","details":{"parent_model":"","format":"gguf","family":"nomic-bert","families":["nomic-bert"],"parameter_size":"137M","quantization_level":"F16","context_length":2048,"embedding_length":768,"runner":"ggml"},"capabilities":["embedding"]},{"name":"glm-5.2:cloud","model":"glm-5.2:cloud","remote_model":"glm-5.2","remote_host":"https://ollama.com","modified_at":"2026-08-15T19:29:33.066757142-04:00","size":290,"digest":"7e916d58b3256274892e4dc7ef6723ab2528d797da47907c1887899020ec035b","details":{"parent_model":"","format":"","family":"","families":null,"parameter_size":"756B","quantization_level":"","context_length":1000000},"capabilities":["thinking","completion","tools"]}]}"#;
    const PS: &str = r#"{"models":[{"name":"qwen3.8:27b","model":"qwen3.8:27b","size":19588583144,"digest":"47951e4a666180bc2aedfc93c169472f2de783696fe196efbf063f5730ecf163","details":{"parent_model":"","format":"safetensors","family":"","families":null,"parameter_size":"","quantization_level":"nvfp4"},"expires_at":"2026-12-17T11:31:27.94077-05:00","size_vram":19588583144,"context_length":32768,"runner":"mlx"}]}"#;

    #[test]
    fn parses_real_tags_response() {
        let tags: TagsResponse = serde_json::from_str(TAGS).unwrap();
        assert_eq!(tags.models.len(), 3);
        let qwen = &tags.models[0];
        assert_eq!(qwen.name, "qwen3.8:27b");
        assert_eq!(qwen.size, 18_174_721_847);
        assert_eq!(qwen.details.quantization_level, "nvfp4");
        assert_eq!(qwen.details.runner.as_deref(), Some("mlx"));
        assert!(qwen.can_generate() && !qwen.is_cloud());

        let embed = &tags.models[1];
        assert!(!embed.can_generate());
        assert_eq!(embed.details.context_length, Some(2048));

        let cloud = &tags.models[2];
        assert!(cloud.is_cloud() && cloud.can_generate());
    }

    #[test]
    fn parses_real_ps_response() {
        let ps: PsResponse = serde_json::from_str(PS).unwrap();
        let model = &ps.models[0];
        assert_eq!(model.size, 19_588_583_144);
        assert_eq!(model.gpu_fraction(), 1.0);
        assert_eq!(model.context_length, Some(32768));
        assert_eq!(model.runner_name(), Some("mlx"));

        let now = chrono::DateTime::parse_from_rfc3339("2026-12-17T16:27:27.94077Z").unwrap().with_timezone(&chrono::Utc);
        assert_eq!(model.seconds_until_unload(now), Some(240));

        // Empty and partial responses are fine.
        assert!(serde_json::from_str::<PsResponse>(r#"{"models":[]}"#).unwrap().models.is_empty());
        assert!(serde_json::from_str::<PsResponse>("{}").unwrap().models.is_empty());
        let partial: PsResponse = serde_json::from_str(r#"{"models":[{"name":"m","size":100,"size_vram":25}]}"#).unwrap();
        assert_eq!(partial.models[0].gpu_fraction(), 0.25);
        assert_eq!(partial.models[0].seconds_until_unload(now), None);
    }

    #[test]
    fn normalizes_host_settings() {
        assert_eq!(normalize_host(""), "127.0.0.1:11434");
        assert_eq!(normalize_host("localhost"), "localhost:11434");
        assert_eq!(normalize_host("127.0.0.1:11434"), "127.0.0.1:11434");
        assert_eq!(normalize_host("http://localhost:11434/"), "localhost:11434");
        assert_eq!(normalize_host("https://box.local:8443/v1"), "box.local:8443");
        assert_eq!(normalize_host("0.0.0.0"), "127.0.0.1:11434");
        assert_eq!(normalize_host("0.0.0.0:11500"), "127.0.0.1:11500");
        assert_eq!(normalize_host(":11500"), "127.0.0.1:11500");
        assert_eq!(normalize_host("  192.168.1.20:11434 "), "192.168.1.20:11434");
    }
}
