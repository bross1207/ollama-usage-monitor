//! Keeps finished requests on disk so speeds can be compared across
//! sessions. One JSON object per line, appended as requests finish.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::metrics::RequestRecord;

/// Records kept when the file is trimmed at startup.
pub const MAX_RECORDS: usize = 5000;

pub struct History {
    path: Option<PathBuf>,
}

impl History {
    /// History in the platform data folder, e.g. on macOS
    /// ~/Library/Application Support/ollama-dash/requests.jsonl
    pub fn default_location() -> History {
        History { path: dirs::data_dir().map(|dir| dir.join("ollama-dash").join("requests.jsonl")) }
    }

    pub fn at(path: PathBuf) -> History {
        History { path: Some(path) }
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Reads saved records, oldest first. Unreadable lines are skipped. If
    /// the file has grown past `MAX_RECORDS`, it is rewritten with the
    /// newest ones.
    pub fn load(&self) -> Vec<RequestRecord> {
        let Some(path) = &self.path else { return Vec::new() };
        let Ok(text) = fs::read_to_string(path) else { return Vec::new() };
        let mut records: Vec<RequestRecord> =
            text.lines().filter_map(|line| serde_json::from_str(line).ok()).collect();
        if records.len() > MAX_RECORDS {
            records.drain(..records.len() - MAX_RECORDS);
            let rewritten: String = records
                .iter()
                .filter_map(|record| serde_json::to_string(record).ok())
                .map(|line| line + "\n")
                .collect();
            let _ = fs::write(path, rewritten);
        }
        records
    }

    /// Adds one record. Failures are ignored: history is a convenience.
    pub fn append(&self, record: &RequestRecord) {
        let Some(path) = &self.path else { return };
        if let Some(dir) = path.parent() {
            let _ = fs::create_dir_all(dir);
        }
        let Ok(line) = serde_json::to_string(record) else { return };
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(file, "{line}");
        }
    }

    pub fn clear(&self) {
        if let Some(path) = &self.path {
            let _ = fs::write(path, "");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::Source;

    fn record(n: i64) -> RequestRecord {
        RequestRecord {
            started_unix_ms: n,
            source: Source::Benchmark,
            endpoint: "/api/chat".into(),
            model: "m".into(),
            status: 200,
            error: None,
            streamed: true,
            total_ms: 10.0,
            ttft_ms: Some(1.0),
            load_ms: None,
            prompt_tokens: Some(3),
            cached_prompt_tokens: None,
            prompt_ms: None,
            output_tokens: Some(5),
            eval_ms: Some(100.0),
            tokens_per_sec: Some(50.0),
            exact: true,
        }
    }

    #[test]
    fn appends_loads_trims_and_clears() {
        let dir = std::env::temp_dir().join(format!("ollama-dash-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let history = History::at(dir.join("nested").join("requests.jsonl"));
        assert!(history.load().is_empty());

        history.append(&record(1));
        history.append(&record(2));
        // A damaged line in the middle doesn't lose the rest.
        let path = history.path().unwrap().to_path_buf();
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        writeln!(file, "{{not json").unwrap();
        history.append(&record(3));
        let loaded = history.load();
        assert_eq!(loaded.iter().map(|r| r.started_unix_ms).collect::<Vec<_>>(), [1, 2, 3]);
        assert_eq!(loaded[0], record(1));

        // Over the cap: only the newest are kept, and the file is rewritten.
        let many: String = (0..MAX_RECORDS as i64 + 10)
            .map(|n| serde_json::to_string(&record(n)).unwrap() + "\n")
            .collect();
        fs::write(&path, many).unwrap();
        let loaded = history.load();
        assert_eq!(loaded.len(), MAX_RECORDS);
        assert_eq!(loaded[0].started_unix_ms, 10);
        assert_eq!(fs::read_to_string(&path).unwrap().lines().count(), MAX_RECORDS);

        history.clear();
        assert!(history.load().is_empty());
        fs::remove_dir_all(&dir).unwrap();
    }
}
