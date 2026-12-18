//! Samples the machine: CPU, memory, GPU load, and the Ollama processes.

use sysinfo::{Gpus, ProcessRefreshKind, ProcessesToUpdate, System, UpdateKind};

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SysSample {
    /// All cores averaged, 0..=100.
    pub cpu_pct: f32,
    pub mem_used: u64,
    pub mem_total: u64,
    pub swap_used: u64,
    /// GPU load 0..=100, where the system reports it.
    pub gpu_pct: Option<f32>,
    /// CPU used by Ollama's processes, as a share of the whole machine.
    pub ollama_cpu_pct: f32,
    /// Resident memory of Ollama's processes. On Apple silicon this can
    /// leave out memory held by the GPU; `/api/ps` is the better figure
    /// for model memory.
    pub ollama_rss: u64,
    pub ollama_processes: usize,
}

pub struct SysMonitor {
    system: System,
    gpus: Option<Gpus>,
    own_pid: Option<sysinfo::Pid>,
}

impl SysMonitor {
    pub fn new() -> Option<Self> {
        let mut system = System::new().ok()?;
        system.refresh_cpu_usage();
        system.refresh_memory();
        Some(SysMonitor {
            system,
            gpus: Gpus::new_with_refreshed_list().ok(),
            own_pid: sysinfo::get_current_pid().ok(),
        })
    }

    /// Takes a reading. CPU figures cover the time since the last call, so
    /// call this at a steady interval (at least 200 ms apart).
    pub fn sample(&mut self) -> SysSample {
        self.system.refresh_cpu_usage();
        self.system.refresh_memory();
        self.system.refresh_processes_specifics(
            ProcessesToUpdate::All,
            true,
            ProcessRefreshKind::nothing()
                .with_cpu()
                .with_memory()
                .with_exe(UpdateKind::OnlyIfNotSet),
        );

        let cores = self.system.cpus().len().max(1) as f32;
        let (mut cpu, mut rss, mut count) = (0.0f32, 0u64, 0usize);
        for (pid, process) in self.system.processes() {
            if Some(*pid) == self.own_pid {
                continue;
            }
            let name = process.name().to_string_lossy();
            let exe = process.exe().map(|p| p.to_string_lossy()).unwrap_or_default();
            if is_ollama_process(&name, &exe) {
                cpu += process.cpu_usage();
                rss += process.memory();
                count += 1;
            }
        }

        let gpu_pct = self.gpus.as_mut().and_then(|gpus| {
            gpus.refresh(true);
            gpus.iter().filter_map(|gpu| gpu.usage()).reduce(f32::max)
        });

        SysSample {
            cpu_pct: self.system.global_cpu_usage().clamp(0.0, 100.0),
            mem_used: self.system.used_memory(),
            mem_total: self.system.total_memory(),
            swap_used: self.system.used_swap(),
            gpu_pct: gpu_pct.map(|pct| pct.clamp(0.0, 100.0)),
            // Per-process CPU is "percent of one core"; rescale to the machine.
            ollama_cpu_pct: (cpu / cores).clamp(0.0, 100.0),
            ollama_rss: rss,
            ollama_processes: count,
        }
    }
}

/// Ollama's server and its model runners, but not this dashboard.
fn is_ollama_process(name: &str, exe: &str) -> bool {
    let (name, exe) = (name.to_lowercase(), exe.to_lowercase());
    let mentions = |text: &str| text.contains("ollama") && !text.contains("ollama-dash");
    mentions(&name) || (mentions(&exe) && !name.contains("ollama-dash"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_ollama_processes() {
        assert!(is_ollama_process("ollama", "/usr/local/bin/ollama"));
        assert!(is_ollama_process("Ollama", "/Applications/Ollama.app/Contents/MacOS/Ollama"));
        assert!(is_ollama_process("ollama_llama_server", ""));
        // A runner with another name, launched from inside the Ollama app.
        assert!(is_ollama_process("mlx-runner", "/Applications/Ollama.app/Contents/Resources/mlx-runner"));
        assert!(!is_ollama_process("ollama-dash", "/Users/me/dev/ollama-dash/target/debug/ollama-dash"));
        assert!(!is_ollama_process("cargo", "/Users/me/.cargo/bin/cargo"));
        assert!(!is_ollama_process("zsh", ""));
    }

    #[test]
    fn samples_this_machine() {
        let mut monitor = SysMonitor::new().expect("system info available");
        std::thread::sleep(std::time::Duration::from_millis(250));
        let sample = monitor.sample();
        assert!(sample.mem_total > 0);
        assert!(sample.mem_used > 0 && sample.mem_used <= sample.mem_total);
        assert!((0.0..=100.0).contains(&sample.cpu_pct));
        assert!((0.0..=100.0).contains(&sample.ollama_cpu_pct));
    }
}
