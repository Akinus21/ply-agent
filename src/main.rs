// ply-agent: probes this machine, registers with ply-orchestrate,
// heartbeats, and supervises a local ggml-rpc-server when assigned a
// layer slice. Holds exactly ONE slice at a time (see
// ply-orchestrate/docs/design-build-v01.md, one-slice rule).

use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const LLAMA_CPP_TAG: &str = "b13876";
static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_sig: i32) {
    STOP.store(true, Ordering::SeqCst);
}

// ---------- probe ----------

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct GpuInfo {
    pub name: String,
    pub vram_total_gb: f64,
    pub vram_free_gb: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Probe {
    pub hostname: String,
    pub os: String,
    pub arch: String,
    pub kernel: String,
    pub cpu_model: String,
    pub cores: usize,
    pub ram_total_gb: f64,
    pub ram_avail_gb: f64,
    pub gpu: Option<GpuInfo>,
    pub disk_free_gb: f64,
    pub benchmark_gflops: f64,
    pub offer_gb: f64,
    pub llama_cpp_tag: String,
    pub agent_version: String,
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

pub fn parse_meminfo(text: &str) -> (f64, f64) {
    let mut total = 0.0;
    let mut avail = 0.0;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("MemTotal:") => {
                total = parts.next().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0) / 1_048_576.0;
            }
            Some("MemAvailable:") => {
                avail = parts.next().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0) / 1_048_576.0;
            }
            _ => {}
        }
    }
    (round2(total), round2(avail))
}

pub fn parse_cpu_model(text: &str) -> String {
    for line in text.lines() {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim() == "model name" {
                return v.trim().to_string();
            }
        }
    }
    "unknown".to_string()
}

/// Offer rule: GPU present -> 90% of free VRAM, else 60% of available RAM.
pub fn compute_offer(gpu_free_gb: Option<f64>, ram_avail_gb: f64) -> f64 {
    match gpu_free_gb {
        Some(free) => round2(free * 0.9),
        None => round2(ram_avail_gb * 0.6),
    }
}

fn read_file(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

fn probe_gpu() -> Option<GpuInfo> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next()?;
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 3 {
        return None;
    }
    let total_mib: f64 = parts[1].parse().ok()?;
    let free_mib: f64 = parts[2].parse().ok()?;
    Some(GpuInfo {
        name: parts[0].to_string(),
        vram_total_gb: round2(total_mib / 1024.0),
        vram_free_gb: round2(free_mib / 1024.0),
    })
}

fn disk_free_gb() -> f64 {
    let out = Command::new("df").args(["-k", "."]).output();
    if let Ok(out) = out {
        let text = String::from_utf8_lossy(&out.stdout);
        if let Some(line) = text.lines().nth(1) {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 4 {
                if let Ok(kb) = parts[3].parse::<f64>() {
                    return round2(kb / 1_048_576.0);
                }
            }
        }
    }
    0.0
}

/// f32 matmul benchmark: repeated 512x512 multiply-accumulate for ~300 ms
/// after one warmup pass. Returns measured GFLOP/s.
pub fn benchmark_gflops() -> f64 {
    const N: usize = 512;
    let a: Vec<f32> = (0..N * N).map(|i| ((i % 97) as f32) * 0.001).collect();
    let b: Vec<f32> = (0..N * N).map(|i| ((i % 89) as f32) * 0.002).collect();
    let mut c: Vec<f32> = vec![0.0; N * N];
    let matmul = |a: &Vec<f32>, b: &Vec<f32>, c: &mut Vec<f32>| {
        for i in 0..N {
            for k in 0..N {
                let aik = a[i * N + k];
                for j in 0..N {
                    c[i * N + j] += aik * b[k * N + j];
                }
            }
        }
    };
    matmul(&a, &b, &mut c); // warmup
    let start = Instant::now();
    let mut iters: u64 = 0;
    while start.elapsed() < Duration::from_millis(300) {
        matmul(&a, &b, &mut c);
        iters += 1;
    }
    let secs = start.elapsed().as_secs_f64();
    std::hint::black_box(c[0]);
    let flops = iters as f64 * 2.0 * (N as f64).powi(3);
    round2(flops / secs / 1e9)
}

pub fn probe() -> Probe {
    let hostname = read_file("/proc/sys/kernel/hostname").trim().to_string();
    let kernel = read_file("/proc/sys/kernel/osrelease").trim().to_string();
    let (ram_total_gb, ram_avail_gb) = parse_meminfo(&read_file("/proc/meminfo"));
    let cpu_model = parse_cpu_model(&read_file("/proc/cpuinfo"));
    let gpu = probe_gpu();
    let benchmark = match std::env::var("PLY_BENCH_GFLOPS") {
        Ok(v) => v.parse::<f64>().unwrap_or_else(|_| benchmark_gflops()),
        Err(_) => benchmark_gflops(),
    };
    let offer = match std::env::var("PLY_OFFER_GB") {
        Ok(v) => v.parse::<f64>().unwrap_or_else(|_| {
            compute_offer(gpu.as_ref().map(|g| g.vram_free_gb), ram_avail_gb)
        }),
        Err(_) => compute_offer(gpu.as_ref().map(|g| g.vram_free_gb), ram_avail_gb),
    };
    Probe {
        hostname,
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        kernel,
        cpu_model,
        cores: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        ram_total_gb,
        ram_avail_gb,
        gpu,
        disk_free_gb: disk_free_gb(),
        benchmark_gflops: benchmark,
        offer_gb: offer,
        llama_cpp_tag: LLAMA_CPP_TAG.to_string(),
        agent_version: env!("CARGO_PKG_VERSION").to_string(),
    }
}

// ---------- identity ----------

fn state_dir() -> PathBuf {
    if let Ok(d) = std::env::var("PLY_STATE_DIR") {
        return PathBuf::from(d);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".local/share/ply-agent")
}

fn install_id(dir: &Path) -> String {
    let path = dir.join("install_id");
    if let Ok(id) = std::fs::read_to_string(&path) {
        let id = id.trim().to_string();
        if !id.is_empty() {
            return id;
        }
    }
    let mut h = DefaultHasher::new();
    read_file("/proc/sys/kernel/hostname").hash(&mut h);
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
        .hash(&mut h);
    std::process::id().hash(&mut h);
    let id = format!("{:016x}", h.finish());
    let _ = std::fs::create_dir_all(dir);
    let _ = std::fs::write(&path, &id);
    id
}

fn worker_identity(dir: &Path) -> (String, String) {
    let hostname = read_file("/proc/sys/kernel/hostname").trim().to_string();
    let id = install_id(dir);
    let short: String = id.chars().take(8).collect();
    (format!("{}-{}", hostname, short), hostname)
}

// ---------- discovery ----------

/// Pick the server from parsed `tailscale status --json` output:
/// a peer tagged tag:ply-server wins; else a peer whose HostName
/// contains "ply". Returns http://<first TailscaleIP>:7950.
pub fn server_from_tailscale_status(status: &serde_json::Value) -> Option<String> {
    let peers = status.get("Peer")?.as_object()?;
    let mut list: Vec<&serde_json::Value> = peers.values().collect();
    list.sort_by_key(|p| {
        p.get("HostName")
            .and_then(|h| h.as_str())
            .unwrap_or("")
            .to_string()
    });
    let pick = |pred: &dyn Fn(&serde_json::Value) -> bool| -> Option<String> {
        for p in &list {
            if pred(p) {
                if let Some(ip) = p
                    .get("TailscaleIPs")
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.first())
                    .and_then(|v| v.as_str())
                {
                    return Some(format!("http://{}:7950", ip));
                }
            }
        }
        None
    };
    let tagged = pick(&|p: &serde_json::Value| {
        p.get("Tags")
            .and_then(|t| t.as_array())
            .map(|a| a.iter().any(|t| t.as_str() == Some("tag:ply-server")))
            .unwrap_or(false)
    });
    if tagged.is_some() {
        return tagged;
    }
    pick(&|p: &serde_json::Value| {
        p.get("HostName")
            .and_then(|h| h.as_str())
            .map(|h| h.to_lowercase().contains("ply"))
            .unwrap_or(false)
    })
}

pub fn resolve_server() -> String {
    if let Ok(s) = std::env::var("PLY_SERVER") {
        if !s.trim().is_empty() {
            return s.trim().trim_end_matches('/').to_string();
        }
    }
    if let Ok(out) = Command::new("tailscale").args(["status", "--json"]).output() {
        if out.status.success() {
            if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&out.stdout) {
                if let Some(url) = server_from_tailscale_status(&v) {
                    return url;
                }
            }
        }
    }
    "http://127.0.0.1:7950".to_string()
}

// ---------- minimal HTTP client ----------

fn http_post(base: &str, path: &str, body: &str) -> Result<(u16, String), String> {
    let rest = base.strip_prefix("http://").unwrap_or(base);
    let hostport = rest.split('/').next().unwrap_or(rest);
    let hostport = if hostport.contains(':') {
        hostport.to_string()
    } else {
        format!("{}:80", hostport)
    };
    let mut stream = TcpStream::connect(&hostport).map_err(|e| format!("connect {}: {}", hostport, e))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .map_err(|e| e.to_string())?;
    let mut req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        path,
        hostport,
        body.len()
    );
    if let Ok(tok) = std::env::var("PLY_TOKEN") {
        if !tok.is_empty() {
            req += &format!("x-ply-token: {}\r\n", tok);
        }
    }
    req += "\r\n";
    req += body;
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw).map_err(|e| e.to_string())?;
    let status: u16 = raw
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let body = raw
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    Ok((status, body))
}

// ---------- assignment + slice (one-slice rule) ----------

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Assignment {
    pub tier_id: String,
    pub model: String,
    pub source_url: String,
    pub layer_start: u32,
    pub layer_end: u32, // exclusive
    pub layers_total: u32,
    pub slice_gb: f64,
    pub is_first: bool,
    pub is_last: bool,
}

impl Assignment {
    fn key(&self) -> String {
        format!("{}:{}-{}", self.tier_id, self.layer_start, self.layer_end)
    }
}

/// Enforce the one-slice rule: `slice/` holds only the current
/// assignment's manifest. A change deletes the old slice first; no
/// assignment removes the slice entirely. The agent stores nothing else.
pub fn apply_slice(dir: &Path, assignment: &Option<Assignment>) -> std::io::Result<()> {
    let slice_dir = dir.join("slice");
    match assignment {
        None => {
            if slice_dir.exists() {
                std::fs::remove_dir_all(&slice_dir)?;
            }
            Ok(())
        }
        Some(a) => {
            let content = serde_json::to_string_pretty(a).unwrap_or_default();
            let current = std::fs::read_to_string(slice_dir.join("current.json")).ok();
            if current.as_deref() == Some(content.as_str()) {
                return Ok(());
            }
            if slice_dir.exists() {
                std::fs::remove_dir_all(&slice_dir)?;
            }
            std::fs::create_dir_all(&slice_dir)?;
            std::fs::write(slice_dir.join("current.json"), content)
        }
    }
}

// ---------- rpc supervision ----------

fn find_rpc_bin() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("PLY_RPC_SERVER_BIN") {
        let p = PathBuf::from(p);
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(path) = std::env::var("PATH") {
        for dir in path.split(':') {
            let cand = PathBuf::from(dir).join("ggml-rpc-server");
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    let spike = PathBuf::from(
        std::env::var("HOME").unwrap_or_default(),
    )
    .join("workspace/ply-spike/llama.cpp/build/bin/ggml-rpc-server");
    if spike.exists() {
        return Some(spike);
    }
    None
}

struct RpcChild {
    child: Child,
    key: String,
}

impl RpcChild {
    fn pid(&self) -> u32 {
        self.child.id()
    }
    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_rpc(bin: &Path, dir: &Path) -> std::io::Result<Child> {
    let port = std::env::var("PLY_RPC_PORT").unwrap_or_else(|_| "50052".to_string());
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("rpc.log"))?;
    let log2 = log.try_clone()?;
    Command::new(bin)
        .args(["-H", "0.0.0.0", "-p", &port])
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(log2))
        .spawn()
}

// ---------- daemon ----------

fn log(msg: &str) {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    println!("[ply-agent {}] {}", ts, msg);
    let _ = std::io::stdout().flush();
}

fn sleep_interruptible(secs: u64) {
    let mut waited = 0;
    while waited < secs * 5 && !STOP.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(200));
        waited += 1;
    }
}

fn post_assignment(
    base: &str,
    path: &str,
    payload: &serde_json::Value,
) -> Result<(u16, Option<Assignment>), String> {
    let (status, body) = http_post(base, path, &payload.to_string())?;
    if status == 404 {
        return Ok((404, None));
    }
    if status != 200 {
        return Err(format!("{} -> HTTP {}: {}", path, status, body));
    }
    let v: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    let assignment = v
        .get("assignment")
        .and_then(|a| serde_json::from_value::<Assignment>(a.clone()).ok());
    Ok((status, assignment))
}

fn daemon() -> i32 {
    unsafe {
        libc::signal(libc::SIGTERM, on_signal as libc::sighandler_t);
        libc::signal(libc::SIGINT, on_signal as libc::sighandler_t);
    }
    let dir = state_dir();
    let _ = std::fs::create_dir_all(&dir);
    let (worker_id, hostname) = worker_identity(&dir);
    let name = std::env::var("PLY_NAME").unwrap_or_else(|_| hostname.clone());
    let base = resolve_server();
    let heartbeat_secs: u64 = std::env::var("PLY_HEARTBEAT_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(15);
    log(&format!(
        "worker {} ({}) -> server {}",
        worker_id, name, base
    ));

    let mut rpc: Option<RpcChild> = None;
    let mut assignment: Option<Assignment> = None;

    // Register, retrying forever: a worker installed before the server
    // exists must still join later with zero touches.
    let mut registered = false;
    while !STOP.load(Ordering::SeqCst) {
        let p = probe();
        let payload = serde_json::json!({
            "worker_id": worker_id, "name": name, "probe": p,
            "runtime_status": "unassigned"
        });
        match post_assignment(&base, "/register", &payload) {
            Ok((200, a)) => {
                assignment = a;
                registered = true;
                log("registered");
                break;
            }
            Ok((s, _)) => log(&format!("register -> HTTP {}, retrying in 10s", s)),
            Err(e) => log(&format!("register failed ({}), retrying in 10s", e)),
        }
        sleep_interruptible(10);
    }

    let handle_assignment = |assignment: &Option<Assignment>,
                             rpc: &mut Option<RpcChild>| {
        let _ = apply_slice(&dir, assignment);
        match assignment {
            None => {
                if let Some(mut c) = rpc.take() {
                    c.kill();
                    log("assignment removed; rpc server stopped");
                }
            }
            Some(a) => {
                let need = rpc.as_ref().map(|c| c.key != a.key()).unwrap_or(true);
                if need {
                    if let Some(mut c) = rpc.take() {
                        c.kill();
                    }
                    match find_rpc_bin() {
                        Some(bin) => match spawn_rpc(&bin, &dir) {
                            Ok(child) => {
                                log(&format!(
                                    "rpc server started pid {} for {}",
                                    child.id(),
                                    a.key()
                                ));
                                *rpc = Some(RpcChild {
                                    child,
                                    key: a.key(),
                                });
                            }
                            Err(e) => log(&format!("rpc spawn failed: {}", e)),
                        },
                        None => log("assigned but ggml-rpc-server not found (rpc-missing)"),
                    }
                }
            }
        }
    };

    if registered {
        handle_assignment(&assignment, &mut rpc);
    }

    while registered && !STOP.load(Ordering::SeqCst) {
        sleep_interruptible(heartbeat_secs);
        if STOP.load(Ordering::SeqCst) {
            break;
        }
        // If the child died on its own, notice before reporting status.
        if let Some(c) = rpc.as_mut() {
            if let Ok(Some(status)) = c.child.try_wait() {
                log(&format!("rpc server exited: {}", status));
                rpc = None;
            }
        }
        let runtime_status = match (&assignment, &rpc) {
            (Some(_), Some(c)) => format!("rpc-running:{}", c.pid()),
            (Some(_), None) => "rpc-missing".to_string(),
            (None, _) => "unassigned".to_string(),
        };
        let p = probe();
        let payload = serde_json::json!({
            "worker_id": worker_id, "probe": p, "runtime_status": runtime_status
        });
        match post_assignment(&base, "/heartbeat", &payload) {
            Ok((200, a)) => {
                if a != assignment {
                    assignment = a;
                    handle_assignment(&assignment, &mut rpc);
                }
            }
            Ok((404, _)) => {
                log("heartbeat: unknown worker, re-registering");
                let p2 = probe();
                let payload2 = serde_json::json!({
                    "worker_id": worker_id, "name": name, "probe": p2,
                    "runtime_status": runtime_status
                });
                match post_assignment(&base, "/register", &payload2) {
                    Ok((200, a)) => {
                        assignment = a;
                        handle_assignment(&assignment, &mut rpc);
                        log("re-registered");
                    }
                    Ok((s, _)) => log(&format!("re-register -> HTTP {}", s)),
                    Err(e) => log(&format!("re-register failed: {}", e)),
                }
            }
            Ok((s, _)) => log(&format!("heartbeat -> HTTP {}", s)),
            Err(e) => log(&format!("heartbeat failed: {}", e)),
        }
    }

    if let Some(mut c) = rpc.take() {
        c.kill();
    }
    let _ = apply_slice(&dir, &None);
    if registered {
        let payload = serde_json::json!({"worker_id": worker_id});
        match http_post(&base, "/deregister", &payload.to_string()) {
            Ok(_) => log("deregistered"),
            Err(e) => log(&format!("deregister failed: {}", e)),
        }
    }
    log("exit");
    0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("--version") | Some("-V") => {
            println!("ply-agent {}", env!("CARGO_PKG_VERSION"));
        }
        Some("probe") => {
            let p = probe();
            println!(
                "{}",
                serde_json::to_string_pretty(&p).unwrap_or_default()
            );
        }
        Some("discover") => {
            println!("{}", resolve_server());
        }
        _ => std::process::exit(daemon()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meminfo_parsing() {
        let text = "MemTotal:       16384000 kB\nMemFree:         1000000 kB\nMemAvailable:    8192000 kB\n";
        let (total, avail) = parse_meminfo(text);
        assert_eq!(total, 15.63);
        assert_eq!(avail, 7.81);
    }

    #[test]
    fn offer_calculation() {
        assert_eq!(compute_offer(Some(10.0), 8.0), 9.0); // GPU: 90% of free VRAM
        assert_eq!(compute_offer(None, 10.0), 6.0); // RAM: 60% of available
    }

    #[test]
    fn discovery_tagged_peer_wins() {
        let sample = serde_json::json!({
            "Peer": {
                "key1": {"HostName": "ply-server-box", "TailscaleIPs": ["100.64.0.1"], "Tags": ["tag:other"]},
                "key2": {"HostName": "laptop", "TailscaleIPs": ["100.64.0.2"], "Tags": ["tag:ply-server"]}
            }
        });
        assert_eq!(
            server_from_tailscale_status(&sample).as_deref(),
            Some("http://100.64.0.2:7950")
        );
    }

    #[test]
    fn discovery_hostname_fallback() {
        let sample = serde_json::json!({
            "Peer": {
                "key1": {"HostName": "my-ply-host", "TailscaleIPs": ["100.64.0.9"]},
                "key2": {"HostName": "laptop", "TailscaleIPs": ["100.64.0.2"]}
            }
        });
        assert_eq!(
            server_from_tailscale_status(&sample).as_deref(),
            Some("http://100.64.0.9:7950")
        );
        let none = serde_json::json!({"Peer": {"k": {"HostName": "x", "TailscaleIPs": ["100.64.0.1"]}}});
        assert_eq!(server_from_tailscale_status(&none), None);
    }

    #[test]
    fn benchmark_positive() {
        assert!(benchmark_gflops() > 0.0);
    }

    #[test]
    fn slice_replacement_keeps_exactly_one() {
        let dir = std::env::temp_dir().join(format!("ply-agent-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let a1 = Assignment {
            tier_id: "llama-1b".into(),
            model: "m1".into(),
            source_url: "u1".into(),
            layer_start: 0,
            layer_end: 8,
            layers_total: 16,
            slice_gb: 0.4,
            is_first: true,
            is_last: false,
        };
        let a2 = Assignment {
            layer_start: 8,
            layer_end: 16,
            is_first: false,
            is_last: true,
            ..a1.clone()
        };
        apply_slice(&dir, &Some(a1)).unwrap();
        apply_slice(&dir, &Some(a2.clone())).unwrap();
        let slice_dir = dir.join("slice");
        let files: Vec<_> = std::fs::read_dir(&slice_dir).unwrap().collect();
        assert_eq!(files.len(), 1);
        let content = std::fs::read_to_string(slice_dir.join("current.json")).unwrap();
        let back: Assignment = serde_json::from_str(&content).unwrap();
        assert_eq!(back, a2);
        apply_slice(&dir, &None).unwrap();
        assert!(!slice_dir.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
