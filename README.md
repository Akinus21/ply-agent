# Ply Agent

The machine half of **Ply**: an agent installed on any machine that runs one assigned block of a large language model's layers and processes its slice of every request routed to it.

The coordinating server is [Ply Orchestrate](https://github.com/Akinus21/ply-orchestrate); the full design note lives in that repo at `docs/concept.md`.

## What the agent does

1. **Registers** with Orchestrate and reports honest capability: VRAM/RAM, GPU and compute class, bandwidth, expected availability.
2. **Loads** the layer block Orchestrate assigns it for a given model (blocks are sized to capability, not split evenly).
3. **Processes** activations for its layers: receives a hidden-state vector from the previous stage, runs its layers, forwards the result to the next stage, for every token of every request routed through it.
4. **Holds** its share of the KV cache for in-flight sequences and answers health checks so Orchestrate can evict or reroute when it struggles.

## Design constraints

- Per-token traffic in and out is one hidden-state vector. Small. The agent's real costs are layer compute and memory bandwidth, not the network.
- Most pool machines will be behind home NAT. How the agent stays reachable (outbound-persistent connections, relay, or tunnel overlay) is an open question in the concept note.
- The agent must never promise layers it cannot hold. A block that swaps to disk destroys the pipeline's latency for everyone downstream.

## Status

**v0.1 built, Jan 1, 2027.** The agent probes, registers, heartbeats and
supervises the runtime end to end against ply-orchestrate (see
`docs/e2e-test-v01.md` in the ply-orchestrate repo). Rust, per house
convention.

What v0.1 does:

- **Probe** (on start and every heartbeat): CPU model/cores, RAM
  total/available, GPU via `nvidia-smi` when present, disk free, and a
  ~300 ms f32 matmul benchmark (GFLOP/s). The **offer** is 90% of free
  VRAM with a GPU, else 60% of available RAM.
- **Discovery, zero config:** `PLY_SERVER` env, else a tailnet peer
  tagged `tag:ply-server` (or with `ply` in its hostname) via
  `tailscale status --json`, else `127.0.0.1:7950`. If the server is
  not up yet, registration retries every 10 s forever.
- **Daemon:** heartbeat every 15 s (lease 45 s server-side); on
  heartbeat 404 (server restarted) it re-registers automatically.
  `ply-agent probe` prints the probe JSON; `ply-agent discover` prints
  the resolved server URL.
- **Assignment = its one slice.** When Orchestrate assigns a layer
  range, the agent records exactly that slice in
  `~/.local/share/ply-agent/slice/current.json` — one slice at a time,
  replaced (never accumulated) on change — and supervises a local
  `ggml-rpc-server` (llama.cpp pinned b13876) on port 50052. If the
  binary cannot be found it reports `rpc-missing` honestly.
- SIGTERM/SIGINT: stops the RPC child, deregisters, exits 0.

Install:

```bash
brew install akinus21/tap/ply-agent
brew services start ply-agent
```

Env: `PLY_SERVER`, `PLY_STATE_DIR`, `PLY_HEARTBEAT_SECS`, `PLY_NAME`,
`PLY_RPC_SERVER_BIN`, `PLY_RPC_PORT`, `PLY_TOKEN`, plus the
test/simulation overrides `PLY_OFFER_GB` and `PLY_BENCH_GFLOPS`.

Current limits: the runtime is llama.cpp RPC (tailnet/LAN only, no
auth); slice *download* by layer range is designed (assignments carry
model + source URL + range) but not yet implemented — v0.1 records the
slice and the RPC server loads weights through llama.cpp's own
mechanism. Release assets are Linux x86_64 + aarch64.
