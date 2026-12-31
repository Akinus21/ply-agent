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

Concept stage, Dec 31, 2026. Nothing here runs yet. Rust, per house convention.
