#!/usr/bin/env node
// Minimal MCP stdio client for the Paperclip run-bridge.
// Usage: node pcbridge.mjs <toolName> <jsonArgs>
// Spawns the run-bridge bundle with the qwen-wrx3090 handle dir and performs
// one tools/call. The run handle is passed as a tool argument; credentials
// are read by the bridge and never enter this process's argv or output.
import { spawn } from "node:child_process";
import process from "node:process";

const BUNDLE = "/Volumes/NVM/Paperclip/master/packages/mcp-server/dist/run-bridge.bundle.mjs";
const HANDLE_DIR = "/Volumes/NVM/Paperclip/backends/opencode-qwen-wrx3090/server/paperclip-run-handles";

const [toolName, argsJson] = process.argv.slice(2);
if (!toolName || !argsJson) {
  console.error("usage: pcbridge.mjs <toolName> <jsonArgs>");
  process.exit(2);
}
let args;
try {
  args = JSON.parse(argsJson);
} catch (e) {
  console.error("invalid jsonArgs: " + e.message);
  process.exit(2);
}

const child = spawn(process.execPath, [BUNDLE], {
  env: { ...process.env, PAPERCLIP_BRIDGE_HANDLE_DIR: HANDLE_DIR },
  stdio: ["pipe", "pipe", "pipe"],
});

let stderr = "";
child.stderr.on("data", (d) => (stderr += d.toString()));

let buf = "";
const pending = new Map();
child.stdout.on("data", (d) => {
  buf += d.toString();
  let idx;
  while ((idx = buf.indexOf("\n")) >= 0) {
    const line = buf.slice(0, idx).trim();
    buf = buf.slice(idx + 1);
    if (!line) continue;
    let msg;
    try {
      msg = JSON.parse(line);
    } catch {
      continue;
    }
    if (msg.id !== undefined && pending.has(msg.id)) {
      pending.get(msg.id)(msg);
      pending.delete(msg.id);
    }
  }
});

let nextId = 1;
const send = (method, params) => {
  const id = nextId++;
  const p = new Promise((resolve) => pending.set(id, resolve));
  child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
  return p;
};
const notify = (method) => {
  child.stdin.write(JSON.stringify({ jsonrpc: "2.0", method, params: {} }) + "\n");
};

const timer = setTimeout(() => {
  console.error("pcbridge timeout; stderr: " + stderr.slice(0, 2000));
  child.kill();
  process.exit(3);
}, 60000);

try {
  const init = await send("initialize", {
    protocolVersion: "2024-11-05",
    capabilities: {},
    clientInfo: { name: "pcbridge-cli", version: "1.0.0" },
  });
  if (init.error) throw new Error("initialize failed: " + JSON.stringify(init.error));
  notify("notifications/initialized");
  const res = await send("tools/call", { name: toolName, arguments: args });
  clearTimeout(timer);
  if (res.error) {
    console.error("MCP error: " + JSON.stringify(res.error));
    process.exit(4);
  }
  const content = res.result?.content ?? [];
  for (const c of content) {
    if (c.type === "text") process.stdout.write(c.text + "\n");
  }
  if (res.result?.isError) process.exit(5);
  child.kill();
  process.exit(0);
} catch (e) {
  clearTimeout(timer);
  console.error("pcbridge failure: " + e.message + (stderr ? "\nstderr: " + stderr.slice(0, 2000) : ""));
  child.kill();
  process.exit(6);
}
