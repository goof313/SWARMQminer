//! Tiny blocking JSON-RPC client over HTTP.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

/// Largest reply and header section we will read from a node.
const MAX_BODY: usize = 4 * 1024 * 1024;
const MAX_HEADER_LINES: usize = 64;

pub struct RpcClient {
    pub addr: String,
}

impl RpcClient {
    pub fn new(addr: &str) -> Self {
        RpcClient { addr: addr.to_string() }
    }

    pub fn call(&self, method: &str, params: Value) -> Result<Value, String> {
        let body = json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params }).to_string();
        let sock = {
            use std::net::ToSocketAddrs;
            self.addr.to_socket_addrs().map_err(|e| format!("resolve {}: {}", self.addr, e))?
                .next().ok_or_else(|| format!("resolve {}: no address", self.addr))?
        };
        let mut s = TcpStream::connect_timeout(&sock, Duration::from_secs(10))
            .map_err(|e| format!("connect {}: {}", self.addr, e))?;
        s.set_read_timeout(Some(Duration::from_secs(30))).ok();
        s.set_write_timeout(Some(Duration::from_secs(30))).ok();
        let req = format!(
            "POST / HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.addr,
            body.len(),
            body
        );
        s.write_all(req.as_bytes()).map_err(|e| e.to_string())?;

        let mut reader = BufReader::new(s.take(MAX_BODY as u64 + 65536));
        let mut line = String::new();
        reader.read_line(&mut line).map_err(|e| e.to_string())?;
        let mut content_length = 0usize;
        let mut header_lines = 0usize;
        loop {
            header_lines += 1;
            if header_lines > MAX_HEADER_LINES { return Err("too many header lines".into()); }
            let mut h = String::new();
            if reader.read_line(&mut h).map_err(|e| e.to_string())? == 0 {
                break;
            }
            let t = h.trim();
            if t.is_empty() {
                break;
            }
            let lower = t.to_lowercase();
            if let Some(v) = lower.strip_prefix("content-length:") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
        if content_length > MAX_BODY { return Err("reply too large".into()); }
        let mut buf = Vec::new();
        if content_length > 0 {
            buf.resize(content_length, 0);
            reader.read_exact(&mut buf).map_err(|e| e.to_string())?;
        } else {
            reader.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        }
        let v: Value = serde_json::from_slice(&buf).map_err(|e| format!("bad json: {}", e))?;
        if let Some(err) = v.get("error") {
            if !err.is_null() {
                return Err(err.get("message").and_then(|m| m.as_str()).unwrap_or("rpc error").to_string());
            }
        }
        v.get("result").cloned().ok_or_else(|| "no result".to_string())
    }
}
