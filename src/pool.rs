//! Pool client: speaks the newline-delimited JSON protocol swarmqpool serves.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The longest line we will accept from a pool. Real messages are well under 1 KiB; a pool
/// (or anyone sitting between us and it) sending an endless line must not eat our memory.
const MAX_LINE: u64 = 16 * 1024;

pub struct PoolJob {
    pub job_id: u64,
    pub height: u64,
    pub seed: [u8; 32],
    pub share_target: [u8; 32],
}

pub struct PoolConn {
    out: Mutex<TcpStream>,
}

fn parse_hex32(s: &str) -> Option<[u8; 32]> {
    let v = hex::decode(s).ok()?;
    if v.len() != 32 { return None; }
    let mut o = [0u8; 32];
    o.copy_from_slice(&v);
    Some(o)
}

impl PoolConn {
    /// Connect, authorize, and keep reading jobs. `on_job` fires for each new job.
    pub fn connect(
        addr: &str,
        address: &str,
        on_job: impl Fn(PoolJob) + Send + 'static,
        on_result: impl Fn(bool, bool, String) + Send + 'static,
    ) -> std::io::Result<Arc<PoolConn>> {
        let sock = addr.to_socket_addrs()?.next()
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::Other, "pool address did not resolve"))?;
        let stream = TcpStream::connect_timeout(&sock, Duration::from_secs(15))?;
        stream.set_write_timeout(Some(Duration::from_secs(15))).ok();
        stream.set_nodelay(true).ok();
        let reader_stream = stream.try_clone()?;
        let conn = Arc::new(PoolConn { out: Mutex::new(stream) });

        conn.send(&json!({ "method": "authorize", "address": address }))?;

        std::thread::spawn(move || {
            let mut reader = BufReader::new(reader_stream);
            loop {
                // Read one line, never more than MAX_LINE bytes of it.
                let mut buf = Vec::new();
                match Read::by_ref(&mut reader).take(MAX_LINE).read_until(b'\n', &mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
                if buf.last() != Some(&b'\n') {
                    eprintln!("[pool]  dropped: the pool sent a line longer than {} bytes", MAX_LINE);
                    break;
                }
                let Ok(line) = String::from_utf8(buf) else { continue };
                let Ok(v) = serde_json::from_str::<Value>(&line) else { continue };
                match v.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                    "job" => {
                        let (Some(job_id), Some(height)) = (
                            v.get("job_id").and_then(|x| x.as_u64()),
                            v.get("height").and_then(|x| x.as_u64()),
                        ) else { continue };
                        let Some(seed) = v.get("seed").and_then(|x| x.as_str()).and_then(parse_hex32) else { continue };
                        let Some(share_target) = v.get("share_target").and_then(|x| x.as_str()).and_then(parse_hex32) else { continue };
                        on_job(PoolJob { job_id, height, seed, share_target });
                    }
                    "result" => {
                        let accepted = v.get("accepted").and_then(|x| x.as_bool()).unwrap_or(false);
                        let block = v.get("block").and_then(|x| x.as_bool()).unwrap_or(false);
                        let reason = v.get("reason").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        on_result(accepted, block, reason);
                    }
                    "authorized" => {
                        if v.get("ok").and_then(|x| x.as_bool()) == Some(false) {
                            eprintln!("[pool]  rejected: {}",
                                v.get("reason").and_then(|x| x.as_str()).unwrap_or("unknown"));
                        }
                    }
                    _ => {}
                }
            }
            eprintln!("[pool]  connection closed");
        });

        Ok(conn)
    }

    pub fn send(&self, v: &Value) -> std::io::Result<()> {
        let mut s = self.out.lock().unwrap_or_else(|e| e.into_inner());
        let mut line = v.to_string();
        line.push('\n');
        s.write_all(line.as_bytes())?;
        s.flush()
    }

    /// Submit a share. `payee` credits a different address than the authorized
    /// one, which is how the dev fee is paid without a second connection.
    pub fn submit(&self, job_id: u64, nonce: u64, solution: u64, traj_root: &[u8; 32], payee: Option<&str>) {
        let mut msg = json!({
            "method": "submit",
            "job_id": job_id,
            "nonce": nonce,
            "solution": solution,
            "traj_root": hex::encode(traj_root),
        });
        if let Some(p) = payee {
            msg["address"] = json!(p);
        }
        let _ = self.send(&msg);
    }
}
