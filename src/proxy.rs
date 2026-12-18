//! A small local HTTP proxy that sits between your apps and Ollama.
//!
//! Ollama has no API for "what requests are other programs making and how
//! fast are they", so the dashboard offers its own port. Point an app at
//! it instead of at Ollama and every request passes straight through,
//! byte for byte, while a copy of the response is read for timings and
//! token counts.
//!
//! It only listens on 127.0.0.1 and only forwards to the configured Ollama
//! address. Each connection carries one request (`Connection: close`),
//! which keeps the HTTP handling simple and correct.

use std::io::{self, ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::metrics::{model_from_request, RequestRecord, Sniffer, Source};

const MAX_HEAD: usize = 64 * 1024;
/// Request bodies up to this size are kept to read the model name from.
const MAX_BODY_SNIFF: usize = 256 * 1024;
const PROGRESS_INTERVAL: Duration = Duration::from_millis(250);

#[derive(Debug, Clone)]
pub enum ProxyEvent {
    Started { id: u64, endpoint: String, model: Option<String> },
    /// Sent a few times a second while a response streams.
    Progress { id: u64, chunks: u64, live_tokens_per_sec: Option<f64> },
    Finished { id: u64, record: RequestRecord },
}

/// Handle to the running proxy. Dropping it stops accepting connections.
pub struct Proxy {
    pub addr: SocketAddr,
    stop: Arc<AtomicBool>,
}

impl Drop for Proxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        // Unblock the accept() call so the thread can see the flag.
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(200));
    }
}

/// Endpoints that run a model. Everything else is forwarded unrecorded.
fn is_recorded(method: &str, path: &str) -> bool {
    let path = path.split('?').next().unwrap_or(path);
    method == "POST"
        && matches!(
            path,
            "/api/chat"
                | "/api/generate"
                | "/api/embed"
                | "/api/embeddings"
                | "/v1/chat/completions"
                | "/v1/completions"
                | "/v1/responses"
                | "/v1/messages"
                | "/v1/embeddings"
        )
}

/// Starts the proxy on `listen`, forwarding to `upstream` ("host:port").
/// `wake` is called after each event so the UI can repaint.
pub fn spawn(
    listen: SocketAddr,
    upstream: String,
    events: Sender<ProxyEvent>,
    wake: Arc<dyn Fn() + Send + Sync>,
) -> io::Result<Proxy> {
    let listener = TcpListener::bind(listen)?;
    let addr = listener.local_addr()?;
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = stop.clone();
    let next_id = Arc::new(AtomicU64::new(1));

    thread::spawn(move || {
        for connection in listener.incoming() {
            if stop_flag.load(Ordering::Relaxed) {
                break;
            }
            let Ok(client) = connection else { continue };
            let upstream = upstream.clone();
            let events = events.clone();
            let wake = wake.clone();
            let next_id = next_id.clone();
            thread::spawn(move || {
                let _ = handle(client, &upstream, &events, wake.as_ref(), &next_id);
            });
        }
    });
    Ok(Proxy { addr, stop })
}

struct RequestHead {
    method: String,
    path: String,
    /// Header lines as received, without the request line.
    headers: Vec<(String, String)>,
}

impl RequestHead {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }
}

fn find_head_end(buffer: &[u8]) -> Option<usize> {
    buffer.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4)
}

fn parse_request_head(head: &[u8]) -> Option<RequestHead> {
    let text = std::str::from_utf8(head).ok()?;
    let mut lines = text.split("\r\n");
    let mut request_line = lines.next()?.split(' ');
    let method = request_line.next()?.to_string();
    let path = request_line.next()?.to_string();
    request_line.next()?.strip_prefix("HTTP/1.")?;
    let headers = lines
        .filter(|line| !line.is_empty())
        .filter_map(|line| line.split_once(':'))
        .map(|(key, value)| (key.trim().to_string(), value.trim().to_string()))
        .collect();
    Some(RequestHead { method, path, headers })
}

fn handle(
    mut client: TcpStream,
    upstream: &str,
    events: &Sender<ProxyEvent>,
    wake: &(dyn Fn() + Send + Sync),
    next_id: &AtomicU64,
) -> io::Result<()> {
    client.set_nodelay(true)?;
    client.set_read_timeout(Some(Duration::from_secs(30)))?;

    // --- Read the request head -------------------------------------------
    let mut buffer = Vec::with_capacity(8192);
    let mut chunk = [0u8; 16 * 1024];
    let head_end = loop {
        if let Some(end) = find_head_end(&buffer) {
            break end;
        }
        if buffer.len() > MAX_HEAD {
            return respond_error(&mut client, 431, "request headers too large");
        }
        let n = client.read(&mut chunk)?;
        if n == 0 {
            return Ok(()); // connection opened and closed without a request
        }
        buffer.extend_from_slice(&chunk[..n]);
    };
    let Some(head) = parse_request_head(&buffer[..head_end]) else {
        return respond_error(&mut client, 400, "could not parse request");
    };
    let mut body_start: Vec<u8> = buffer[head_end..].to_vec();

    let content_length: Option<usize> =
        head.header("content-length").and_then(|v| v.parse().ok());
    let chunked_request = head
        .header("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    if head.header("expect").is_some_and(|v| v.eq_ignore_ascii_case("100-continue")) {
        client.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }

    let recorded = is_recorded(&head.method, &head.path);
    let started = Instant::now();
    let started_unix_ms = chrono::Utc::now().timestamp_millis();
    let endpoint = head.path.split('?').next().unwrap_or(&head.path).to_string();

    // --- Connect to Ollama -----------------------------------------------
    let connect = || -> io::Result<TcpStream> {
        let addr = upstream
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| io::Error::new(ErrorKind::NotFound, "no address for Ollama host"))?;
        TcpStream::connect_timeout(&addr, Duration::from_secs(5))
    };
    let mut server = match connect() {
        Ok(server) => server,
        Err(error) => {
            let message = format!("could not reach Ollama at {upstream}: {error}");
            if recorded {
                let id = next_id.fetch_add(1, Ordering::Relaxed);
                let record = Sniffer::new(started).finish(
                    started_unix_ms,
                    Source::Proxy,
                    &endpoint,
                    None,
                    0,
                    Some(message.clone()),
                    Instant::now(),
                );
                let _ = events.send(ProxyEvent::Finished { id, record });
                wake();
            }
            return respond_error(&mut client, 502, &message);
        }
    };
    server.set_nodelay(true)?;

    // --- Forward the request ----------------------------------------------
    let mut out = format!("{} {} HTTP/1.1\r\n", head.method, head.path).into_bytes();
    for (key, value) in &head.headers {
        let lower = key.to_ascii_lowercase();
        if matches!(lower.as_str(), "host" | "connection" | "proxy-connection" | "keep-alive" | "expect") {
            continue;
        }
        out.extend_from_slice(format!("{key}: {value}\r\n").as_bytes());
    }
    out.extend_from_slice(format!("Host: {upstream}\r\nConnection: close\r\n\r\n").as_bytes());
    server.write_all(&out)?;

    // Body: forward as it arrives, keeping the start to find the model name.
    let mut sniffed_body: Vec<u8> = Vec::new();
    let mut keep = |bytes: &[u8]| {
        let room = MAX_BODY_SNIFF.saturating_sub(sniffed_body.len());
        sniffed_body.extend_from_slice(&bytes[..bytes.len().min(room)]);
    };
    if chunked_request {
        let mut decoder = ChunkedDecoder::default();
        let mut decoded = Vec::new();
        loop {
            if !body_start.is_empty() {
                server.write_all(&body_start)?;
                decoder.feed(&body_start, &mut decoded);
                keep(&decoded);
                decoded.clear();
                body_start.clear();
            }
            if decoder.done {
                break;
            }
            let n = client.read(&mut chunk)?;
            if n == 0 {
                break;
            }
            body_start.extend_from_slice(&chunk[..n]);
        }
    } else if let Some(length) = content_length {
        body_start.truncate(length);
        let mut sent = body_start.len();
        server.write_all(&body_start)?;
        keep(&body_start);
        while sent < length {
            let n = client.read(&mut chunk[..(length - sent).min(16 * 1024)])?;
            if n == 0 {
                break;
            }
            server.write_all(&chunk[..n])?;
            keep(&chunk[..n]);
            sent += n;
        }
    }
    server.flush()?;

    let id = next_id.fetch_add(1, Ordering::Relaxed);
    let request_model = if recorded { model_from_request(&sniffed_body) } else { None };
    if recorded {
        let _ = events.send(ProxyEvent::Started {
            id,
            endpoint: endpoint.clone(),
            model: request_model.clone(),
        });
        wake();
    }

    // --- Relay the response, reading a copy --------------------------------
    // A short read timeout lets us notice a client that hung up while the
    // model is still thinking, so the generation gets cancelled.
    server.set_read_timeout(Some(Duration::from_millis(500)))?;
    client.set_nonblocking(false)?;
    let mut response = ResponseReader::new(Sniffer::new(started));
    let mut last_progress = Instant::now();
    let mut transport_error: Option<String> = None;

    loop {
        match server.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if let Err(error) = client.write_all(&chunk[..n]).and_then(|_| client.flush()) {
                    transport_error = Some(format!("client disconnected: {error}"));
                    break;
                }
                if recorded {
                    response.feed(&chunk[..n]);
                    if last_progress.elapsed() >= PROGRESS_INTERVAL {
                        last_progress = Instant::now();
                        let _ = events.send(ProxyEvent::Progress {
                            id,
                            chunks: response.sniffer.chunks,
                            live_tokens_per_sec: response.sniffer.live_rate(last_progress),
                        });
                        wake();
                    }
                }
            }
            Err(error) if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                if client_hung_up(&client) {
                    transport_error = Some("client disconnected".into());
                    break;
                }
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => {
                transport_error = Some(format!("connection to Ollama failed: {error}"));
                break;
            }
        }
    }
    let _ = server.shutdown(Shutdown::Both);
    let _ = client.shutdown(Shutdown::Both);

    if recorded {
        let status = response.status.unwrap_or(0);
        let record = response.sniffer.finish(
            started_unix_ms,
            Source::Proxy,
            &endpoint,
            request_model,
            status,
            transport_error,
            Instant::now(),
        );
        let _ = events.send(ProxyEvent::Finished { id, record });
        wake();
    }
    Ok(())
}

/// True if the client has closed its side of the connection.
fn client_hung_up(client: &TcpStream) -> bool {
    if client.set_nonblocking(true).is_err() {
        return true;
    }
    let mut probe = [0u8; 1];
    let gone = match client.peek(&mut probe) {
        Ok(0) => true,                                             // orderly close
        Ok(_) => false,                                            // unexpected extra data
        Err(error) if error.kind() == ErrorKind::WouldBlock => false, // still there
        Err(_) => true,
    };
    let _ = client.set_nonblocking(false);
    gone
}

fn respond_error(client: &mut TcpStream, status: u16, message: &str) -> io::Result<()> {
    let reason = match status {
        400 => "Bad Request",
        431 => "Request Header Fields Too Large",
        _ => "Bad Gateway",
    };
    let body = serde_json::json!({ "error": message }).to_string();
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    client.write_all(response.as_bytes())?;
    client.flush()
}

/// Splits a raw HTTP response into status + body and feeds the body
/// (de-chunked if needed) to a `Sniffer`.
struct ResponseReader {
    head: Vec<u8>,
    in_body: bool,
    status: Option<u16>,
    chunked: Option<ChunkedDecoder>,
    /// False for compressed bodies, which can't be read as text.
    readable: bool,
    sniffer: Sniffer,
    decoded: Vec<u8>,
}

impl ResponseReader {
    fn new(sniffer: Sniffer) -> Self {
        ResponseReader {
            head: Vec::new(),
            in_body: false,
            status: None,
            chunked: None,
            readable: true,
            sniffer,
            decoded: Vec::new(),
        }
    }

    fn feed(&mut self, bytes: &[u8]) {
        if self.in_body {
            return self.feed_body(bytes);
        }
        self.head.extend_from_slice(bytes);
        let Some(end) = find_head_end(&self.head) else {
            if self.head.len() > MAX_HEAD {
                self.in_body = true; // not HTTP we understand; stop buffering
                self.readable = false;
                self.head.clear();
            }
            return;
        };
        let head = String::from_utf8_lossy(&self.head[..end]).to_ascii_lowercase();
        let mut lines = head.split("\r\n");
        self.status = lines
            .next()
            .and_then(|status_line| status_line.split(' ').nth(1))
            .and_then(|code| code.parse().ok());
        for line in lines {
            if let Some((key, value)) = line.split_once(':') {
                match key.trim() {
                    "transfer-encoding" if value.contains("chunked") => {
                        self.chunked = Some(ChunkedDecoder::default());
                    }
                    "content-encoding" if value.trim() != "identity" => self.readable = false,
                    _ => {}
                }
            }
        }
        let rest = self.head.split_off(end);
        self.head.clear();
        if self.status == Some(100) {
            // Interim response: the real head follows.
            self.status = None;
            self.chunked = None;
            return self.feed(&rest);
        }
        self.in_body = true;
        self.feed_body(&rest);
    }

    fn feed_body(&mut self, bytes: &[u8]) {
        if !self.readable || bytes.is_empty() {
            return;
        }
        match &mut self.chunked {
            Some(decoder) => {
                self.decoded.clear();
                decoder.feed(bytes, &mut self.decoded);
                self.sniffer.feed(&self.decoded);
            }
            None => self.sniffer.feed(bytes),
        }
    }
}

/// Incremental decoder for HTTP chunked transfer encoding.
#[derive(Debug, Default)]
pub struct ChunkedDecoder {
    state: ChunkState,
    size_line: Vec<u8>,
    pub done: bool,
}

#[derive(Debug, Default)]
enum ChunkState {
    /// Reading the "1a3f\r\n" line that says how long the next chunk is.
    #[default]
    Size,
    /// This many bytes of chunk data still to come.
    Data(usize),
    /// The "\r\n" after chunk data: this many bytes of it still to come.
    DataEnd(usize),
    /// After the zero-size chunk: optional trailers, ended by a blank line.
    Trailers,
}

impl ChunkedDecoder {
    /// Consumes raw bytes and appends the decoded payload to `out`.
    pub fn feed(&mut self, mut input: &[u8], out: &mut Vec<u8>) {
        while !input.is_empty() && !self.done {
            match self.state {
                ChunkState::Size => {
                    let Some(newline) = input.iter().position(|&b| b == b'\n') else {
                        self.size_line.extend_from_slice(input);
                        return;
                    };
                    self.size_line.extend_from_slice(&input[..newline]);
                    input = &input[newline + 1..];
                    let line = String::from_utf8_lossy(&self.size_line);
                    // "size;extension" -> size, in hex
                    let hex = line.trim().split(';').next().unwrap_or("").trim();
                    let size = usize::from_str_radix(hex, 16).unwrap_or(0);
                    self.size_line.clear();
                    self.state = if size == 0 { ChunkState::Trailers } else { ChunkState::Data(size) };
                }
                ChunkState::Data(remaining) => {
                    let take = remaining.min(input.len());
                    out.extend_from_slice(&input[..take]);
                    input = &input[take..];
                    self.state = if take == remaining {
                        ChunkState::DataEnd(2)
                    } else {
                        ChunkState::Data(remaining - take)
                    };
                }
                ChunkState::DataEnd(remaining) => {
                    let take = remaining.min(input.len());
                    input = &input[take..];
                    self.state = if take == remaining {
                        ChunkState::Size
                    } else {
                        ChunkState::DataEnd(remaining - take)
                    };
                }
                ChunkState::Trailers => {
                    let Some(newline) = input.iter().position(|&b| b == b'\n') else {
                        self.size_line.extend_from_slice(input);
                        return;
                    };
                    self.size_line.extend_from_slice(&input[..newline]);
                    input = &input[newline + 1..];
                    let blank = self.size_line.iter().all(|&b| b == b'\r');
                    self.size_line.clear();
                    if blank {
                        self.done = true;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn chunked(parts: &[&str]) -> Vec<u8> {
        let mut out = Vec::new();
        for part in parts {
            out.extend_from_slice(format!("{:x}\r\n{part}\r\n", part.len()).as_bytes());
        }
        out.extend_from_slice(b"0\r\n\r\n");
        out
    }

    #[test]
    fn decodes_chunked_bodies_however_they_are_split() {
        let encoded = chunked(&["hello ", "world\n", "{\"a\":1}\n"]);
        for piece in [1, 2, 3, 5, 7, 1000] {
            let mut decoder = ChunkedDecoder::default();
            let mut out = Vec::new();
            for part in encoded.chunks(piece) {
                decoder.feed(part, &mut out);
            }
            assert_eq!(String::from_utf8(out).unwrap(), "hello world\n{\"a\":1}\n", "piece {piece}");
            assert!(decoder.done);
        }
        // Chunk extensions and trailers are skipped.
        let mut decoder = ChunkedDecoder::default();
        let mut out = Vec::new();
        decoder.feed(b"3;name=value\r\nabc\r\n0\r\nX-Trailer: 1\r\n\r\nIGNORED", &mut out);
        assert_eq!(out, b"abc");
        assert!(decoder.done);
    }

    #[test]
    fn parses_request_heads() {
        let head = parse_request_head(b"POST /api/chat?x=1 HTTP/1.1\r\nHost: localhost:11435\r\nContent-Length: 12\r\ncontent-type: application/json\r\n\r\n").unwrap();
        assert_eq!((head.method.as_str(), head.path.as_str()), ("POST", "/api/chat?x=1"));
        assert_eq!(head.header("content-length"), Some("12"));
        assert_eq!(head.header("Content-Type"), Some("application/json"));
        assert!(parse_request_head(b"garbage\r\n\r\n").is_none());
        assert!(parse_request_head(b"GET / SPDY/3\r\n\r\n").is_none());

        assert!(is_recorded("POST", "/api/chat"));
        assert!(is_recorded("POST", "/v1/chat/completions?beta=true"));
        assert!(is_recorded("POST", "/v1/messages"));
        assert!(!is_recorded("GET", "/api/tags"));
        assert!(!is_recorded("POST", "/api/pull"));
        assert!(!is_recorded("GET", "/api/chat"));
    }

    /// A stand-in for Ollama: answers each connection with `response`, sent
    /// in `pieces` with a short pause between them, and reports the request
    /// bytes it received.
    fn fake_ollama(response: Vec<u8>, pieces: usize) -> (String, mpsc::Receiver<Vec<u8>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut request = Vec::new();
                let mut buf = [0u8; 4096];
                // Read the head, then as much body as Content-Length says.
                loop {
                    let n = stream.read(&mut buf).unwrap();
                    request.extend_from_slice(&buf[..n]);
                    if let Some(end) = find_head_end(&request) {
                        let head = parse_request_head(&request[..end]).unwrap();
                        let length: usize =
                            head.header("content-length").and_then(|v| v.parse().ok()).unwrap_or(0);
                        let complete = if head.header("transfer-encoding").is_some() {
                            request.ends_with(b"0\r\n\r\n")
                        } else {
                            request.len() >= end + length
                        };
                        if complete || n == 0 {
                            break;
                        }
                    }
                    if n == 0 {
                        break;
                    }
                }
                let _ = tx.send(request);
                let size = response.len().div_ceil(pieces.max(1)).max(1);
                for part in response.chunks(size) {
                    stream.write_all(part).unwrap();
                    stream.flush().unwrap();
                    thread::sleep(Duration::from_millis(15));
                }
            }
        });
        (addr, rx)
    }

    fn start_proxy(upstream: String) -> (Proxy, mpsc::Receiver<ProxyEvent>) {
        let (tx, rx) = mpsc::channel();
        let proxy = spawn("127.0.0.1:0".parse().unwrap(), upstream, tx, Arc::new(|| {})).unwrap();
        (proxy, rx)
    }

    fn send(proxy: &Proxy, request: &[u8]) -> Vec<u8> {
        let mut client = TcpStream::connect(proxy.addr).unwrap();
        client.write_all(request).unwrap();
        let mut response = Vec::new();
        client.read_to_end(&mut response).unwrap();
        response
    }

    fn finished(events: &mpsc::Receiver<ProxyEvent>) -> RequestRecord {
        loop {
            match events.recv_timeout(Duration::from_secs(5)).expect("no Finished event") {
                ProxyEvent::Finished { record, .. } => return record,
                _ => continue,
            }
        }
    }

    #[test]
    fn relays_a_streamed_chat_untouched_and_records_it() {
        let lines = [
            "{\"model\":\"qwen3.8:27b\",\"message\":{\"role\":\"assistant\",\"content\":\"Hello\"},\"done\":false}\n",
            "{\"model\":\"qwen3.8:27b\",\"message\":{\"role\":\"assistant\",\"content\":\" there\"},\"done\":false}\n",
            "{\"model\":\"qwen3.8:27b\",\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"done_reason\":\"stop\",\"total_duration\":437590084,\"load_duration\":969334,\"prompt_eval_count\":18,\"prompt_eval_duration\":188405917,\"eval_count\":40,\"eval_duration\":1000000000}\n",
        ];
        let mut upstream_response =
            b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n".to_vec();
        upstream_response.extend(chunked(&lines));
        let (upstream, requests) = fake_ollama(upstream_response.clone(), 9);
        let (proxy, events) = start_proxy(upstream.clone());

        let body = r#"{"model":"qwen3.8:27b","messages":[{"role":"user","content":"hi"}]}"#;
        let request = format!(
            "POST /api/chat HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nConnection: keep-alive\r\nContent-Length: {}\r\n\r\n{body}",
            proxy.addr,
            body.len()
        );
        let response = send(&proxy, request.as_bytes());

        // The client gets exactly what Ollama sent.
        assert_eq!(response, upstream_response);

        // Ollama got the same request, with Host and Connection rewritten.
        let forwarded = String::from_utf8(requests.recv_timeout(Duration::from_secs(5)).unwrap()).unwrap();
        assert!(forwarded.starts_with("POST /api/chat HTTP/1.1\r\n"));
        assert!(forwarded.contains(&format!("Host: {upstream}\r\n")));
        assert!(forwarded.contains("Connection: close\r\n"));
        assert!(!forwarded.contains("keep-alive"));
        assert!(forwarded.ends_with(body));

        match events.recv_timeout(Duration::from_secs(5)).unwrap() {
            ProxyEvent::Started { endpoint, model, .. } => {
                assert_eq!(endpoint, "/api/chat");
                assert_eq!(model.as_deref(), Some("qwen3.8:27b"));
            }
            other => panic!("expected Started, got {other:?}"),
        }
        let record = finished(&events);
        assert_eq!(record.status, 200);
        assert_eq!(record.model, "qwen3.8:27b");
        assert!(record.ok() && record.streamed && record.exact);
        assert_eq!(record.output_tokens, Some(40));
        assert_eq!(record.tokens_per_sec, Some(40.0));
        assert_eq!(record.prompt_tokens, Some(18));
        assert!(record.ttft_ms.is_some());
        assert_eq!(record.source, Source::Proxy);
    }

    #[test]
    fn records_non_streamed_and_error_responses() {
        let body = r#"{"model":"m","response":"Hi","done":true,"prompt_eval_count":5,"eval_count":7,"eval_duration":350000000}"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let (upstream, _requests) = fake_ollama(response.clone().into_bytes(), 3);
        let (proxy, events) = start_proxy(upstream);
        let request = "POST /api/generate HTTP/1.1\r\nContent-Length: 27\r\n\r\n{\"model\":\"m\",\"prompt\":\"hi\"}";
        assert_eq!(send(&proxy, request.as_bytes()), response.as_bytes());
        let record = finished(&events);
        assert!(!record.streamed);
        assert_eq!(record.output_tokens, Some(7));
        assert_eq!(record.tokens_per_sec, Some(20.0));

        let error = "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: 34\r\n\r\n{\"error\":\"model 'x' not found\"}   ";
        let (upstream, _requests) = fake_ollama(error.as_bytes().to_vec(), 1);
        let (proxy, events) = start_proxy(upstream);
        let request = "POST /api/chat HTTP/1.1\r\nContent-Length: 13\r\n\r\n{\"model\":\"x\"}";
        send(&proxy, request.as_bytes());
        let record = finished(&events);
        assert_eq!(record.status, 404);
        assert_eq!(record.error.as_deref(), Some("model 'x' not found"));
        assert!(!record.ok());
    }

    #[test]
    fn forwards_other_endpoints_without_recording() {
        let response = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 13\r\n\r\n{\"models\":[]}";
        let (upstream, _requests) = fake_ollama(response.as_bytes().to_vec(), 1);
        let (proxy, events) = start_proxy(upstream);
        let got = send(&proxy, b"GET /api/tags HTTP/1.1\r\nHost: x\r\n\r\n");
        assert_eq!(got, response.as_bytes());
        assert!(events.recv_timeout(Duration::from_millis(300)).is_err());
    }

    #[test]
    fn forwards_chunked_request_bodies() {
        let response = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}";
        let (upstream, requests) = fake_ollama(response.as_bytes().to_vec(), 1);
        let (proxy, events) = start_proxy(upstream);
        let mut request = b"POST /api/chat HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
        request.extend(chunked(&["{\"model\":\"chunky\",", "\"messages\":[]}"]));
        send(&proxy, &request);
        let forwarded = requests.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(forwarded.ends_with(&chunked(&["{\"model\":\"chunky\",", "\"messages\":[]}"])));
        assert_eq!(finished(&events).model, "chunky");
    }

    #[test]
    fn answers_502_and_records_when_ollama_is_down() {
        // Bind then drop to get a port nothing is listening on.
        let dead = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
        let (proxy, events) = start_proxy(dead);
        let response = String::from_utf8(send(&proxy, b"POST /api/chat HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}")).unwrap();
        assert!(response.starts_with("HTTP/1.1 502 Bad Gateway\r\n"));
        assert!(response.contains("could not reach Ollama"));
        let record = finished(&events);
        assert_eq!(record.status, 0);
        assert!(!record.ok());
    }

    #[test]
    fn rejects_requests_it_cannot_parse() {
        let (proxy, _events) = start_proxy("127.0.0.1:1".into());
        let response = String::from_utf8(send(&proxy, b"NONSENSE\r\n\r\n")).unwrap();
        assert!(response.starts_with("HTTP/1.1 400 Bad Request\r\n"));
    }
}
