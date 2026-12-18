//! Loopback-only Pure-Rust E2E bridge (`--e2e-port <PORT>`) for headless Playwright CLI verification.
//! Exposes a read/command mirror of the live Dioxus WebKitGTK DOM & backend on `127.0.0.1` only.

use crate::state::AppContext;
use dioxus::prelude::*;
use kural_backend::synthesize_voice_age_probe_pcm;
use kural_core::{
    AgeGroup, AppScreen, BackendCommand, CompactTabHint, Language, ModalKind, Scholar, SearchTab,
    SpeakTarget, Theme,
};
use serde_json::{Value as JsonValue, json};
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot};

const MAX_REQ_BYTES: usize = 64 * 1024;
const E2E_QUEUE_CAP: usize = 32;

enum E2eUiOp {
    RenderPage(oneshot::Sender<Result<String, String>>),
    GetState(oneshot::Sender<JsonValue>),
    DispatchCmd {
        payload: JsonValue,
        reply: oneshot::Sender<Result<JsonValue, String>>,
    },
    SimulateVoice {
        payload: JsonValue,
        reply: oneshot::Sender<Result<JsonValue, String>>,
    },
    Shutdown(oneshot::Sender<()>),
}

struct HttpResponse {
    status: &'static str,
    content_type: &'static str,
    body: Vec<u8>,
}

impl HttpResponse {
    fn text(status: &'static str, content_type: &'static str, text: String) -> Self {
        Self {
            status,
            content_type,
            body: text.into_bytes(),
        }
    }

    fn json(status: &'static str, val: &JsonValue) -> Self {
        Self::text(
            status,
            "application/json; charset=utf-8",
            serde_json::to_string(val).unwrap_or_else(|_| "{}".to_string()),
        )
    }

    fn bytes(status: &'static str, content_type: &'static str, body: Vec<u8>) -> Self {
        Self {
            status,
            content_type,
            body,
        }
    }
}

/// Spawn the loopback-only E2E inspection server inside the active Dioxus runtime context.
pub(crate) fn spawn_e2e_server(port: u16, ctx: AppContext) {
    let (ui_tx, mut ui_rx) = mpsc::channel::<E2eUiOp>(E2E_QUEUE_CAP);

    spawn(async move {
        while let Some(op) = ui_rx.recv().await {
            match op {
                E2eUiOp::RenderPage(reply) => {
                    let res = capture_live_html(&ctx).await;
                    let _ = reply.send(res);
                }
                E2eUiOp::GetState(reply) => {
                    let _ = reply.send(build_state_json(&ctx));
                }
                E2eUiOp::DispatchCmd { payload, reply } => {
                    let res = execute_cmd(&ctx, &payload).await;
                    let _ = reply.send(res);
                }
                E2eUiOp::SimulateVoice { payload, reply } => {
                    let res = execute_voice_sim(&ctx, &payload).await;
                    let _ = reply.send(res);
                }
                E2eUiOp::Shutdown(reply) => {
                    let _ = reply.send(());
                    let backend = ctx.backend.peek().clone();
                    let _ = std::thread::spawn(move || backend.shutdown_ref()).join();
                    std::process::exit(0);
                }
            }
        }
    });

    tokio::spawn(async move {
        let addr = format!("127.0.0.1:{port}");
        let listener = match TcpListener::bind(&addr).await {
            Ok(l) => l,
            Err(err) => {
                eprintln!("[e2e_bridge] failed to bind {addr}: {err}");
                return;
            }
        };
        loop {
            match listener.accept().await {
                Ok((stream, _peer)) => {
                    let tx = ui_tx.clone();
                    tokio::spawn(async move {
                        let _ = handle_connection(stream, tx).await;
                    });
                }
                Err(err) => {
                    eprintln!("[e2e_bridge] accept error: {err}");
                    break;
                }
            }
        }
    });
}

async fn handle_connection(
    mut stream: TcpStream,
    ui_tx: mpsc::Sender<E2eUiOp>,
) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0_u8; 2048];
    let mut header_end: Option<usize> = None;
    let mut content_len: usize = 0;

    loop {
        let n = stream.read(&mut tmp).await?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.len() > MAX_REQ_BYTES {
            return write_http(
                &mut stream,
                HttpResponse::text(
                    "413 Payload Too Large",
                    "text/plain",
                    "too large".to_string(),
                ),
            )
            .await;
        }
        if header_end.is_none()
            && let Some(pos) = find_double_crlf(&buf)
        {
            header_end = Some(pos);
            let hdr_str = String::from_utf8_lossy(&buf[..pos]);
            for line in hdr_str.lines().skip(1) {
                if let Some((k, v)) = line.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    content_len = v.trim().parse::<usize>().unwrap_or(0);
                }
            }
        }
        if let Some(h_end) = header_end
            && buf.len() >= h_end + 4 + content_len
        {
            break;
        }
    }

    let Some(h_end) = header_end else {
        return write_http(
            &mut stream,
            HttpResponse::text(
                "400 Bad Request",
                "text/plain",
                "malformed request".to_string(),
            ),
        )
        .await;
    };

    let head = String::from_utf8_lossy(&buf[..h_end]);
    let mut parts = head.lines().next().unwrap_or_default().split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let raw_target = parts.next().unwrap_or("/");
    let path = raw_target.split('?').next().unwrap_or("/");
    let body_slice = &buf[(h_end + 4)..(h_end + 4 + content_len).min(buf.len())];

    let resp = match (method, path) {
        ("GET", "/") => {
            let (tx, rx) = oneshot::channel();
            if ui_tx.send(E2eUiOp::RenderPage(tx)).await.is_ok() {
                match rx.await {
                    Ok(Ok(html)) => HttpResponse::text("200 OK", "text/html; charset=utf-8", html),
                    Ok(Err(e)) => HttpResponse::text("500 Internal Server Error", "text/plain", e),
                    Err(_) => HttpResponse::text(
                        "503 Service Unavailable",
                        "text/plain",
                        "ui channel closed".to_string(),
                    ),
                }
            } else {
                HttpResponse::text(
                    "503 Service Unavailable",
                    "text/plain",
                    "closing".to_string(),
                )
            }
        }
        ("GET", "/api/state") => {
            let (tx, rx) = oneshot::channel();
            if ui_tx.send(E2eUiOp::GetState(tx)).await.is_ok() {
                match rx.await {
                    Ok(state) => HttpResponse::json("200 OK", &state),
                    Err(_) => HttpResponse::text(
                        "503 Service Unavailable",
                        "text/plain",
                        "err".to_string(),
                    ),
                }
            } else {
                HttpResponse::text(
                    "503 Service Unavailable",
                    "text/plain",
                    "closing".to_string(),
                )
            }
        }
        ("POST", "/api/cmd") => {
            let payload: JsonValue = match serde_json::from_slice(body_slice) {
                Ok(v) => v,
                Err(e) => {
                    return write_http(
                        &mut stream,
                        HttpResponse::json("400 Bad Request", &json!({ "error": e.to_string() })),
                    )
                    .await;
                }
            };
            let (tx, rx) = oneshot::channel();
            if ui_tx
                .send(E2eUiOp::DispatchCmd { payload, reply: tx })
                .await
                .is_ok()
            {
                match rx.await {
                    Ok(Ok(state)) => HttpResponse::json("200 OK", &state),
                    Ok(Err(e)) => HttpResponse::json("400 Bad Request", &json!({ "error": e })),
                    Err(_) => HttpResponse::text(
                        "503 Service Unavailable",
                        "text/plain",
                        "err".to_string(),
                    ),
                }
            } else {
                HttpResponse::text(
                    "503 Service Unavailable",
                    "text/plain",
                    "closing".to_string(),
                )
            }
        }
        ("POST", "/api/voice-sim") => {
            let payload: JsonValue = match serde_json::from_slice(body_slice) {
                Ok(v) => v,
                Err(e) => {
                    return write_http(
                        &mut stream,
                        HttpResponse::json("400 Bad Request", &json!({ "error": e.to_string() })),
                    )
                    .await;
                }
            };
            let (tx, rx) = oneshot::channel();
            if ui_tx
                .send(E2eUiOp::SimulateVoice { payload, reply: tx })
                .await
                .is_ok()
            {
                match rx.await {
                    Ok(Ok(state)) => HttpResponse::json("200 OK", &state),
                    Ok(Err(e)) => HttpResponse::json("400 Bad Request", &json!({ "error": e })),
                    Err(_) => HttpResponse::text(
                        "503 Service Unavailable",
                        "text/plain",
                        "err".to_string(),
                    ),
                }
            } else {
                HttpResponse::text(
                    "503 Service Unavailable",
                    "text/plain",
                    "closing".to_string(),
                )
            }
        }
        ("POST", "/api/shutdown") => {
            let (tx, rx) = oneshot::channel();
            let _ = ui_tx.send(E2eUiOp::Shutdown(tx)).await;
            let _ = rx.await;
            HttpResponse::json("200 OK", &json!({ "shutting_down": true }))
        }
        ("GET", p) if p.starts_with("/kural/") => serve_static_asset(&p["/kural/".len()..]),
        _ => HttpResponse::text("404 Not Found", "text/plain", "not found".to_string()),
    };

    write_http(&mut stream, resp).await
}

async fn write_http(stream: &mut TcpStream, resp: HttpResponse) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        resp.status,
        resp.content_type,
        resp.body.len()
    );
    stream.write_all(header.as_bytes()).await?;
    stream.write_all(&resp.body).await?;
    stream.flush().await
}

fn find_double_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn resolve_assets_root() -> PathBuf {
    let manifest_assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets");
    if manifest_assets.is_dir() {
        return manifest_assets;
    }
    PathBuf::from("crates/kural-app/assets")
}

fn serve_static_asset(rel: &str) -> HttpResponse {
    let clean = rel.trim_start_matches('/');
    let rel_path = Path::new(clean);
    if clean.is_empty()
        || rel_path.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return HttpResponse::text("400 Bad Request", "text/plain", "invalid path".to_string());
    }

    let full = resolve_assets_root().join(rel_path);
    match std::fs::read(&full) {
        Ok(bytes) => {
            let mime = match full.extension().and_then(|s| s.to_str()) {
                Some("css") => "text/css; charset=utf-8",
                Some("woff2") => "font/woff2",
                Some("png") => "image/png",
                Some("svg") => "image/svg+xml",
                _ => "application/octet-stream",
            };
            HttpResponse::bytes("200 OK", mime, bytes)
        }
        Err(_) => HttpResponse::text("404 Not Found", "text/plain", "asset not found".to_string()),
    }
}

async fn capture_live_html(ctx: &AppContext) -> Result<String, String> {
    let snap = ctx.snapshot.peek().clone();
    let lang = match snap.prefs.lang {
        Language::Tamil => "ta",
        Language::English => "en",
    };
    let theme = match snap.prefs.theme {
        Theme::Dark => "dark",
        Theme::Light => "light",
    };

    let js = r#"return (() => {
        const mainEl = document.getElementById('main') || document.body;
        return JSON.stringify({
            html: mainEl ? mainEl.innerHTML : '',
            lang: document.documentElement.lang || '',
            theme: document.documentElement.getAttribute('data-theme') || '',
            title: document.title || ''
        });
    })();"#;

    let mut inner_html = String::new();
    let mut title = crate::APP_NAME.to_string();
    let mut eval_lang = lang.to_string();
    let mut eval_theme = theme.to_string();

    for _ in 0..3 {
        match dioxus::document::eval(js).join::<String>().await {
            Ok(raw) => {
                if let Ok(parsed) = serde_json::from_str::<JsonValue>(&raw) {
                    inner_html = parsed
                        .get("html")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_string();
                    if let Some(t) = parsed.get("title").and_then(|v| v.as_str())
                        && !t.trim().is_empty()
                    {
                        title = t.to_string();
                    }
                    if let Some(l) = parsed.get("lang").and_then(|v| v.as_str())
                        && !l.is_empty()
                    {
                        eval_lang = l.to_string();
                    }
                    if let Some(th) = parsed.get("theme").and_then(|v| v.as_str())
                        && !th.is_empty()
                    {
                        eval_theme = th.to_string();
                    }
                    break;
                }
            }
            Err(_) => {
                tokio::time::sleep(Duration::from_millis(60)).await;
            }
        }
    }

    const BRIDGE_SCRIPT: &str = r#"
             window.__kuralState = async () => (await fetch('/api/state')).json();
             window.__kuralCmd = async (payload) => {
               const r = await fetch('/api/cmd', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
               return r.json();
             };
             window.__kuralVoiceSim = async (payload) => {
               const r = await fetch('/api/voice-sim', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
               return r.json();
             };
    "#;

    let safe_title = title
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    Ok(format!(
        "<!DOCTYPE html>\n\
         <html lang=\"{eval_lang}\" data-theme=\"{eval_theme}\">\n\
         <head>\n\
           <meta charset=\"utf-8\">\n\
           <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
           <title>{safe_title}</title>\n\
           <link rel=\"stylesheet\" href=\"/kural/fonts.css\">\n\
           <link rel=\"stylesheet\" href=\"/kural/app.css\">\n\
         </head>\n\
         <body>\n\
           <div id=\"main\">{inner_html}</div>\n\
           <script>{BRIDGE_SCRIPT}</script>\n\
         </body>\n\
         </html>\n"
    ))
}

fn build_state_json(ctx: &AppContext) -> JsonValue {
    let snap = ctx.snapshot.peek().clone();
    let ai_answer = ctx.ai_answer.peek().as_ref().map(|a| {
        json!({
            "answer_ta": a.answer_ta,
            "answer_en": a.answer_en,
            "out_of_scope": a.out_of_scope,
            "cited_count": a.cited_kurals.len(),
            "latency_ms": a.latency_ms,
        })
    });
    let toast = ctx.toast.peek().as_ref().map(|t| {
        json!({
            "text_ta": t.text_ta,
            "text_en": t.text_en,
            "is_error": t.is_error,
        })
    });
    let search = ctx.search_outcome.peek().as_ref().map(|s| {
        json!({
            "query": s.query,
            "did_you_mean": s.did_you_mean,
            "hits_count": s.hits.len(),
        })
    });
    let kids_eval = ctx.kids_game_eval.peek().as_ref().map(|e| {
        json!({
            "kural_number": e.kural_number,
            "choice_idx": e.choice_idx,
            "correct": e.correct,
            "correct_idx": e.correct_idx,
        })
    });
    let youth_eval = ctx.youth_quiz_eval.peek().as_ref().map(|e| {
        json!({
            "kural_number": e.kural_number,
            "choice_idx": e.choice_idx,
            "correct": e.correct,
            "correct_idx": e.correct_idx,
        })
    });

    json!({
        "screen": format!("{:?}", snap.screen),
        "lang": match snap.prefs.lang {
            Language::Tamil => "ta",
            Language::English => "en",
        },
        "theme": match snap.prefs.theme {
            Theme::Dark => "dark",
            Theme::Light => "light",
        },
        "kural_number": snap.current_kural.kural.number,
        "line1_ta": snap.current_kural.kural.line1_ta,
        "line2_ta": snap.current_kural.kural.line2_ta,
        "translation_en": snap.current_kural.kural.translation_en,
        "modal": snap.modal.map(|m| format!("{m:?}")),
        "ai_stage": format!("{:?}", snap.ai_stage),
        "pending_ai_query": snap.pending_ai_query,
        "audio_state": format!("{:?}", snap.audio_state),
        "playback_status": format!("{:?}", snap.playback_status),
        "speech_speed": snap.prefs.speech_speed,
        "auto_speak_text": snap.auto_speak_text,
        "can_replay_tts": snap.can_replay_tts,
        "can_replay_voice_turn": snap.can_replay_voice_turn,
        "recent_voice_turns_count": snap.recent_voice_turns.len(),
        "effective_scholar": format!("{:?}", snap.effective_scholar),
        "requested_scholar": format!("{:?}", snap.requested_scholar),
        "toast": toast,
        "ai_answer": ai_answer,
        "search": search,
        "kids_eval": kids_eval,
        "youth_eval": youth_eval,
    })
}

async fn execute_cmd(ctx: &AppContext, payload: &JsonValue) -> Result<JsonValue, String> {
    let op = payload
        .get("op")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing 'op' field".to_string())?;

    match op {
        "navigate" => {
            let target = payload
                .get("screen")
                .and_then(|v| v.as_str())
                .unwrap_or("start")
                .to_ascii_lowercase();
            let screen = match target.as_str() {
                "start" => AppScreen::Start,
                "kids" => AppScreen::Kids,
                "youth" => AppScreen::Youth,
                "adult" => AppScreen::Adult,
                other => return Err(format!("unknown screen: {other}")),
            };
            ctx.dispatch(BackendCommand::Navigate(screen));
        }
        "select_age" => {
            let age = parse_age(
                payload
                    .get("age")
                    .and_then(|v| v.as_str())
                    .unwrap_or("youth"),
            )?;
            ctx.dispatch(BackendCommand::SelectAge(age));
        }
        "set_language" => {
            let lang = match payload.get("lang").and_then(|v| v.as_str()).unwrap_or("ta") {
                "ta" | "tamil" | "Tamil" => Language::Tamil,
                "en" | "english" | "English" => Language::English,
                other => return Err(format!("unknown lang: {other}")),
            };
            ctx.dispatch(BackendCommand::SetLanguage(lang));
        }
        "set_theme" => {
            let theme = match payload
                .get("theme")
                .and_then(|v| v.as_str())
                .unwrap_or("dark")
            {
                "dark" => Theme::Dark,
                "light" => Theme::Light,
                other => return Err(format!("unknown theme: {other}")),
            };
            ctx.dispatch(BackendCommand::SetTheme(theme));
        }
        "open_kural" => {
            let num = payload
                .get("number")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| "missing 'number'".to_string())?;
            let n = u16::try_from(num).map_err(|_| "kural out of range".to_string())?;
            ctx.dispatch(BackendCommand::OpenKural(n));
        }
        "next_kural" => ctx.dispatch(BackendCommand::NextKural),
        "prev_kural" => ctx.dispatch(BackendCommand::PrevKural),
        "open_modal" => {
            let kind = payload
                .get("modal")
                .and_then(|v| v.as_str())
                .unwrap_or("search");
            let seed_kural = payload
                .get("seed_kural")
                .and_then(|v| v.as_u64())
                .and_then(|n| u16::try_from(n).ok());
            let modal = match kind {
                "search" => ModalKind::Search {
                    initial_tab: SearchTab::Query,
                },
                "search_divisions" => ModalKind::Search {
                    initial_tab: SearchTab::Divisions,
                },
                "aichat" | "ai_chat" => ModalKind::AiChat { seed_kural },
                "kids_story" => ModalKind::KidsStory,
                "kids_word_game" => ModalKind::KidsWordGame,
                "youth_quiz" => ModalKind::YouthQuiz,
                "youth_deep_dive" => ModalKind::YouthDeepDive,
                other => return Err(format!("unknown modal: {other}")),
            };
            ctx.dispatch(BackendCommand::OpenModal(modal));
        }
        "close_modal" => ctx.dispatch(BackendCommand::CloseModal),
        "start_modal_voice" => ctx.dispatch(BackendCommand::StartModalVoiceCommand),
        "submit_search" => {
            let query = payload
                .get("query")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();
            let division_id = payload
                .get("division_id")
                .and_then(|v| v.as_u64())
                .and_then(|n| u8::try_from(n).ok());
            ctx.dispatch(BackendCommand::SubmitTextSearch { query, division_id });
            tokio::time::sleep(Duration::from_millis(240)).await;
        }
        "ask_ai" => {
            let query = payload
                .get("query")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();
            let seed_kural = payload
                .get("seed_kural")
                .and_then(|v| v.as_u64())
                .and_then(|n| u16::try_from(n).ok());
            let mut mut_ctx = *ctx;
            mut_ctx.ai_answer.set(None);
            mut_ctx.toast.set(None);
            ctx.dispatch(BackendCommand::AskAiQuestion { query, seed_kural });
            for _ in 0..50 {
                tokio::time::sleep(Duration::from_millis(50)).await;
                if ctx.ai_answer.peek().is_some() || ctx.toast.peek().is_some() {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(120)).await;
        }
        "speak_current_kural" => {
            ctx.dispatch(BackendCommand::SpeakCurrent(SpeakTarget::KuralAndMeaning));
            tokio::time::sleep(Duration::from_millis(150)).await;
        }
        "replay_last_tts" => {
            ctx.dispatch(BackendCommand::ReplayLastTts);
            tokio::time::sleep(Duration::from_millis(150)).await;
        }
        "stop_audio" => ctx.dispatch(BackendCommand::StopAudio),
        "set_auto_speak" => {
            let enabled = payload
                .get("enabled")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            ctx.dispatch(BackendCommand::SetAutoSpeakText(enabled));
        }
        "set_speech_speed" => {
            let speed = payload.get("speed").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            ctx.dispatch(BackendCommand::SetSpeechSpeed(speed));
        }
        "select_commentary" => {
            let raw = payload
                .get("scholar")
                .and_then(|v| v.as_str())
                .unwrap_or("mu_va");
            let scholar = Scholar::from_str(raw).map_err(|e| e.to_string())?;
            ctx.dispatch(BackendCommand::SelectCommentary(scholar));
        }
        "submit_kids_choice" => {
            let kural_number = payload
                .get("kural_number")
                .and_then(|v| v.as_u64())
                .unwrap_or_else(|| u64::from(ctx.snapshot.peek().current_kural.kural.number))
                as u16;
            let choice_idx = payload
                .get("choice_idx")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u8;
            ctx.dispatch(BackendCommand::SubmitKidsGameAnswer {
                kural_number,
                choice_idx,
            });
        }
        "submit_youth_quiz" => {
            let kural_number = payload
                .get("kural_number")
                .and_then(|v| v.as_u64())
                .unwrap_or_else(|| u64::from(ctx.snapshot.peek().current_kural.kural.number))
                as u16;
            let choice_idx = payload
                .get("choice_idx")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u8;
            ctx.dispatch(BackendCommand::SubmitYouthQuizAnswer {
                kural_number,
                choice_idx,
            });
        }
        "set_compact_tab" => {
            let tab = match payload
                .get("tab")
                .and_then(|v| v.as_str())
                .unwrap_or("verse")
            {
                "verse" => CompactTabHint::Verse,
                "analysis" => CompactTabHint::Analysis,
                "quiz" => CompactTabHint::Quiz,
                "commentary" => CompactTabHint::Commentary,
                "study" => CompactTabHint::Study,
                other => return Err(format!("unknown tab: {other}")),
            };
            let mut mut_ctx = *ctx;
            mut_ctx.pi_compact_tab.set(tab);
        }
        "dom_click" => {
            let selector = payload
                .get("selector")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing 'selector'".to_string())?;
            let sel_json = serde_json::to_string(selector).map_err(|e| e.to_string())?;
            let js = format!(
                "const el = document.querySelector({sel_json}); if (el) {{ el.click(); return 'clicked'; }} return 'missing';"
            );
            let _ = dioxus::document::eval(&js).join::<String>().await;
        }
        other => return Err(format!("unsupported op: {other}")),
    }

    tokio::time::sleep(Duration::from_millis(120)).await;
    Ok(build_state_json(ctx))
}

async fn execute_voice_sim(ctx: &AppContext, payload: &JsonValue) -> Result<JsonValue, String> {
    let age_str = payload
        .get("age_profile")
        .and_then(|v| v.as_str())
        .unwrap_or("adult");
    let age = parse_age(age_str)?;
    let primary_transcript = payload
        .get("primary_transcript")
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned);
    let secondary_transcript = payload
        .get("secondary_transcript")
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned);

    let pcm = synthesize_voice_age_probe_pcm(age);
    ctx.backend
        .peek()
        .simulate_start_voice(pcm, primary_transcript, secondary_transcript);

    for _ in 0..30 {
        tokio::time::sleep(Duration::from_millis(40)).await;
        if ctx.snapshot.peek().screen != AppScreen::Start {
            break;
        }
    }
    tokio::time::sleep(Duration::from_millis(120)).await;
    Ok(build_state_json(ctx))
}

fn parse_age(raw: &str) -> Result<AgeGroup, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "kids" | "kid" | "child" => Ok(AgeGroup::Kids),
        "youth" | "teen" | "teens" => Ok(AgeGroup::Youth),
        "adult" | "adults" => Ok(AgeGroup::Adult),
        other => Err(format!("unknown age_profile: {other}")),
    }
}
