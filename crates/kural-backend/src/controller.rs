use crate::BackendError;
use crate::ai_worker::{AiWorkerHandle, SpeechCapabilities};
use crate::practice_diff::align_recitation;
use crate::practice_engine::{
    KuralSelectionParse, PracticeMediaCue, YesNoIntent, ask_another_prompt, ask_which_kural_prompt,
    build_feedback_speech_and_summary, clarify_prompt, listen_recitation_prompt,
    parse_kural_selection_and_recitation, parse_yes_no_intent_in_lang, select_feedback_cue,
};
use crate::speech_text::{build_speech_payload, govern_speech_payload, resolve_effective_scholar};
use chrono::{Days, Local};
use kural_ai::{
    AgeClassifier, AiError, GroundedKuralContext, GuardrailDecision, GuardrailStage,
    LlamaServerGuard, LlmRequest, LocalLlmClient, RagTraceSpan, RerankCorpusCache,
    SemanticExplainer, SherpaSileroVad, Stage2Reranker, StageLatencies, TraceSinkHandle,
    check_input, current_utc_rfc3339, detect_text_language, extract_reranker_features,
    extract_reranker_features_cached, next_trace_id, validate_grounded_context, validate_output,
};
use kural_audio::{
    AudioError, AudioHandle, CapturedAudio, EarconKind, FallbackCueKind, MAX_VOICE_TURNS, PcmChunk,
    VadBackend, compute_tts_cache_key, hash_tts_content, load_pcm16_wav_mono,
    load_practice_audio_clip, resolve_practice_assets_dir,
};
use kural_core::{
    AGE_MODE_OPENED_ADULT, AGE_MODE_OPENED_KIDS, AGE_MODE_OPENED_YOUTH, AUTO_SPEAK_OFF_NOTICE,
    AUTO_SPEAK_ON_NOTICE, ActiveFilter, AgeDetection, AgeGroup, AgeOutcome, AiTurnStage, AppConfig,
    AppScreen, AudioPlaybackStatus, AudioState, BackendCommand, CaptureMode, CorpusCatalog,
    FullKural, GroundedAnswer, KuralSummary, ModalKind, NOTHING_TO_REPLAY_NOTICE,
    OOS_VOICE_TTS_REFUSAL, PARIMEL_FALLBACK_NOTICE, PracticeSessionSnapshot, PracticeStage,
    REPLAY_AUDIO_NOTICE, REPLAY_FULL_EXCHANGE_NOTICE, REPLAY_USER_VOICE_NOTICE, RetryReason,
    Scholar, SearchHit, SearchMatchKind, SentenceGovernor, SentenceGovernorStats, SystemHealth,
    UiSnapshot, UiTransientEvent, VOICE_ADHIKARAM_RANGE_ERROR, VOICE_KURAL_RANGE_ERROR,
    VOICE_LOOP_OFF_NOTICE, VOICE_LOOP_ON_NOTICE, VOICE_LOOP_SILENCE_STOP_NOTICE,
    VOICE_UNCLEAR_RETRY_NOTICE, VoiceReplayMode, VoiceTurnSummary, effective_tts_speed,
    format_voice_toast, normalize_nfc_trimmed, retry_copy, snap_speech_speed,
    verify_models_startup,
};
use kural_db::{KuralDb, UserStateStore};
use kural_voice_cmd::{
    AnchoredNumber, DetectedSpokenLanguage, LanguageDetectSource, RouterContext,
    detect_spoken_language_from_text, extract_anchored_number, is_anaphoric_followup,
    is_likely_question, match_age_keyword_fuzzy, parse_quiz_choice, resolve_start_spoken_language,
    route_transcript_in_ai_modal, strip_orphaned_stt_filler, validate_voice_transcript,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::runtime::{Builder as RuntimeBuilder, Runtime};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

const CMD_QUEUE_CAP: usize = 128;
const INTERNAL_QUEUE_CAP: usize = 128;
const EVENT_QUEUE_CAP: usize = 64;
const PREFS_DEBOUNCE_SECS: u64 = 5;
const RRF_K: f32 = 60.0;
const TEXT_SEARCH_LIMIT: usize = 24;

enum ControllerMsg {
    Command(BackendCommand),
    PttStart,
    PttFinish {
        discard: bool,
        hold_ms: u64,
    },
    SimulateStartVoice {
        pcm_16k: Vec<f32>,
        primary_transcript: Option<String>,
        secondary_transcript: Option<String>,
    },
    AddEventSubscriber(mpsc::Sender<UiTransientEvent>),
    QueryAdhikaramKurals {
        adhikaram_id: u8,
        reply: std::sync::mpsc::SyncSender<Result<Vec<KuralSummary>, BackendError>>,
    },
    Shutdown(std::sync::mpsc::SyncSender<()>),
}

struct BilingualMsg {
    ta: String,
    en: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LlmTurnKind {
    Voice { session_id: u64, nav_epoch: u64 },
    Text { ai_epoch: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VoiceOrigin {
    Screen,
    AiChatModal,
    Practice,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PracticePromptNext {
    ListenSelection,
    ListenRecitation,
    ListenAskAnother,
    StayIdle,
}

#[derive(Debug, Clone)]
struct PreviousScreenState {
    screen: AppScreen,
    lang: kural_core::Language,
    kural_number: u16,
    requested_scholar: Scholar,
    active_filter: Option<ActiveFilter>,
    modal: Option<ModalKind>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VoiceCaptureOwner {
    UiButton,
    GpioPtt,
}

struct VoiceTaskGuard {
    internal_tx: mpsc::Sender<InternalMsg>,
    session_id: u64,
    nav_epoch: u64,
    cancel: CancellationToken,
    disarmed: bool,
}

impl VoiceTaskGuard {
    fn new(
        internal_tx: &mpsc::Sender<InternalMsg>,
        session_id: u64,
        nav_epoch: u64,
        cancel: &CancellationToken,
    ) -> Self {
        Self {
            internal_tx: internal_tx.clone(),
            session_id,
            nav_epoch,
            cancel: cancel.clone(),
            disarmed: false,
        }
    }

    fn disarm(&mut self) {
        self.disarmed = true;
    }
}

impl Drop for VoiceTaskGuard {
    fn drop(&mut self) {
        if !self.disarmed && !self.cancel.is_cancelled() {
            let _ = self.internal_tx.try_send(InternalMsg::VoiceTaskEnded {
                session_id: self.session_id,
                nav_epoch: self.nav_epoch,
            });
        }
    }
}

struct LlmTurnLaunch {
    query: String,
    stt_text: Option<String>,
    seed_kural: Option<u16>,
    lang: kural_core::Language,
    age: AgeGroup,
    turn_id: Option<u64>,
    captured_user_16k: Option<Arc<[f32]>>,
    should_stream_tts: bool,
    speed: f32,
    voice_loop_rearm: bool,
    target_kind: LlmTurnKind,
}

struct TraceSpanRecord {
    age_group: AgeGroup,
    ui_lang: kural_core::Language,
    route: String,
    query: String,
    stt_text: Option<String>,
    parsed_kural_id: Option<u16>,
    db_hit: bool,
    stage_latencies_ms: StageLatencies,
    cited_kurals: Vec<u16>,
    max_vec_cosine: f32,
    max_rrf_score: f32,
    rerank_top_score: Option<f32>,
    out_of_scope: bool,
    guardrail_stage: Option<String>,
    guardrail_decision: Option<String>,
    guardrail_flags: Vec<String>,
    governance_adjustments: Vec<String>,
    sentence_governor_stats: Option<SentenceGovernorStats>,
    tts_rtf: Option<f32>,
    error_reason: Option<String>,
    degraded_mode: bool,
}

fn record_llm_trace_span(trace_sink: &TraceSinkHandle, rec: TraceSpanRecord) {
    trace_sink.try_record(RagTraceSpan {
        trace_id: next_trace_id(),
        timestamp_utc: current_utc_rfc3339(),
        age_group: rec.age_group,
        ui_lang: rec.ui_lang,
        route: rec.route,
        redacted_query: rec.query,
        stage_latencies_ms: rec.stage_latencies_ms,
        cited_kurals: rec.cited_kurals,
        max_vec_cosine: rec.max_vec_cosine,
        max_rrf_score: rec.max_rrf_score,
        rerank_top_score: rec.rerank_top_score,
        out_of_scope: rec.out_of_scope,
        guardrail_flags: rec.guardrail_flags,
        governance_adjustments: rec.governance_adjustments,
        degraded_mode: rec.degraded_mode,
        stt_text: rec.stt_text,
        parsed_kural_id: rec.parsed_kural_id,
        db_hit: rec.db_hit,
        guardrail_stage: rec.guardrail_stage,
        guardrail_decision: rec.guardrail_decision,
        sentence_governor_stats: rec.sentence_governor_stats,
        tts_rtf: rec.tts_rtf,
        error_reason: rec.error_reason,
    });
}

fn verified_direct_couplet_speech(k: &FullKural, lang: kural_core::Language) -> (String, String) {
    let couplet_ta = format!("{}\n{}", k.kural.line1_ta.trim(), k.kural.line2_ta.trim());
    let primary = match lang {
        kural_core::Language::Tamil => couplet_ta.clone(),
        kural_core::Language::English => {
            let en = k.kural.translation_en.trim();
            if en.is_empty() {
                k.kural.couplet_en.trim().to_string()
            } else {
                en.to_string()
            }
        }
    };
    let dedup_prefix = format!("{couplet_ta}\n{primary}");
    (primary, dedup_prefix)
}

const fn age_persona_code(age: AgeGroup) -> u8 {
    match age {
        AgeGroup::Kids => 1,
        AgeGroup::Youth => 2,
        AgeGroup::Adult => 3,
    }
}

fn direct_couplet_cache_key(
    kural_num: u16,
    direct_speech: &str,
    speed_pct: u32,
    lang: kural_core::Language,
    persona_code: u8,
    model_fingerprint: u64,
) -> u64 {
    compute_tts_cache_key(
        hash_tts_content(&format!(
            "couplet-s{speed_pct}:#{kural_num}:{direct_speech}"
        )),
        lang_code(lang),
        persona_code,
        model_fingerprint,
    )
}

fn merge_governor_stats(dst: &mut SentenceGovernorStats, src: &SentenceGovernorStats) {
    dst.chunks_emitted = dst.chunks_emitted.saturating_add(src.chunks_emitted);
    dst.sentences_trimmed = dst.sentences_trimmed.saturating_add(src.sentences_trimmed);
    dst.repeats_dropped = dst.repeats_dropped.saturating_add(src.repeats_dropped);
    dst.acronyms_transliterated = dst
        .acronyms_transliterated
        .saturating_add(src.acronyms_transliterated);
    dst.aytham_mapped = dst.aytham_mapped.saturating_add(src.aytham_mapped);
}

fn merge_unique_strings(dst: &mut Vec<String>, src: Vec<String>) {
    for item in src {
        if !dst.iter().any(|existing| existing == &item) {
            dst.push(item);
        }
    }
}

fn compute_tts_rtf(synth_elapsed_ms: f32, pcm_samples: usize, sample_rate: u32) -> Option<f32> {
    if pcm_samples == 0 || sample_rate == 0 {
        return None;
    }
    let audio_ms = (pcm_samples as f32 * 1000.0) / (sample_rate as f32);
    if audio_ms <= 0.0 {
        return None;
    }
    Some((synth_elapsed_ms / audio_ms).max(0.0))
}

struct GroundedRetrievalOutcome {
    verified_kurals: Vec<FullKural>,
    db_hit: bool,
    rrf_ms: u32,
    rerank_ms: u32,
    max_vec_cosine: f32,
    max_rrf_score: f32,
    rerank_top_score: Option<f32>,
    guardrail_decision: GuardrailDecision,
    guardrail_flags: Vec<String>,
    guardrail_ms: u32,
}

#[allow(clippy::too_many_arguments)]
fn retrieve_and_rerank_kurals(
    corpus: &KuralDb,
    reranker: Option<&Stage2Reranker>,
    rerank_cache: Option<&RerankCorpusCache>,
    query: &str,
    age: AgeGroup,
    effective_seed_kural: Option<u16>,
    parsed_kural_id: Option<u16>,
    allow_active_screen_kural: bool,
    active_screen_kural: &FullKural,
    min_vec_cos: f32,
    min_rrf_score: f32,
    reranker_top_k: usize,
    reranker_blend_alpha: f32,
) -> GroundedRetrievalOutcome {
    let rrf_started = Instant::now();
    let mut raw_candidates = Vec::new();
    let rrf_ms: u32;
    let mut rerank_ms = 0_u32;
    let mut max_vec_cosine = 0.0_f32;
    let mut max_rrf_score = 0.0_f32;
    let mut rerank_top_score = None;

    let cleaned_query = strip_orphaned_stt_filler(query);
    let extracted_kural_id = parsed_kural_id.or_else(|| {
        match extract_anchored_number(query).or_else(|| extract_anchored_number(&cleaned_query)) {
            Some(AnchoredNumber::Kural(n) | AnchoredNumber::Bare(n)) if (1..=1330).contains(&n) => {
                Some(n as u16)
            }
            _ => None,
        }
    });
    let direct_kural_num = effective_seed_kural.or(extracted_kural_id);
    let cleaned_or_raw = if cleaned_query.trim().is_empty() {
        query
    } else {
        cleaned_query.as_str()
    };
    let prepared_topic = SemanticExplainer::prepare_topic_query(cleaned_or_raw);
    let retrieval_query = if prepared_topic.trim().is_empty() {
        cleaned_or_raw
    } else {
        prepared_topic.as_str()
    };

    if let Some(num) = direct_kural_num {
        if let Ok(full) = corpus.get_kural_full(num) {
            raw_candidates.push(full);
            max_vec_cosine = 1.0;
            max_rrf_score = 1.0;
        }
        rrf_ms = rrf_started.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
    } else if let Ok(mut hybrid) = corpus.search_hybrid_rrf_candidates(
        retrieval_query,
        None,
        min_vec_cos,
        RRF_K,
        reranker_top_k.max(50),
        None,
    ) {
        rrf_ms = rrf_started.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
        if age == AgeGroup::Kids {
            hybrid
                .candidates
                .retain(|c| c.kural.division_id != 3 && c.kural.number <= 1080);
        }
        max_vec_cosine = hybrid.max_vec_cosine;
        max_rrf_score = hybrid.max_rrf_score;
        let confident = hybrid.has_exact_or_fts_match
            || hybrid.max_rrf_score >= min_rrf_score
            || hybrid.max_vec_cosine >= min_vec_cos;

        if confident && !hybrid.candidates.is_empty() {
            if corpus.embeddings_loaded()
                && let Some(rr) = reranker
            {
                let rr_started = Instant::now();
                let slate_len = hybrid.candidates.len().min(reranker_top_k.clamp(3, 50));
                let tokens: Vec<String> = retrieval_query
                    .split_whitespace()
                    .map(|w| {
                        w.trim_matches(|c: char| {
                            !c.is_alphanumeric() && !('\u{0B80}'..='\u{0BFF}').contains(&c)
                        })
                        .to_string()
                    })
                    .filter(|w| !w.is_empty())
                    .collect();
                let feats = if let Some(cache) = rerank_cache {
                    extract_reranker_features_cached(
                        &tokens,
                        retrieval_query,
                        &hybrid.candidates[..slate_len],
                        cache,
                        corpus.embedder(),
                    )
                } else {
                    let nums: Vec<u16> = hybrid.candidates[..slate_len]
                        .iter()
                        .map(|c| c.kural.number)
                        .collect();
                    let ctxs = corpus.get_kural_rerank_context(&nums).unwrap_or_default();
                    extract_reranker_features(
                        &tokens,
                        retrieval_query,
                        &hybrid.candidates[..slate_len],
                        &ctxs,
                        corpus.embedder(),
                    )
                };
                if let Ok(scores) = rr.score_batch(&feats) {
                    let alpha = reranker_blend_alpha.clamp(0.0, 1.0);
                    let denom = hybrid.max_rrf_score.max(1e-6);
                    let top_raw = scores
                        .iter()
                        .copied()
                        .filter(|s| s.is_finite())
                        .fold(f32::NEG_INFINITY, f32::max);
                    if top_raw.is_finite() {
                        rerank_top_score = Some(top_raw);
                    }
                    let mut order: Vec<(usize, f32, u16)> = (0..slate_len)
                        .map(|idx| {
                            let rrf_norm =
                                (hybrid.candidates[idx].rrf_score / denom).clamp(0.0, 1.0);
                            let s = scores.get(idx).copied().unwrap_or(0.0);
                            let blended = alpha * s + (1.0 - alpha) * rrf_norm;
                            (idx, blended, hybrid.candidates[idx].kural.number)
                        })
                        .collect();
                    order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
                    let mut reordered = Vec::with_capacity(slate_len);
                    for (idx, _, _) in order {
                        reordered.push(hybrid.candidates[idx].clone());
                    }
                    hybrid.candidates = reordered;
                }
                rerank_ms = rr_started.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
            }

            for cand in hybrid.candidates.into_iter().take(4) {
                if let Ok(full) = corpus.get_kural_full(cand.kural.number) {
                    raw_candidates.push(full);
                }
            }
        }
    } else {
        rrf_ms = rrf_started.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
    }

    if direct_kural_num.is_none()
        && age == AgeGroup::Kids
        && raw_candidates.is_empty()
        && (is_kids_love_search_query(query) || is_kids_love_search_query(retrieval_query))
        && let Ok(adhikaram_8) = corpus.get_kurals_by_adhikaram(8)
    {
        for k in adhikaram_8
            .into_iter()
            .filter(|k| k.division_id != 3 && k.number <= 1080)
            .take(2)
        {
            if let Ok(full) = corpus.get_kural_full(k.number) {
                raw_candidates.push(full);
            }
        }
    }

    let g_started = Instant::now();
    let mut g2 = validate_grounded_context(
        raw_candidates,
        age,
        extracted_kural_id,
        allow_active_screen_kural,
        Some(active_screen_kural),
        Some(corpus),
    );
    g2.filtered.truncate(1);
    let guardrail_ms = g_started.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
    let db_hit = !g2.filtered.is_empty();

    GroundedRetrievalOutcome {
        verified_kurals: g2.filtered,
        db_hit,
        rrf_ms,
        rerank_ms,
        max_vec_cosine,
        max_rrf_score,
        rerank_top_score,
        guardrail_decision: g2.decision,
        guardrail_flags: g2.flags,
        guardrail_ms,
    }
}

fn categorize_llm_error(err: &AiError) -> String {
    match err {
        AiError::Timeout {
            operation: "llm_ttft",
            timeout_ms,
        } => format!("ttft_timeout_ms={timeout_ms}"),
        AiError::Timeout {
            operation: "llm_stream",
            timeout_ms,
        } => format!("stream_timeout_ms={timeout_ms}"),
        AiError::Timeout {
            operation: "llm_connect",
            timeout_ms,
        } => format!("connect_timeout_ms={timeout_ms}"),
        AiError::Timeout {
            operation: "llm_health",
            timeout_ms,
        } => format!("startup_loading_timeout_ms={timeout_ms}"),
        AiError::Timeout {
            operation,
            timeout_ms,
        } => format!("{operation}_timeout_ms={timeout_ms}"),
        AiError::Inference(detail) => {
            let lower = detail.to_ascii_lowercase();
            if detail.contains("startup_loading")
                || (detail.contains("503") && lower.contains("loading"))
            {
                "startup_loading".to_string()
            } else if detail.contains("http_503") || detail.contains("503") {
                "http_503".to_string()
            } else if detail.contains("connect_refused") || lower.contains("connection refused") {
                "connect_refused".to_string()
            } else if detail.contains("connect_timeout") {
                "connect_timeout".to_string()
            } else if detail.contains("connect_unreachable")
                || detail.contains("unreachable")
                || detail.contains("Connection")
            {
                "connect_unreachable".to_string()
            } else if detail.contains("empty_after_strip") {
                "empty_after_strip".to_string()
            } else if detail.contains("empty_response") || detail.contains("empty response") {
                "empty_response".to_string()
            } else if detail.contains("stream_error") {
                "stream_error".to_string()
            } else if let Some(code) = detail.strip_prefix("http_").and_then(|rest| {
                let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
                (!digits.is_empty()).then(|| format!("http_{digits}"))
            }) {
                code
            } else {
                "inference_error".to_string()
            }
        }
        AiError::Cancelled => "cancelled".to_string(),
        _ => "unavailable".to_string(),
    }
}

fn llm_error_reason_labels(err: &AiError) -> (String, String) {
    let code = categorize_llm_error(err);
    match err {
        AiError::Timeout {
            operation: "llm_ttft",
            timeout_ms,
        } => (
            format!("முதல் சொல் நேர வரம்பு, {timeout_ms} மி.வி."),
            format!("first-token timeout, {code}"),
        ),
        AiError::Timeout {
            operation: "llm_stream",
            timeout_ms,
        } => (
            format!("பதில் ஓட்ட நேர வரம்பு, {timeout_ms} மி.வி."),
            format!("stream timeout, {code}"),
        ),
        AiError::Timeout {
            operation: "llm_connect",
            timeout_ms,
        } => (
            format!("இணைப்பு நேர வரம்பு, {timeout_ms} மி.வி."),
            format!("connect timeout, {code}"),
        ),
        AiError::Timeout {
            operation: "llm_health",
            timeout_ms,
        } => (
            format!("மாதிரி ஏற்ற நேர வரம்பு, {timeout_ms} மி.வி."),
            format!("server loading timeout, {code}"),
        ),
        AiError::Timeout {
            operation,
            timeout_ms,
        } => (
            format!("நேர வரம்பு, {timeout_ms} மி.வி."),
            format!("{operation} timeout, {code}"),
        ),
        AiError::Inference(detail) => match code.as_str() {
            "startup_loading" => (
                "மாதிரி இன்னும் ஏற்றப்படுகிறது (503)".to_string(),
                "server loading model (startup_loading, HTTP 503)".to_string(),
            ),
            "http_503" => (
                "சேவையகம் தற்காலிகமாக தயாரில்லை (503)".to_string(),
                "server unavailable (http_503)".to_string(),
            ),
            "connect_refused" => (
                "இணைப்பு மறுக்கப்பட்டது".to_string(),
                "server unreachable (connect_refused)".to_string(),
            ),
            "connect_timeout" => (
                "இணைப்பு நேர வரம்பு முடிந்தது".to_string(),
                "connection timed out (connect_timeout)".to_string(),
            ),
            "connect_unreachable" => (
                "இணைப்பு கிடைக்கவில்லை".to_string(),
                "server unreachable (connect_unreachable)".to_string(),
            ),
            "empty_after_strip" => (
                "வடிகட்டிய பின் வெற்றுப் பதில்".to_string(),
                "empty output after think-tag strip (empty_after_strip)".to_string(),
            ),
            "empty_response" => (
                "வெற்றுப் பதில்".to_string(),
                "empty response (empty_response)".to_string(),
            ),
            "stream_error" => (
                "பதில் ஓட்டப் பிழை".to_string(),
                "SSE stream error (stream_error)".to_string(),
            ),
            other if other.starts_with("http_") => {
                let digits = other.trim_start_matches("http_");
                (
                    format!("சேவையகப் பிழை ({digits})"),
                    format!("server HTTP error ({other})"),
                )
            }
            _ => {
                let ascii_detail: String = detail
                    .chars()
                    .filter(|c| !('\u{0B80}'..='\u{0BFF}').contains(c))
                    .collect();
                (
                    "உள்ளூர் அறிவுத்துணை சேவைப் பிழை".to_string(),
                    format!("inference_error: {}", ascii_detail.trim()),
                )
            }
        },
        _ => (
            "உள்ளூர் அறிவுத்துணை தயாரில்லை".to_string(),
            format!("local AI unavailable ({code})"),
        ),
    }
}

fn local_llm_unavailable_msg(err: &AiError, retrieval_miss: bool) -> BilingualMsg {
    let (reason_ta, reason_en) = llm_error_reason_labels(err);
    if retrieval_miss {
        BilingualMsg {
            ta: format!(
                "பொருந்தும் திருக்குறள் கிடைக்கவில்லை; உள்ளூர் அறிவுத்துணையும் தோல்வியடைந்தது ({reason_ta}). மீண்டும் முயற்சிக்கவும்."
            ),
            en: format!(
                "No matching Kural found, and local AI failed ({reason_en}). Please rephrase or try again."
            ),
        }
    } else {
        BilingualMsg {
            ta: format!("உள்ளூர் அறிவுத்துணை தோல்வியடைந்தது ({reason_ta}). மீண்டும் முயற்சிக்கவும்."),
            en: format!("Local AI failed ({reason_en}). Please try again."),
        }
    }
}

fn build_grounded_kural_context(fk: &FullKural) -> GroundedKuralContext {
    let meaning_ta = if !fk.kural.meaning_mu_va.trim().is_empty() {
        fk.kural.meaning_mu_va.trim().to_string()
    } else {
        fk.kural.meaning_solomon.trim().to_string()
    };
    let trans_en = fk.kural.translation_en.trim();
    let expl_en = fk.kural.explanation_en.trim();
    let meaning_en = if !trans_en.is_empty() {
        trans_en.to_string()
    } else {
        expl_en.to_string()
    };
    GroundedKuralContext {
        number: fk.kural.number,
        line1_ta: fk.kural.line1_ta.clone(),
        line2_ta: fk.kural.line2_ta.clone(),
        meaning_ta,
        meaning_en,
        adhikaram_ta: fk.adhikaram.name_ta.clone(),
        adhikaram_en: fk.adhikaram.name_en.clone(),
    }
}

fn build_verified_db_fallback_answer(
    verified: &[FullKural],
    err: &AiError,
    latency_ms: u32,
) -> GroundedAnswer {
    let fk = &verified[0];
    let ctx = build_grounded_kural_context(fk);
    let (reason_ta, reason_en) = llm_error_reason_labels(err);
    let answer_ta = format!(
        "உள்ளூர் அறிவுத்துணை பிழை ({reason_ta}); சரிபார்க்கப்பட்ட திருக்குறள் #{} பொருள்: {} {}. {}",
        fk.kural.number,
        ctx.line1_ta.trim(),
        ctx.line2_ta.trim(),
        ctx.meaning_ta
    );
    let couplet_en = fk.kural.couplet_en.trim();
    let verse_en = if !couplet_en.is_empty() {
        couplet_en.to_string()
    } else {
        format!(
            "{} {}",
            fk.kural.transliteration1.trim(),
            fk.kural.transliteration2.trim()
        )
    };
    let answer_en = if ctx.meaning_en.trim().is_empty() {
        format!(
            "Local AI unavailable ({reason_en}); verified Kural #{}: {verse_en}",
            fk.kural.number
        )
    } else {
        format!(
            "Local AI unavailable ({reason_en}); verified Kural #{} meaning: {verse_en} — {}",
            fk.kural.number,
            ctx.meaning_en.trim()
        )
    };
    GroundedAnswer {
        answer_ta,
        answer_en,
        cited_kurals: verified.to_vec(),
        kb_hits: Vec::new(),
        out_of_scope: false,
        latency_ms,
    }
}

fn is_concrete_voice_route(raw: &str, lang: kural_core::Language, ctx: RouterContext) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    match validate_voice_transcript(trimmed, lang, ctx) {
        Err(_) => true,
        Ok(outcome) => !matches!(outcome.cmd, BackendCommand::AskAiQuestion { .. }),
    }
}

fn should_try_secondary_stt(
    primary_raw: &str,
    lang: kural_core::Language,
    ctx: RouterContext,
) -> bool {
    let trimmed = primary_raw.trim();
    if trimmed.is_empty() {
        return true;
    }
    if is_concrete_voice_route(trimmed, lang, ctx) {
        return false;
    }
    let valid_chars = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
    if valid_chars < 4 {
        return true;
    }
    !is_likely_question(trimmed) && trimmed.split_whitespace().count() <= 8
}

fn choose_bilingual_transcript(
    primary_raw: String,
    secondary_raw: Option<String>,
    primary_lang: kural_core::Language,
    ctx: RouterContext,
) -> String {
    let Some(alt) = secondary_raw else {
        return primary_raw;
    };
    let alt_trimmed = alt.trim();
    if alt_trimmed.is_empty() {
        return primary_raw;
    }
    let alt_lang = match primary_lang {
        kural_core::Language::Tamil => kural_core::Language::English,
        kural_core::Language::English => kural_core::Language::Tamil,
    };
    if is_concrete_voice_route(alt_trimmed, alt_lang, ctx) {
        tracing::info!(
            %primary_lang,
            %alt_lang,
            primary = %primary_raw.trim(),
            secondary = %alt_trimmed,
            "bilingual STT fallback matched concrete voice command"
        );
        return alt;
    }
    if primary_raw.trim().is_empty() {
        return alt;
    }
    primary_raw
}

fn ai_inference_timeout_msg(timeout_ms: u64) -> BilingualMsg {
    BilingualMsg {
        ta: format!("அறிவுத்துணை நேர வரம்பு முடிந்தது ({timeout_ms} மி.வி.) — மீண்டும் முயற்சிக்கவும்."),
        en: format!("AI inference timed out after {timeout_ms} ms — please try again."),
    }
}

fn stt_timeout_msg(timeout_ms: u64) -> BilingualMsg {
    BilingualMsg {
        ta: format!("குரல் உணர்வு நேர வரம்பு முடிந்தது ({timeout_ms} மி.வி.) — மீண்டும் பேசவும்."),
        en: format!("Voice recognition timed out after {timeout_ms} ms — please speak again."),
    }
}

fn tts_timeout_msg(timeout_ms: u64) -> BilingualMsg {
    BilingualMsg {
        ta: format!("குரல் ஒலி உருவாக்க நேர வரம்பு முடிந்தது ({timeout_ms} மி.வி.)."),
        en: format!("Speech synthesis timed out after {timeout_ms} ms."),
    }
}

enum InternalMsg {
    SpeechCapsUpdated(SpeechCapabilities),
    StartVoiceAutoRouteDone {
        session_id: u64,
        nav_epoch: u64,
        lang: kural_core::Language,
        detected_language: Option<DetectedSpokenLanguage>,
        auto_triggered: bool,
        age_timed_out: bool,
        outcome: AgeOutcome,
        transcript: Option<String>,
        caps: Option<SpeechCapabilities>,
    },
    VoiceCmdTranscribed {
        session_id: u64,
        nav_epoch: u64,
        lang: kural_core::Language,
        origin: VoiceOrigin,
        is_timeout: bool,
        captured_user_16k: Option<Arc<[f32]>>,
        transcript: Result<String, BilingualMsg>,
        caps: Option<SpeechCapabilities>,
    },
    VoiceStageUpdated {
        session_id: u64,
        nav_epoch: u64,
        stage: AiTurnStage,
    },
    AiStageUpdated {
        target_kind: LlmTurnKind,
        stage: AiTurnStage,
    },
    VoiceTaskEnded {
        session_id: u64,
        nav_epoch: u64,
    },
    VoiceAiDone {
        session_id: u64,
        nav_epoch: u64,
        turn_id: Option<u64>,
        seed_kural: Option<u16>,
        lang: kural_core::Language,
        already_streamed_tts: bool,
        result: Result<GroundedAnswer, BilingualMsg>,
    },
    TextAiDone {
        ai_epoch: u64,
        query: String,
        turn_id: Option<u64>,
        already_streamed_tts: bool,
        result: Result<GroundedAnswer, BilingualMsg>,
    },
    SearchDone {
        search_epoch: u64,
        result: Result<kural_core::SearchOutcome, String>,
    },
    TtsFinished {
        tts_epoch: u64,
        nav_epoch: u64,
        target: kural_core::SpeakTarget,
        kural_number: u16,
        voice_turn_id: Option<u64>,
        has_saved_audio: bool,
        voice_loop_rearm: bool,
        ok: bool,
        error_msg: Option<BilingualMsg>,
    },
    PracticePromptDone {
        practice_epoch: u64,
        next: PracticePromptNext,
    },
    PracticeFeedbackDone {
        practice_epoch: u64,
    },
    PracticeStoryDone {
        practice_epoch: u64,
    },
}

struct BackendHandleInner {
    cmd_tx: mpsc::Sender<ControllerMsg>,
    snapshot_rx: watch::Receiver<Arc<UiSnapshot>>,
    rms_rx: watch::Receiver<f32>,
    initial_events_rx: Mutex<Option<mpsc::Receiver<UiTransientEvent>>>,
    catalog: CorpusCatalog,
    audio: AudioHandle,
    gpio_button: Mutex<Option<crate::gpio_button::GpioButtonListener>>,
    runtime: Mutex<Option<Runtime>>,
    loop_done_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
}

/// Thread-safe, non-blocking backend handle shared with the Dioxus GUI (`kural-app`).
#[derive(Clone)]
pub struct BackendHandle {
    inner: Arc<BackendHandleInner>,
}

impl BackendHandle {
    /// Synchronously boot DBs, `AudioHandle`, `AgeClassifier`, `LocalLlmClient`, `AiWorker`,
    /// Tokio runtime, and initial [`UiSnapshot`].
    pub fn start(config: AppConfig) -> Result<Self, BackendError> {
        crate::init_tracing();
        config.validate()?;

        let governance_verified = if config.governance.verify_manifest_on_startup {
            match verify_models_startup(&config.paths.models_dir, Some(&config.paths.kural_db)) {
                Ok(Some(report)) => {
                    if !report.verified && config.governance.strict_manifest {
                        return Err(BackendError::Init(format!(
                            "strict artifact manifest verification failed: missing={:?}, mismatched={:?}, rejected={:?}, invalid_attributions={}",
                            report.missing_required,
                            report.mismatched,
                            report.rejected_paths,
                            report.invalid_attributions
                        )));
                    }
                    Some(report.verified)
                }
                Ok(None) => {
                    if config.governance.strict_manifest {
                        return Err(BackendError::Init(format!(
                            "strict_manifest enabled but neither manifest.json nor SHA256SUMS exists under {}",
                            config.paths.models_dir.display()
                        )));
                    }
                    None
                }
                Err(err) => {
                    if config.governance.strict_manifest {
                        return Err(BackendError::Init(format!(
                            "artifact manifest check failed: {err}"
                        )));
                    }
                    tracing::warn!(error = %err, "Artifact manifest verification errored in non-strict mode");
                    Some(false)
                }
            }
        } else {
            None
        };

        let corpus =
            KuralDb::open_with_models_dir(&config.paths.kural_db, &config.paths.models_dir)?;
        let catalog = corpus.get_catalog()?;
        let user_state =
            UserStateStore::open(&config.paths.user_state_db, config.audio.master_volume)?;
        let (mut prefs, kids_progress, youth_progress, bookmarks) =
            user_state.load_snapshot_state(&corpus)?;
        prefs.speech_speed = snap_speech_speed(prefs.speech_speed);

        let initial_kural_num = prefs.last_kural_for(prefs.default_age);
        let current_kural = corpus
            .get_kural_full(initial_kural_num)
            .or_else(|_| corpus.get_kural_full(1))?;
        let pool = default_pool_or_fallback(&corpus, AppScreen::Start, current_kural.kural.number)?;
        let pool_idx = find_kural_idx(&pool, current_kural.kural.number);

        let vad_impl: Option<Box<dyn VadBackend>> =
            match SherpaSileroVad::try_load(&config.paths.models_dir, &config.audio, &config.ai) {
                Ok(Some(v)) => Some(Box::new(v)),
                Ok(None) | Err(_) => None,
            };
        let vad_loaded = vad_impl.is_some();

        let (ai_worker, speech_caps) =
            AiWorkerHandle::spawn(&config.paths.models_dir, prefs.lang, &config.ai)?;
        let audio = AudioHandle::spawn_with_cache_limits(
            &config.audio,
            vad_impl,
            config.ai.tts_cache_max_entries,
            config.ai.tts_cache_max_bytes,
        );
        let age_classifier = Arc::new(AgeClassifier::new(config.age_ai.clone()));
        let llm_server =
            LlamaServerGuard::start_if_configured(&config.paths.models_dir, &config.ai);
        let llm_client = LocalLlmClient::new(config.ai.clone());

        let requested_scholar = Scholar::MuVa;
        let effective_scholar = resolve_effective_scholar(&current_kural, requested_scholar);
        let embeddings_loaded = corpus.embeddings_loaded();
        let mut degraded_parts: Vec<&'static str> = Vec::new();
        let mut degraded_parts_ta: Vec<&'static str> = Vec::new();
        if !embeddings_loaded {
            degraded_parts.push("semantic embeddings (lexical FTS5 fallback)");
            degraded_parts_ta.push("பொருள் உட்பொதிவு (சொல் தேடல் மாற்று)");
        }
        if !vad_loaded {
            degraded_parts.push("Silero VAD (RMS energy fallback)");
            degraded_parts_ta.push("குரல் செயல்பாடு உணரி (ஒலி அளவு மாற்று)");
        }
        if !speech_caps.active_stt_loaded {
            degraded_parts.push("offline STT model");
            degraded_parts_ta.push("இணையமில்லா குரல்-எழுத்து மாதிரி");
        }
        if !speech_caps.tts_neural_loaded {
            if speech_caps.active_tts_loaded {
                degraded_parts.push("neural Piper TTS (espeak-ng fallback)");
                degraded_parts_ta.push("இயற்கைக் குரல் தொகுப்பி (அடிப்படை ஒலி மாற்று)");
            } else {
                degraded_parts.push("TTS voice synthesis");
                degraded_parts_ta.push("குரல் ஒலி தொகுப்பி");
            }
        }
        if governance_verified == Some(false) {
            degraded_parts.push("artifact manifest verification failed");
            degraded_parts_ta.push("மாதிரிச் சரிபார்ப்பு தோல்வி");
        }
        let degraded_reason = if degraded_parts.is_empty() {
            None
        } else {
            let reason = degraded_parts.join(", ");
            tracing::warn!(
                degraded_reason = %reason,
                "Starting with optional AI/audio models in fallback/absent mode"
            );
            Some(reason)
        };
        let degraded_reason_ta = if degraded_parts_ta.is_empty() {
            None
        } else {
            Some(degraded_parts_ta.join(", "))
        };

        let system_health = SystemHealth {
            db_ok: true,
            user_state_ok: true,
            audio_ok: audio.is_healthy(),
            embeddings_loaded,
            vad_loaded,
            active_stt_loaded: speech_caps.active_stt_loaded,
            active_tts_loaded: speech_caps.active_tts_loaded,
            degraded_reason: degraded_reason.clone(),
            governance_verified,
        };

        let initial_snapshot = Arc::new(UiSnapshot {
            prefs: prefs.clone(),
            screen: AppScreen::Start,
            modal: None,
            current_kural,
            requested_scholar,
            effective_scholar,
            active_filter: None,
            pool_len: pool.len(),
            pool_idx,
            kids_progress,
            youth_progress,
            bookmarks,
            audio_state: AudioState::Idle,
            playback_status: AudioPlaybackStatus::Idle,
            has_replay_clip: false,
            recent_voice_turns: Vec::new(),
            can_replay_tts: false,
            can_replay_voice_turn: false,
            auto_speak_text: prefs.auto_speak_text,
            auto_age_route_on_start: true,
            voice_to_voice_loop: false,
            active_replay_label: None,
            system_health,
            ai_stage: AiTurnStage::Idle,
            pending_ai_query: None,
            practice: None,
        });

        let (snapshot_tx, snapshot_rx) = watch::channel(initial_snapshot.clone());
        let (event_tx, event_rx) = mpsc::channel(EVENT_QUEUE_CAP);
        if let (Some(reason), Some(reason_ta)) =
            (degraded_reason.as_ref(), degraded_reason_ta.as_ref())
        {
            let _ = event_tx.try_send(UiTransientEvent::InfoToast {
                message_ta: format!("மாற்று முறையில் இயங்குகிறது ({reason_ta})."),
                message_en: format!("Running in fallback mode ({reason})."),
            });
        }
        let (cmd_tx, cmd_rx) = mpsc::channel(CMD_QUEUE_CAP);
        let rms_rx = audio.subscribe_rms();

        let rt = RuntimeBuilder::new_multi_thread()
            .worker_threads(2)
            .thread_name("kural-tokio")
            .enable_all()
            .build()
            .map_err(|err| BackendError::Init(format!("failed to build tokio runtime: {err}")))?;

        // Seed hardware output mute + volume cleanly.
        let boot_audio = audio.clone();
        let boot_vol = prefs.volume;
        let boot_muted = prefs.muted;
        rt.spawn(async move {
            let _ = boot_audio.set_volume(boot_vol).await;
            let _ = boot_audio.set_muted(boot_muted).await;
        });

        let gpio_cfg = crate::gpio_button::GpioButtonConfig {
            enabled: config.audio.gpio_button_enabled,
            pin: config.audio.gpio_button_pin,
            debounce_ms: config.audio.gpio_debounce_ms,
            min_hold_ms: config.audio.gpio_min_hold_ms,
            max_hold_secs: config.audio.gpio_max_hold_secs,
        };
        let mic_busy_for_ptt = Arc::new(AtomicBool::new(false));
        let trace_sink = if config.telemetry.trace_enabled {
            match TraceSinkHandle::spawn(
                config.resolved_trace_path(),
                config.telemetry.trace_max_bytes,
                config.telemetry.trace_max_rotated,
                config.telemetry.scrub_pii,
            ) {
                Ok(h) => h,
                Err(err) => {
                    tracing::warn!(error = %err, "Disabling rag_traces.jsonl sink cleanly after I/O init error");
                    TraceSinkHandle::noop()
                }
            }
        } else {
            TraceSinkHandle::noop()
        };
        let (loop_done_tx, loop_done_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let controller = BackendController::new(
            config,
            corpus,
            catalog.clone(),
            user_state,
            audio.clone(),
            age_classifier,
            llm_client,
            llm_server,
            ai_worker,
            snapshot_tx,
            initial_snapshot,
            event_tx,
            pool,
            speech_caps.tts_model_fingerprint,
            trace_sink,
            Arc::clone(&mic_busy_for_ptt),
        );

        rt.spawn(async move {
            controller.run(cmd_rx).await;
            let _ = loop_done_tx.send(());
        });

        let btn_cmd_tx = cmd_tx.clone();
        let gpio_button = crate::gpio_button::spawn_listener(
            gpio_cfg,
            move |cmd| {
                let msg = match cmd {
                    crate::gpio_button::PttCommand::StartCapture => ControllerMsg::PttStart,
                    crate::gpio_button::PttCommand::FinishCapture { hold_ms }
                    | crate::gpio_button::PttCommand::MaxHoldReached { hold_ms } => {
                        ControllerMsg::PttFinish {
                            discard: false,
                            hold_ms,
                        }
                    }
                    crate::gpio_button::PttCommand::DiscardShortTap { hold_ms } => {
                        ControllerMsg::PttFinish {
                            discard: true,
                            hold_ms,
                        }
                    }
                };
                if let Err(mpsc::error::TrySendError::Full(queued)) = btn_cmd_tx.try_send(msg) {
                    let _ = btn_cmd_tx.blocking_send(queued);
                }
            },
            move || mic_busy_for_ptt.load(Ordering::Acquire),
        );

        Ok(Self {
            inner: Arc::new(BackendHandleInner {
                cmd_tx,
                snapshot_rx,
                rms_rx,
                initial_events_rx: Mutex::new(Some(event_rx)),
                catalog,
                audio,
                gpio_button: Mutex::new(gpio_button),
                runtime: Mutex::new(Some(rt)),
                loop_done_rx: Mutex::new(Some(loop_done_rx)),
            }),
        })
    }

    /// Dispatch a UI touch or voice command cleanly without blocking the caller thread.
    pub fn dispatch(&self, cmd: BackendCommand) {
        if let Err(mpsc::error::TrySendError::Full(msg)) =
            self.inner.cmd_tx.try_send(ControllerMsg::Command(cmd))
        {
            let tx = self.inner.cmd_tx.clone();
            if let Ok(guard) = self.inner.runtime.lock()
                && let Some(rt) = guard.as_ref()
            {
                rt.spawn(async move {
                    let _ = tx.send(msg).await;
                });
            }
        }
    }

    /// Inject a captured 16 kHz voiced PCM buffer and optional transcripts directly into the
    /// production Start-screen Voice Age + Language detection routing pipeline (for E2E tests).
    pub fn simulate_start_voice(
        &self,
        pcm_16k: Vec<f32>,
        primary_transcript: Option<String>,
        secondary_transcript: Option<String>,
    ) {
        let msg = ControllerMsg::SimulateStartVoice {
            pcm_16k,
            primary_transcript,
            secondary_transcript,
        };
        if let Err(mpsc::error::TrySendError::Full(queued)) = self.inner.cmd_tx.try_send(msg) {
            let tx = self.inner.cmd_tx.clone();
            if let Ok(guard) = self.inner.runtime.lock()
                && let Some(rt) = guard.as_ref()
            {
                rt.spawn(async move {
                    let _ = tx.send(queued).await;
                });
            }
        }
    }

    /// Inject a synthetic GPIO R13-507 push-to-talk press event (for tests).
    pub fn simulate_ptt_start(&self) {
        let msg = ControllerMsg::PttStart;
        let _ = self.inner.cmd_tx.try_send(msg);
    }

    /// Inject a synthetic GPIO R13-507 push-to-talk release event (for tests).
    pub fn simulate_ptt_finish(&self, discard: bool) {
        let msg = ControllerMsg::PttFinish {
            discard,
            hold_ms: 0,
        };
        let _ = self.inner.cmd_tx.try_send(msg);
    }

    /// Return the latest immutable UI snapshot synchronously.
    #[must_use]
    pub fn current_snapshot(&self) -> Arc<UiSnapshot> {
        self.inner.snapshot_rx.borrow().clone()
    }

    /// Subscribe to coherent [`UiSnapshot`] updates via `tokio::sync::watch`.
    #[must_use]
    pub fn subscribe_snapshot(&self) -> watch::Receiver<Arc<UiSnapshot>> {
        self.inner.snapshot_rx.clone()
    }

    /// Subscribe to bounded transient UI events (`64` capacity).
    #[must_use]
    pub fn subscribe_events(&self) -> mpsc::Receiver<UiTransientEvent> {
        if let Ok(mut guard) = self.inner.initial_events_rx.lock()
            && let Some(rx) = guard.take()
        {
            return rx;
        }
        let (tx, rx) = mpsc::channel(EVENT_QUEUE_CAP);
        let _ = self
            .inner
            .cmd_tx
            .try_send(ControllerMsg::AddEventSubscriber(tx));
        rx
    }

    /// Subscribe to `30 Hz` live microphone RMS amplitude `[0.0, 1.0]`.
    #[must_use]
    pub fn subscribe_rms(&self) -> watch::Receiver<f32> {
        self.inner.rms_rx.clone()
    }

    /// Cached read-only corpus hierarchy for Search Divisions view (zero DB import in `kural-app`).
    #[must_use]
    pub fn catalog(&self) -> &CorpusCatalog {
        &self.inner.catalog
    }

    /// Fetch ordered Kural summaries inside an Adhikaram for Search modal drill-down without
    /// exposing `kural-db` to `kural-app`.
    pub fn kurals_in_adhikaram(&self, adhikaram_id: u8) -> Result<Vec<KuralSummary>, BackendError> {
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        self.inner
            .cmd_tx
            .try_send(ControllerMsg::QueryAdhikaramKurals {
                adhikaram_id,
                reply: reply_tx,
            })
            .map_err(|_| BackendError::Closed)?;
        reply_rx.recv().map_err(|_| BackendError::Closed)?
    }

    /// Gracefully flush pending state, shut down workers, audio actor, and Tokio runtime.
    pub fn shutdown(self) {
        self.shutdown_ref();
    }

    /// Idempotently shut down backend workers and flush pending state via shared handle reference.
    /// Safe to invoke from inside an active Tokio runtime (e.g., Dioxus cleanup callbacks).
    pub fn shutdown_ref(&self) {
        if tokio::runtime::Handle::try_current().is_ok() {
            let inner = Arc::clone(&self.inner);
            let _ = std::thread::spawn(move || Self::shutdown_inner(&inner)).join();
        } else {
            Self::shutdown_inner(&self.inner);
        }
    }

    fn shutdown_inner(inner: &BackendHandleInner) {
        if let Ok(mut btn_guard) = inner.gpio_button.lock()
            && let Some(mut listener) = btn_guard.take()
        {
            listener.stop();
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        if inner.cmd_tx.try_send(ControllerMsg::Shutdown(tx)).is_ok() {
            let _ = rx.recv_timeout(Duration::from_secs(10));
        }
        if let Ok(mut done_guard) = inner.loop_done_rx.lock()
            && let Some(done_rx) = done_guard.take()
        {
            let _ = done_rx.recv_timeout(Duration::from_secs(10));
        }
        inner.audio.shutdown();
        if let Ok(mut rt_guard) = inner.runtime.lock()
            && let Some(rt) = rt_guard.take()
        {
            rt.shutdown_timeout(Duration::from_secs(5));
        }
    }
}

struct BackendController {
    config: AppConfig,
    corpus: KuralDb,
    catalog: CorpusCatalog,
    user_state: UserStateStore,
    audio: AudioHandle,
    age_classifier: Arc<AgeClassifier>,
    stage2_reranker: Option<Arc<Stage2Reranker>>,
    rerank_cache: Option<Arc<RerankCorpusCache>>,
    llm_client: LocalLlmClient,
    llm_server: Option<LlamaServerGuard>,
    ai_worker: AiWorkerHandle,
    snapshot_tx: watch::Sender<Arc<UiSnapshot>>,
    state: UiSnapshot,
    event_sinks: Vec<mpsc::Sender<UiTransientEvent>>,
    internal_tx: mpsc::Sender<InternalMsg>,
    internal_rx: mpsc::Receiver<InternalMsg>,
    pool: Vec<u16>,
    last_ai_answer: Option<GroundedAnswer>,
    session_locked_age: Option<AgeGroup>,

    nav_epoch: u64,
    voice_session_id: u64,
    tts_epoch: u64,
    ai_epoch: u64,
    search_epoch: u64,
    next_voice_turn_id: u64,
    pending_loop_rearm: Option<u64>,
    consecutive_silence_timeouts: u8,
    active_voice_task: Option<(JoinHandle<()>, CancellationToken)>,
    active_voice_owner: Option<VoiceCaptureOwner>,
    mic_busy_for_ptt: Arc<AtomicBool>,
    active_tts_task: Option<(JoinHandle<()>, CancellationToken)>,
    active_ai_task: Option<JoinHandle<()>>,
    active_ai_cancel: Option<CancellationToken>,
    listening_entered_at: Option<Instant>,
    prefs_dirty_deadline: Option<tokio::time::Instant>,
    active_content_key: Option<ContentAudioKey>,
    active_tts_model_fingerprint: u64,
    trace_sink: TraceSinkHandle,
    practice_prev_state: Option<PreviousScreenState>,
    practice_epoch: u64,
    active_practice_task: Option<(JoinHandle<()>, CancellationToken)>,
    warmed_practice_keys: Arc<Mutex<std::collections::HashSet<u64>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ContentAudioKey {
    screen: AppScreen,
    kural_number: u16,
    lang: kural_core::Language,
    effective_scholar: Scholar,
    target: kural_core::SpeakTarget,
}

impl BackendController {
    #[allow(clippy::too_many_arguments)]
    fn new(
        config: AppConfig,
        corpus: KuralDb,
        catalog: CorpusCatalog,
        user_state: UserStateStore,
        audio: AudioHandle,
        age_classifier: Arc<AgeClassifier>,
        llm_client: LocalLlmClient,
        llm_server: Option<LlamaServerGuard>,
        ai_worker: AiWorkerHandle,
        snapshot_tx: watch::Sender<Arc<UiSnapshot>>,
        initial_snapshot: Arc<UiSnapshot>,
        initial_event_tx: mpsc::Sender<UiTransientEvent>,
        pool: Vec<u16>,
        active_tts_model_fingerprint: u64,
        trace_sink: TraceSinkHandle,
        mic_busy_for_ptt: Arc<AtomicBool>,
    ) -> Self {
        let (internal_tx, internal_rx) = mpsc::channel(INTERNAL_QUEUE_CAP);
        let stage2_reranker = if config.ai.reranker_enabled && corpus.embeddings_loaded() {
            match Stage2Reranker::try_load_from_models_dir(&config.paths.models_dir) {
                Ok(maybe) => maybe.map(Arc::new),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "Failed loading Stage-2 INT8 reranker; continuing with Stage-1 RRF"
                    );
                    None
                }
            }
        } else {
            None
        };
        let rerank_cache = if stage2_reranker.is_some() {
            RerankCorpusCache::build(&corpus).ok().map(Arc::new)
        } else {
            None
        };
        Self {
            config,
            corpus,
            catalog,
            user_state,
            audio,
            age_classifier,
            stage2_reranker,
            rerank_cache,
            llm_client,
            llm_server,
            ai_worker,
            snapshot_tx,
            state: (*initial_snapshot).clone(),
            event_sinks: vec![initial_event_tx],
            internal_tx,
            internal_rx,
            pool,
            last_ai_answer: None,
            session_locked_age: None,
            nav_epoch: 0,
            voice_session_id: 0,
            tts_epoch: 0,
            ai_epoch: 0,
            search_epoch: 0,
            next_voice_turn_id: 1,
            pending_loop_rearm: None,
            consecutive_silence_timeouts: 0,
            active_voice_task: None,
            active_voice_owner: None,
            mic_busy_for_ptt,
            active_tts_task: None,
            active_ai_task: None,
            active_ai_cancel: None,
            listening_entered_at: None,
            prefs_dirty_deadline: None,
            active_content_key: None,
            active_tts_model_fingerprint,
            trace_sink,
            practice_prev_state: None,
            practice_epoch: 0,
            active_practice_task: None,
            warmed_practice_keys: Arc::new(Mutex::new(std::collections::HashSet::new())),
        }
    }

    fn apply_speech_caps(&mut self, caps: SpeechCapabilities) {
        self.state.system_health.active_stt_loaded = caps.active_stt_loaded;
        self.state.system_health.active_tts_loaded = caps.active_tts_loaded;
        self.active_tts_model_fingerprint = caps.tts_model_fingerprint;
    }

    async fn run(mut self, mut cmd_rx: mpsc::Receiver<ControllerMsg>) {
        let mut audio_state_rx = self.audio.subscribe_state();

        loop {
            let flush_fut = async {
                match self.prefs_dirty_deadline {
                    Some(deadline) => tokio::time::sleep_until(deadline).await,
                    None => std::future::pending::<()>().await,
                }
            };

            tokio::select! {
                maybe_msg = cmd_rx.recv() => {
                    match maybe_msg {
                        Some(ControllerMsg::Command(cmd)) => {
                            self.handle_command(cmd);
                        }
                        Some(ControllerMsg::PttStart) => {
                            self.handle_ptt_start();
                        }
                        Some(ControllerMsg::PttFinish { discard, hold_ms }) => {
                            self.handle_ptt_finish(discard, hold_ms);
                        }
                        Some(ControllerMsg::SimulateStartVoice {
                            pcm_16k,
                            primary_transcript,
                            secondary_transcript,
                        }) => {
                            self.handle_simulate_start_voice(
                                pcm_16k,
                                primary_transcript,
                                secondary_transcript,
                            );
                        }
                        Some(ControllerMsg::AddEventSubscriber(tx)) => {
                            self.event_sinks.push(tx);
                        }
                        Some(ControllerMsg::QueryAdhikaramKurals { adhikaram_id, reply }) => {
                            let corpus = self.corpus.clone();
                            tokio::task::spawn_blocking(move || {
                                let res = corpus
                                    .get_kurals_by_adhikaram(adhikaram_id)
                                    .map_err(BackendError::from);
                                let _ = reply.send(res);
                            });
                        }
                        Some(ControllerMsg::Shutdown(reply)) => {
                            self.cancel_practice_task();
                            self.cancel_active_ai();
                            self.cancel_active_capture();
                            self.cancel_active_tts();
                            self.flush_prefs_now_sync();
                            if let Some(ref mut srv) = self.llm_server {
                                srv.shutdown();
                            }
                            self.trace_sink.shutdown();
                            self.ai_worker.shutdown();
                            let _ = reply.send(());
                            break;
                        }
                        None => {
                            self.flush_prefs_now_sync();
                            if let Some(ref mut srv) = self.llm_server {
                                srv.shutdown();
                            }
                            self.trace_sink.shutdown();
                            self.ai_worker.shutdown();
                            break;
                        }
                    }
                }
                maybe_internal = self.internal_rx.recv() => {
                    if let Some(msg) = maybe_internal {
                        self.handle_internal(msg);
                    }
                }
                changed = audio_state_rx.changed() => {
                    if changed.is_ok() {
                        let new_state = *audio_state_rx.borrow_and_update();
                        if new_state != self.state.audio_state {
                            if new_state == AudioState::Listening {
                                self.listening_entered_at = Some(Instant::now());
                            } else {
                                self.listening_entered_at = None;
                            }
                            self.state.audio_state = new_state;
                            if new_state == AudioState::CapturingSpeech
                                && self.active_voice_task.is_some()
                                && self.state.ai_stage == AiTurnStage::Listening
                            {
                                self.state.ai_stage = AiTurnStage::Capturing;
                            }
                            if new_state == AudioState::PlayingTts
                                && self.state.playback_status == AudioPlaybackStatus::Loading
                            {
                                self.state.playback_status = AudioPlaybackStatus::Playing;
                            }
                            self.state.system_health.audio_ok = self.audio.is_healthy();
                            self.sync_mic_busy();
                            self.publish_snapshot();
                            if new_state == AudioState::Idle
                                && let Some(expected_tts_epoch) = self.pending_loop_rearm.take()
                                && expected_tts_epoch == self.tts_epoch
                                && self.state.voice_to_voice_loop
                                && self.active_tts_task.is_none()
                                && self.active_voice_task.is_none()
                            {
                                let origin =
                                    if matches!(self.state.modal, Some(ModalKind::AiChat { .. })) {
                                        VoiceOrigin::AiChatModal
                                    } else {
                                        VoiceOrigin::Screen
                                    };
                                self.start_voice_command_with_origin(origin);
                            }
                        }
                    }
                }
                () = flush_fut => {
                    self.prefs_dirty_deadline = None;
                    self.flush_prefs_async();
                }
            }
        }
    }

    fn handle_command(&mut self, cmd: BackendCommand) {
        match cmd {
            BackendCommand::SetLanguage(lang) => {
                self.bump_nav_interrupt();
                if self.state.prefs.lang != lang {
                    self.state.prefs.lang = lang;
                    self.flush_prefs_async();
                    self.publish_snapshot();
                    let worker = self.ai_worker.clone();
                    let internal_tx = self.internal_tx.clone();
                    tokio::spawn(async move {
                        match worker.ensure_language(lang).await {
                            Ok(caps) => {
                                let _ =
                                    internal_tx.send(InternalMsg::SpeechCapsUpdated(caps)).await;
                            }
                            Err(err) => {
                                tracing::warn!(%err, %lang, "Failed to switch STT/TTS language");
                            }
                        }
                    });
                    if self.state.screen == AppScreen::Practice {
                        self.sync_practice_ui_language(lang);
                    } else if self.state.screen != AppScreen::Start {
                        self.trigger_auto_playback_for_current_content(false);
                    }
                }
            }
            BackendCommand::SetTheme(theme) if self.state.prefs.theme != theme => {
                self.state.prefs.theme = theme;
                self.flush_prefs_async();
                self.publish_snapshot();
            }
            BackendCommand::SetTheme(_) => {}
            BackendCommand::Navigate(screen) => {
                self.disarm_voice_loop();
                self.cancel_active_ai();
                self.cancel_practice_task();
                self.bump_nav_interrupt();
                self.state.modal = None;
                if screen != AppScreen::Practice {
                    self.state.practice = None;
                    self.practice_prev_state = None;
                }
                match screen {
                    AppScreen::Start => {
                        self.state.screen = AppScreen::Start;
                        self.session_locked_age = None;
                        self.last_ai_answer = None;
                        self.active_content_key = None;
                        self.state.can_replay_tts = false;
                        self.state.playback_status = AudioPlaybackStatus::Idle;
                        self.flush_prefs_async();
                        self.publish_snapshot();
                    }
                    AppScreen::Kids => self.switch_age_screen(AgeGroup::Kids),
                    AppScreen::Youth => self.switch_age_screen(AgeGroup::Youth),
                    AppScreen::Adult => self.switch_age_screen(AgeGroup::Adult),
                    AppScreen::Practice => self.enter_practice_mode(),
                }
            }
            BackendCommand::SelectAge(age) => {
                self.disarm_voice_loop();
                self.cancel_active_ai();
                self.cancel_practice_task();
                self.state.practice = None;
                self.practice_prev_state = None;
                self.bump_nav_interrupt();
                self.state.modal = None;
                self.switch_age_screen(age);
            }
            BackendCommand::OpenModal(kind) => {
                if matches!(kind, ModalKind::AiChat { .. }) {
                    self.last_ai_answer = None;
                } else {
                    self.disarm_voice_loop();
                }
                self.state.modal = Some(kind);
                self.publish_snapshot();
                if matches!(kind, ModalKind::KidsStory | ModalKind::YouthDeepDive) {
                    self.trigger_auto_playback_for_current_content(false);
                }
            }
            BackendCommand::CloseModal if self.state.modal.is_some() => {
                let prev = self.state.modal.take();
                self.cancel_active_ai();
                if matches!(prev, Some(ModalKind::AiChat { .. })) {
                    self.last_ai_answer = None;
                    self.disarm_voice_loop();
                }
                if matches!(prev, Some(ModalKind::KidsStory | ModalKind::AiChat { .. })) {
                    self.cancel_active_tts();
                    self.active_content_key = None;
                    self.state.can_replay_tts = false;
                    self.state.playback_status = if self.state.screen == AppScreen::Start {
                        AudioPlaybackStatus::Idle
                    } else {
                        AudioPlaybackStatus::FallbackReady
                    };
                }
                self.publish_snapshot();
            }
            BackendCommand::CloseModal => {
                self.cancel_active_ai();
                self.publish_snapshot();
            }
            BackendCommand::EnterStartAutoListen => {
                if self.state.screen != AppScreen::Start
                    || self.active_voice_task.is_some()
                    || !self.audio.health().input_ok
                {
                    return;
                }
                self.start_voice_age_detect(true);
            }
            BackendCommand::StartVoiceAgeDetect => self.start_voice_age_detect(false),
            BackendCommand::StartVoiceCommand => {
                self.start_voice_command_with_origin(VoiceOrigin::Screen);
            }
            BackendCommand::StartModalVoiceCommand => {
                self.start_voice_command_with_origin(VoiceOrigin::AiChatModal);
            }
            BackendCommand::CancelVoice => {
                self.disarm_voice_loop();
                self.cancel_active_ai();
                self.bump_nav_interrupt();
                self.publish_snapshot();
            }
            BackendCommand::SubmitTextSearch { query, division_id } => {
                self.run_text_search(query, division_id);
            }
            BackendCommand::OpenKural(num) => {
                if !(1..=1330).contains(&num) {
                    self.emit_event(UiTransientEvent::ErrorToast {
                        message_ta: VOICE_KURAL_RANGE_ERROR.ta.to_string(),
                        message_en: VOICE_KURAL_RANGE_ERROR.en.to_string(),
                    });
                    return;
                }
                self.bump_nav_interrupt();
                self.open_kural_with_pool_fixup(num, true);
            }
            BackendCommand::NextKural => {
                self.bump_nav_interrupt();
                if !self.pool.is_empty() {
                    let next_idx = (self.state.pool_idx + 1) % self.pool.len();
                    let num = self.pool[next_idx];
                    self.open_kural_in_current_pool(num, next_idx, true);
                }
            }
            BackendCommand::PrevKural => {
                self.bump_nav_interrupt();
                if !self.pool.is_empty() {
                    let prev_idx = (self.state.pool_idx + self.pool.len() - 1) % self.pool.len();
                    let num = self.pool[prev_idx];
                    self.open_kural_in_current_pool(num, prev_idx, true);
                }
            }
            BackendCommand::OpenAdhikaram(ad_id) => {
                let Some(ad) = self.catalog.adhikarams.iter().find(|a| a.id == ad_id) else {
                    self.emit_event(UiTransientEvent::ErrorToast {
                        message_ta: VOICE_ADHIKARAM_RANGE_ERROR.ta.to_string(),
                        message_en: VOICE_ADHIKARAM_RANGE_ERROR.en.to_string(),
                    });
                    return;
                };
                let start_num = ad.kural_start;
                self.bump_nav_interrupt();
                self.state.active_filter = None;
                if matches!(self.state.modal, Some(ModalKind::Search { .. })) {
                    self.state.modal = None;
                }
                self.restore_default_pool_and_open(start_num, true);
            }
            BackendCommand::FilterByDivision(div_opt) => match div_opt {
                Some(d) => self.apply_filter(ActiveFilter::Division(d)),
                None => self.clear_filter(),
            },
            BackendCommand::FilterByTag(tag_opt) => match tag_opt {
                Some(t) => self.apply_filter(ActiveFilter::Tag(t)),
                None => self.clear_filter(),
            },
            BackendCommand::FilterByResearchTheme(theme_opt) => match theme_opt {
                Some(rt) => self.apply_filter(ActiveFilter::ResearchTheme(rt)),
                None => self.clear_filter(),
            },
            BackendCommand::ClearFilter => self.clear_filter(),
            BackendCommand::SelectCommentary(scholar) => {
                let prev_effective = self.state.effective_scholar;
                self.state.requested_scholar = scholar;
                self.update_effective_scholar_and_notify(true);
                if self.state.effective_scholar != prev_effective {
                    self.cancel_active_tts();
                    self.active_content_key = None;
                }
                self.publish_snapshot();
                if self.state.screen == AppScreen::Adult {
                    self.trigger_auto_playback_for_current_content(false);
                }
            }
            BackendCommand::SpeakCurrent(target) => {
                // Child Mic -> Listen accidental collision guard (400 ms).
                if self.state.audio_state == AudioState::Listening
                    && let Some(entered) = self.listening_entered_at
                    && entered.elapsed()
                        < Duration::from_millis(self.config.audio.mic_to_listen_guard_ms)
                {
                    return;
                }
                if matches!(
                    self.state.playback_status,
                    AudioPlaybackStatus::Loading
                        | AudioPlaybackStatus::Playing
                        | AudioPlaybackStatus::Replaying
                ) {
                    return;
                }
                self.cancel_active_capture();
                self.cancel_active_tts();
                self.nav_epoch = self.nav_epoch.wrapping_add(1);
                let normalized_target = if self.state.screen == AppScreen::Adult
                    && let kural_core::SpeakTarget::ScholarCommentary(s) = target
                    && (s == self.state.effective_scholar || s == self.state.requested_scholar)
                {
                    kural_core::SpeakTarget::KuralAndMeaning
                } else {
                    target
                };
                let key_target =
                    if let kural_core::SpeakTarget::ScholarCommentary(s) = normalized_target {
                        kural_core::SpeakTarget::ScholarCommentary(resolve_effective_scholar(
                            &self.state.current_kural,
                            s,
                        ))
                    } else {
                        normalized_target
                    };
                self.active_content_key = Some(self.content_audio_key(key_target));
                self.start_speak_target(normalized_target);
            }
            BackendCommand::SpeakCustomText { text, lang, label } => {
                self.speak_custom_text(text, lang, label);
            }
            BackendCommand::ReplayAudio | BackendCommand::ReplayLastTts => {
                self.start_replay_last_tts();
            }
            BackendCommand::ReplayVoiceTurn { turn_id, mode } => {
                self.start_replay_voice_turn(turn_id, mode);
            }
            BackendCommand::SetAutoSpeakText(enabled) => {
                if self.state.prefs.auto_speak_text != enabled
                    || self.state.auto_speak_text != enabled
                {
                    self.state.prefs.auto_speak_text = enabled;
                    self.state.auto_speak_text = enabled;
                    self.flush_prefs_async();
                    self.publish_snapshot();
                }
                let notice = if enabled {
                    AUTO_SPEAK_ON_NOTICE
                } else {
                    AUTO_SPEAK_OFF_NOTICE
                };
                self.emit_event(UiTransientEvent::InfoToast {
                    message_ta: notice.ta.to_string(),
                    message_en: notice.en.to_string(),
                });
            }
            BackendCommand::SetVoiceToVoiceLoop(enabled) => {
                self.set_voice_to_voice_loop(enabled);
            }
            BackendCommand::StopAudio => {
                let was_loop = self.state.voice_to_voice_loop;
                self.disarm_voice_loop();
                self.bump_nav_interrupt();
                self.state.playback_status = if self.state.can_replay_tts {
                    AudioPlaybackStatus::Completed
                } else if self.state.screen != AppScreen::Start {
                    AudioPlaybackStatus::FallbackReady
                } else {
                    AudioPlaybackStatus::Idle
                };
                self.publish_snapshot();
                if was_loop {
                    self.emit_event(UiTransientEvent::InfoToast {
                        message_ta: VOICE_LOOP_OFF_NOTICE.ta.to_string(),
                        message_en: VOICE_LOOP_OFF_NOTICE.en.to_string(),
                    });
                }
            }
            BackendCommand::SetSpeechSpeed(speed) => {
                let snapped = snap_speech_speed(speed);
                if (self.state.prefs.speech_speed - snapped).abs() > 1e-4 {
                    self.state.prefs.speech_speed = snapped;
                    self.flush_prefs_async();
                    self.publish_snapshot();
                }
            }
            BackendCommand::SetMuted(muted) => {
                self.state.prefs.muted = muted;
                let audio = self.audio.clone();
                tokio::spawn(async move {
                    let _ = audio.set_muted(muted).await;
                });
                self.flush_prefs_async();
                self.publish_snapshot();
            }
            BackendCommand::AdjustVolume(delta) if delta.is_finite() => {
                let next_vol = (self.state.prefs.volume + delta).clamp(0.0, 1.0);
                self.state.prefs.volume = next_vol;
                let audio = self.audio.clone();
                tokio::spawn(async move {
                    let _ = audio.set_volume(next_vol).await;
                });
                self.flush_prefs_async();
                self.publish_snapshot();
            }
            BackendCommand::AdjustVolume(_) => {}
            BackendCommand::SubmitKidsGameAnswer {
                kural_number,
                choice_idx,
            } => self.handle_kids_game_answer(kural_number, choice_idx),
            BackendCommand::CompleteKidsStory(kural_number) => {
                self.handle_complete_kids_story(kural_number);
            }
            BackendCommand::SubmitYouthQuizAnswer {
                kural_number,
                choice_idx,
            } => self.handle_youth_quiz_answer(kural_number, choice_idx),
            BackendCommand::ToggleBookmark(kural_number) => {
                self.handle_toggle_bookmark(kural_number);
            }
            BackendCommand::AskAiQuestion { query, seed_kural } => {
                self.run_text_ai_question(query, seed_kural);
            }
            BackendCommand::EnterPractice => self.enter_practice_mode(),
            BackendCommand::ExitPractice => self.exit_practice_to_previous(),
            BackendCommand::PracticeResetAnother => self.reset_practice_another(),
            BackendCommand::PracticeStartMic if self.state.screen == AppScreen::Practice => {
                let max_ms = self.practice_capture_max_ms();
                self.start_practice_capture(
                    CaptureMode::VadCommand {
                        max_duration_ms: max_ms,
                    },
                    VoiceCaptureOwner::UiButton,
                );
            }
            BackendCommand::PracticeStopMic if self.state.screen == AppScreen::Practice => {
                self.audio.finish_capture_nowait();
            }
            BackendCommand::PracticeToggleReciteLang => self.toggle_practice_recite_lang(),
            BackendCommand::PracticeTellStory => self.launch_practice_story(),
            BackendCommand::PracticeSubmitTranscript { transcript } => {
                self.handle_practice_transcript(transcript);
            }
            _ => {}
        }
    }

    fn handle_internal(&mut self, msg: InternalMsg) {
        match msg {
            InternalMsg::SpeechCapsUpdated(caps) => {
                self.apply_speech_caps(caps);
                self.publish_snapshot();
            }
            InternalMsg::StartVoiceAutoRouteDone {
                session_id,
                nav_epoch,
                lang,
                detected_language,
                auto_triggered,
                age_timed_out,
                outcome,
                transcript,
                caps,
            } => {
                self.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                    session_id,
                    nav_epoch,
                    lang,
                    detected_language,
                    auto_triggered,
                    age_timed_out,
                    outcome,
                    transcript,
                    caps,
                });
            }
            InternalMsg::VoiceStageUpdated {
                session_id,
                nav_epoch,
                stage,
            } => {
                if session_id == self.voice_session_id
                    && nav_epoch == self.nav_epoch
                    && self.active_voice_task.is_some()
                {
                    self.state.ai_stage = stage;
                    self.publish_snapshot();
                }
            }
            InternalMsg::AiStageUpdated { target_kind, stage } => {
                let epoch_matches = match target_kind {
                    LlmTurnKind::Voice {
                        session_id,
                        nav_epoch,
                    } => session_id == self.voice_session_id && nav_epoch == self.nav_epoch,
                    LlmTurnKind::Text { ai_epoch } => ai_epoch == self.ai_epoch,
                };
                if epoch_matches && self.active_ai_task.is_some() {
                    self.state.ai_stage = stage;
                    self.publish_snapshot();
                }
            }
            InternalMsg::VoiceCmdTranscribed {
                session_id,
                nav_epoch,
                lang,
                origin,
                is_timeout,
                captured_user_16k,
                transcript,
                caps,
            } => {
                if let Some(c) = caps {
                    self.apply_speech_caps(c);
                }
                if session_id != self.voice_session_id || nav_epoch != self.nav_epoch {
                    tracing::info!(
                        session_id,
                        current_session = self.voice_session_id,
                        nav_epoch,
                        current_nav = self.nav_epoch,
                        "Skipping VoiceAiDone due to navigation/session epoch change"
                    );
                    return;
                }
                self.active_voice_task = None;
                self.active_voice_owner = None;
                self.sync_mic_busy();
                match transcript {
                    Ok(raw) if origin == VoiceOrigin::Practice => {
                        self.state.ai_stage = AiTurnStage::Idle;
                        self.state.pending_ai_query = None;
                        self.handle_practice_transcript(raw);
                    }
                    Ok(raw) => self.route_recognized_voice_with_origin(
                        raw,
                        lang,
                        captured_user_16k,
                        session_id,
                        nav_epoch,
                        origin,
                    ),
                    Err(err_msg) => {
                        self.state.ai_stage = AiTurnStage::Idle;
                        self.state.pending_ai_query = None;
                        if is_timeout && self.state.voice_to_voice_loop {
                            self.consecutive_silence_timeouts =
                                self.consecutive_silence_timeouts.saturating_add(1);
                            if self.consecutive_silence_timeouts
                                >= self.config.audio.voice_loop_max_silence_timeouts
                            {
                                self.disarm_voice_loop();
                                self.publish_snapshot();
                                self.emit_event(UiTransientEvent::InfoToast {
                                    message_ta: VOICE_LOOP_SILENCE_STOP_NOTICE.ta.to_string(),
                                    message_en: VOICE_LOOP_SILENCE_STOP_NOTICE.en.to_string(),
                                });
                            } else {
                                self.publish_snapshot();
                                self.rearm_voice_loop_when_ready(self.tts_epoch);
                            }
                            return;
                        }
                        if self.state.voice_to_voice_loop {
                            self.disarm_voice_loop();
                        }
                        self.publish_snapshot();
                        let audio = self.audio.clone();
                        tokio::spawn(async move {
                            let _ = audio.play_earcon(EarconKind::RetryTone).await;
                        });
                        self.emit_event(UiTransientEvent::ErrorToast {
                            message_ta: err_msg.ta,
                            message_en: err_msg.en,
                        });
                    }
                }
            }
            InternalMsg::VoiceTaskEnded {
                session_id,
                nav_epoch,
            } => {
                if session_id == self.voice_session_id && nav_epoch == self.nav_epoch {
                    self.active_voice_task = None;
                    self.active_voice_owner = None;
                    self.sync_mic_busy();
                }
            }
            InternalMsg::VoiceAiDone {
                session_id,
                nav_epoch,
                turn_id,
                seed_kural,
                lang,
                already_streamed_tts,
                result,
            } => {
                if session_id != self.voice_session_id || nav_epoch != self.nav_epoch {
                    tracing::info!(
                        session_id,
                        current_session = self.voice_session_id,
                        nav_epoch,
                        current_nav = self.nav_epoch,
                        "Skipping VoiceAiDone due to navigation/session epoch change"
                    );
                    return;
                }
                self.active_ai_task = None;
                self.active_ai_cancel = None;
                self.state.ai_stage = AiTurnStage::Idle;
                self.state.pending_ai_query = None;
                match result {
                    Ok(ans) => {
                        let oos = ans.out_of_scope;
                        let spoken_text = if oos {
                            match lang {
                                kural_core::Language::Tamil => OOS_VOICE_TTS_REFUSAL.ta.to_string(),
                                kural_core::Language::English => {
                                    OOS_VOICE_TTS_REFUSAL.en.to_string()
                                }
                            }
                        } else {
                            let primary = match lang {
                                kural_core::Language::Tamil => ans.answer_ta.trim(),
                                kural_core::Language::English => ans.answer_en.trim(),
                            };
                            if !primary.is_empty() {
                                primary.to_string()
                            } else if !ans.answer_en.trim().is_empty() {
                                ans.answer_en.trim().to_string()
                            } else {
                                ans.answer_ta.trim().to_string()
                            }
                        };
                        let cited_nums: Vec<u16> =
                            ans.cited_kurals.iter().map(|k| k.kural.number).collect();
                        if let Some(tid) = turn_id
                            && let Some(turn) = self
                                .state
                                .recent_voice_turns
                                .iter_mut()
                                .find(|t| t.id == tid)
                        {
                            turn.ai_text = spoken_text.clone();
                            turn.cited_kurals = cited_nums.clone();
                        }
                        self.last_ai_answer = Some(ans.clone());
                        let existing_seed = match self.state.modal {
                            Some(ModalKind::AiChat { seed_kural: s }) => s,
                            _ => None,
                        };
                        let modal_seed =
                            cited_nums.first().copied().or(seed_kural).or(existing_seed);
                        self.state.modal = Some(ModalKind::AiChat {
                            seed_kural: modal_seed,
                        });
                        self.sync_screen_and_modal_to_cited(&cited_nums);
                        self.publish_snapshot();
                        self.emit_event(UiTransientEvent::AiAnswerReady(ans));
                        if !already_streamed_tts {
                            let spoken_lang = detect_text_language(&spoken_text, lang);
                            self.speak_raw_chunks(
                                vec![spoken_text],
                                spoken_lang,
                                kural_core::SpeakTarget::AiAnswer,
                                4,
                                turn_id,
                                self.state.voice_to_voice_loop,
                            );
                        }
                    }
                    Err(err) => {
                        if self.state.voice_to_voice_loop {
                            self.disarm_voice_loop();
                        }
                        self.publish_snapshot();
                        self.emit_event(UiTransientEvent::ErrorToast {
                            message_ta: err.ta,
                            message_en: err.en,
                        });
                    }
                }
            }
            InternalMsg::TextAiDone {
                ai_epoch,
                query,
                turn_id,
                already_streamed_tts,
                result,
            } => {
                if ai_epoch != self.ai_epoch {
                    tracing::info!(
                        ai_epoch,
                        current_ai = self.ai_epoch,
                        "Skipping TextAiDone because a newer question superseded it"
                    );
                    return;
                }
                self.active_ai_task = None;
                self.active_ai_cancel = None;
                self.state.ai_stage = AiTurnStage::Idle;
                self.state.pending_ai_query = None;
                match result {
                    Ok(ans) => {
                        let cited_nums: Vec<u16> =
                            ans.cited_kurals.iter().map(|k| k.kural.number).collect();
                        self.last_ai_answer = Some(ans.clone());
                        self.sync_screen_and_modal_to_cited(&cited_nums);
                        let lang = self.state.prefs.lang;
                        let primary = match lang {
                            kural_core::Language::Tamil => ans.answer_ta.trim(),
                            kural_core::Language::English => ans.answer_en.trim(),
                        };
                        let text = if !primary.is_empty() {
                            primary.to_string()
                        } else if !ans.answer_en.trim().is_empty() {
                            ans.answer_en.trim().to_string()
                        } else {
                            ans.answer_ta.trim().to_string()
                        };
                        let spoken_lang = detect_text_language(&text, lang);
                        if let Some(tid) = turn_id
                            && let Some(turn) = self
                                .state
                                .recent_voice_turns
                                .iter_mut()
                                .find(|t| t.id == tid)
                        {
                            turn.ai_text = text.clone();
                            turn.lang = spoken_lang;
                            turn.cited_kurals = cited_nums.clone();
                        }
                        if self.state.prefs.auto_speak_text && !ans.out_of_scope {
                            if !text.is_empty() {
                                let tid = turn_id.unwrap_or_else(|| {
                                    let id = self.next_voice_turn_id;
                                    self.next_voice_turn_id =
                                        self.next_voice_turn_id.saturating_add(1);
                                    id
                                });
                                if !self.state.recent_voice_turns.iter().any(|t| t.id == tid) {
                                    self.state.recent_voice_turns.push(VoiceTurnSummary {
                                        id: tid,
                                        user_text: query.trim().to_string(),
                                        ai_text: text.clone(),
                                        lang: spoken_lang,
                                        has_user_audio: false,
                                        has_ai_audio: false,
                                        cited_kurals: cited_nums,
                                    });
                                    while self.state.recent_voice_turns.len() > MAX_VOICE_TURNS {
                                        self.state.recent_voice_turns.remove(0);
                                    }
                                    self.state.can_replay_voice_turn = self
                                        .state
                                        .recent_voice_turns
                                        .iter()
                                        .any(|t| t.has_user_audio || t.has_ai_audio);
                                }
                                self.pending_loop_rearm = None;
                                if !already_streamed_tts {
                                    self.cancel_active_capture();
                                    self.nav_epoch = self.nav_epoch.wrapping_add(1);
                                    self.state.active_replay_label = None;
                                    self.speak_raw_chunks(
                                        vec![text],
                                        spoken_lang,
                                        kural_core::SpeakTarget::AiAnswer,
                                        4,
                                        Some(tid),
                                        false,
                                    );
                                } else {
                                    self.publish_snapshot();
                                }
                            } else {
                                self.state.can_replay_tts = false;
                                self.state.playback_status = AudioPlaybackStatus::FallbackReady;
                                self.publish_snapshot();
                            }
                        } else {
                            if !ans.out_of_scope {
                                self.state.can_replay_tts = false;
                                self.state.playback_status = AudioPlaybackStatus::FallbackReady;
                            }
                            self.publish_snapshot();
                        }
                        self.emit_event(UiTransientEvent::AiAnswerReady(ans));
                    }
                    Err(err) => {
                        self.publish_snapshot();
                        self.emit_event(UiTransientEvent::ErrorToast {
                            message_ta: err.ta,
                            message_en: err.en,
                        });
                    }
                }
            }
            InternalMsg::SearchDone {
                search_epoch,
                result,
            } => {
                if search_epoch != self.search_epoch {
                    return;
                }
                match result {
                    Ok(outcome) => self.emit_event(UiTransientEvent::SearchResultsReady(outcome)),
                    Err(err) => self.emit_event(UiTransientEvent::ErrorToast {
                        message_ta: "தேடல் பிழை ஏற்பட்டது. மீண்டும் முயற்சிக்கவும்.".to_string(),
                        message_en: format!("Search failed: {err}"),
                    }),
                }
            }
            InternalMsg::TtsFinished {
                tts_epoch,
                nav_epoch,
                target,
                kural_number,
                voice_turn_id,
                has_saved_audio,
                voice_loop_rearm,
                ok,
                error_msg,
            } => {
                if tts_epoch != self.tts_epoch || nav_epoch != self.nav_epoch {
                    return;
                }
                self.active_tts_task = None;
                self.state.active_replay_label = None;
                if ok {
                    if has_saved_audio {
                        self.state.has_replay_clip = true;
                        self.state.can_replay_tts = true;
                    }
                    if let Some(tid) = voice_turn_id
                        && has_saved_audio
                        && let Some(turn) = self
                            .state
                            .recent_voice_turns
                            .iter_mut()
                            .find(|t| t.id == tid)
                    {
                        turn.has_ai_audio = true;
                        self.state.can_replay_voice_turn = true;
                    }
                    self.state.playback_status = if self.state.can_replay_tts {
                        AudioPlaybackStatus::Completed
                    } else if self.state.screen != AppScreen::Start {
                        AudioPlaybackStatus::FallbackReady
                    } else {
                        AudioPlaybackStatus::Idle
                    };
                    self.publish_snapshot();
                    if matches!(target, kural_core::SpeakTarget::KuttyStory) {
                        self.handle_complete_kids_story(kural_number);
                    }
                    if voice_loop_rearm && self.state.voice_to_voice_loop {
                        self.rearm_voice_loop_when_ready(tts_epoch);
                    }
                } else {
                    self.state.playback_status = if self.state.can_replay_tts {
                        AudioPlaybackStatus::Completed
                    } else if self.state.screen != AppScreen::Start {
                        AudioPlaybackStatus::FallbackReady
                    } else {
                        AudioPlaybackStatus::Idle
                    };
                    self.publish_snapshot();
                    if let Some(msg) = error_msg {
                        self.emit_event(UiTransientEvent::ErrorToast {
                            message_ta: msg.ta,
                            message_en: msg.en,
                        });
                    }
                }
            }
            InternalMsg::PracticePromptDone {
                practice_epoch,
                next,
            } => {
                self.handle_practice_prompt_done(practice_epoch, next);
            }
            InternalMsg::PracticeFeedbackDone { practice_epoch } => {
                self.handle_practice_feedback_done(practice_epoch);
            }
            InternalMsg::PracticeStoryDone { practice_epoch } => {
                self.handle_practice_story_done(practice_epoch);
            }
        }
    }

    fn bump_nav_interrupt(&mut self) {
        self.nav_epoch = self.nav_epoch.wrapping_add(1);
        self.pending_loop_rearm = None;
        self.state.active_replay_label = None;
        self.cancel_active_capture();
        self.cancel_active_tts();
    }

    fn cancel_active_capture(&mut self) {
        self.voice_session_id = self.voice_session_id.wrapping_add(1);
        if let Some((handle, token)) = self.active_voice_task.take() {
            token.cancel();
            handle.abort();
        }
        self.active_voice_owner = None;
        self.sync_mic_busy();
        self.audio.cancel_capture_nowait();
    }

    fn sync_mic_busy(&self) {
        let busy = self.active_voice_task.is_some()
            || matches!(
                self.state.audio_state,
                AudioState::Listening | AudioState::CapturingSpeech | AudioState::Processing
            );
        self.mic_busy_for_ptt.store(busy, Ordering::Release);
    }

    fn handle_ptt_start(&mut self) {
        let bcm_pin = self.config.audio.gpio_button_pin;
        let physical_pin = crate::gpio_button::physical_header_pin(bcm_pin);
        if self.active_voice_task.is_some()
            || matches!(
                self.state.audio_state,
                AudioState::Listening | AudioState::CapturingSpeech | AudioState::Processing
            )
        {
            tracing::info!(
                bcm_pin,
                ?physical_pin,
                owner = ?self.active_voice_owner,
                audio_state = ?self.state.audio_state,
                screen = ?self.state.screen,
                "Ignoring GPIO push-to-talk press while Input Way #1 or voice task owns mic"
            );
            self.sync_mic_busy();
            return;
        }
        self.cancel_active_tts();
        self.disarm_voice_loop();
        let max_duration_ms =
            (self.config.audio.gpio_max_hold_secs.clamp(1, 300) as u32).saturating_mul(1000);
        let mode = CaptureMode::PushToTalk { max_duration_ms };
        tracing::info!(
            bcm_pin,
            ?physical_pin,
            screen = ?self.state.screen,
            modal = ?self.state.modal,
            max_duration_ms,
            "GPIO push-to-talk starting mic capture"
        );
        if self.state.screen == AppScreen::Start {
            self.start_voice_age_detect_with_mode(false, mode, VoiceCaptureOwner::GpioPtt);
        } else if self.state.screen == AppScreen::Practice {
            self.start_practice_capture(mode, VoiceCaptureOwner::GpioPtt);
        } else {
            let origin = if matches!(self.state.modal, Some(ModalKind::AiChat { .. })) {
                VoiceOrigin::AiChatModal
            } else {
                VoiceOrigin::Screen
            };
            self.start_voice_command_with_mode(mode, VoiceCaptureOwner::GpioPtt, origin);
        }
    }

    fn handle_ptt_finish(&mut self, discard: bool, hold_ms: u64) {
        let bcm_pin = self.config.audio.gpio_button_pin;
        let physical_pin = crate::gpio_button::physical_header_pin(bcm_pin);
        if self.active_voice_owner != Some(VoiceCaptureOwner::GpioPtt) {
            tracing::debug!(
                bcm_pin,
                ?physical_pin,
                owner = ?self.active_voice_owner,
                discard,
                hold_ms,
                "Ignoring GPIO push-to-talk release because GPIO PTT does not own mic"
            );
            return;
        }
        if discard {
            tracing::info!(
                bcm_pin,
                ?physical_pin,
                hold_ms,
                screen = ?self.state.screen,
                "GPIO push-to-talk discarded short tap -> cancelled mic capture"
            );
            self.cancel_active_capture();
            self.publish_snapshot();
            return;
        }
        tracing::info!(
            bcm_pin,
            ?physical_pin,
            hold_ms,
            screen = ?self.state.screen,
            modal = ?self.state.modal,
            "GPIO push-to-talk stopping mic capture -> submitting speech"
        );
        self.audio.finish_capture_nowait();
    }

    fn cancel_active_ai(&mut self) {
        self.ai_epoch = self.ai_epoch.wrapping_add(1);
        if let Some(token) = self.active_ai_cancel.take() {
            token.cancel();
        }
        if let Some(handle) = self.active_ai_task.take() {
            handle.abort();
        }
        self.state.ai_stage = AiTurnStage::Idle;
        self.state.pending_ai_query = None;
    }

    fn cancel_active_tts(&mut self) {
        self.tts_epoch = self.tts_epoch.wrapping_add(1);
        if let Some((handle, token)) = self.active_tts_task.take() {
            token.cancel();
            handle.abort();
        }
        self.audio.stop_playback_nowait();
    }

    fn switch_age_screen(&mut self, age: AgeGroup) {
        self.session_locked_age = Some(age);
        self.state.screen = AppScreen::from(age);
        self.state.modal = None;
        self.last_ai_answer = None;
        self.state.prefs.default_age = age;
        self.state.active_filter = None;

        let target_num = self.state.prefs.last_kural_for(age);
        let kids_only = age == AgeGroup::Kids;
        let pool = default_pool_or_fallback(&self.corpus, self.state.screen, target_num)
            .unwrap_or_else(|_| (1..=1330).collect());
        self.pool = pool;

        let open_num = if self.pool.contains(&target_num) {
            target_num
        } else {
            self.pool.first().copied().unwrap_or(1)
        };
        let _ = kids_only;
        if let Ok(full) = self.corpus.get_kural_full(open_num) {
            self.state.current_kural = full;
            self.state.pool_len = self.pool.len();
            self.state.pool_idx = find_kural_idx(&self.pool, open_num);
            self.state.prefs.set_last_kural_for(age, open_num);
            self.update_effective_scholar_and_notify(self.state.screen == AppScreen::Adult);
        }
        self.flush_prefs_async();
        self.publish_snapshot();
        self.trigger_auto_playback_for_current_content(false);
    }

    fn sync_screen_and_modal_to_cited(&mut self, cited_kurals: &[u16]) {
        let Some(&num) = cited_kurals.first() else {
            return;
        };
        if !(1..=1330).contains(&num) {
            return;
        }
        if self.state.screen == AppScreen::Kids && num > 1080 {
            return;
        }
        if self.state.current_kural.kural.number != num {
            self.open_kural_with_pool_fixup(num, false);
        }
        if let Some(ModalKind::AiChat { seed_kural }) = &mut self.state.modal {
            *seed_kural = Some(num);
        }
    }

    fn open_kural_with_pool_fixup(&mut self, num: u16, speak_after: bool) {
        if let Some(pos) = self.pool.iter().position(|&n| n == num) {
            self.open_kural_in_current_pool(num, pos, speak_after);
            return;
        }
        self.state.active_filter = None;
        self.restore_default_pool_and_open(num, speak_after);
    }

    fn restore_default_pool_and_open(&mut self, num: u16, speak_after: bool) {
        let mut pool = default_pool_or_fallback(&self.corpus, self.state.screen, num)
            .unwrap_or_else(|_| (1..=1330).collect());
        if !pool.contains(&num) {
            pool = if self.state.screen == AppScreen::Kids && num <= 1080 {
                (1..=1080).collect()
            } else {
                (1..=1330).collect()
            };
        }
        self.pool = pool;
        let idx = find_kural_idx(&self.pool, num);
        self.open_kural_in_current_pool(num, idx, speak_after);
    }

    fn open_kural_in_current_pool(&mut self, num: u16, idx: usize, speak_after: bool) {
        match self.corpus.get_kural_full(num) {
            Ok(full) => {
                self.state.current_kural = full;
                self.state.pool_len = self.pool.len();
                self.state.pool_idx = idx;
                let active_age =
                    active_age_for_screen(self.state.screen, self.state.prefs.default_age);
                self.state.prefs.set_last_kural_for(active_age, num);
                self.schedule_prefs_debounce();
                self.update_effective_scholar_and_notify(self.state.screen == AppScreen::Adult);
                self.publish_snapshot();
                if speak_after {
                    self.trigger_auto_playback_for_current_content(false);
                }
            }
            Err(err) => {
                self.emit_event(UiTransientEvent::ErrorToast {
                    message_ta: format!("குறள் #{num} ஏற்ற முடியவில்லை."),
                    message_en: format!("Unable to load Kural #{num}: {err}"),
                });
            }
        }
    }

    fn force_speak_kural_and_meaning(&mut self) {
        let target = kural_core::SpeakTarget::KuralAndMeaning;
        self.active_content_key = Some(self.content_audio_key(target));
        self.state.can_replay_tts = false;
        self.state.playback_status = AudioPlaybackStatus::Loading;
        self.publish_snapshot();
        self.start_speak_target(target);
    }

    fn apply_filter(&mut self, filter: ActiveFilter) {
        self.bump_nav_interrupt();
        let kids_only = self.state.screen == AppScreen::Kids;
        let mut pool = self
            .corpus
            .get_pool_numbers_for_filter(Some(&filter), kids_only)
            .unwrap_or_default();
        if pool.is_empty() && kids_only {
            pool = self
                .corpus
                .get_pool_numbers_for_filter(Some(&filter), false)
                .unwrap_or_default();
        }
        if pool.is_empty() {
            self.emit_event(UiTransientEvent::InfoToast {
                message_ta: "இந்த வடிகட்டியில் குறள்கள் இல்லை.".to_string(),
                message_en: "No Kurals matched this filter.".to_string(),
            });
            return;
        }
        self.pool = pool;
        self.state.active_filter = Some(filter);
        let first = self.pool[0];
        self.open_kural_in_current_pool(first, 0, true);
    }

    fn clear_filter(&mut self) {
        self.bump_nav_interrupt();
        self.state.active_filter = None;
        let current_num = self.state.current_kural.kural.number;
        let kids_only = self.state.screen == AppScreen::Kids;
        let mut pool = self
            .corpus
            .get_pool_numbers_for_filter(None, kids_only)
            .unwrap_or_else(|_| (1..=1330).collect());
        let open_num = if pool.contains(&current_num) {
            current_num
        } else if !kids_only {
            pool = (1..=1330).collect();
            current_num
        } else {
            pool.first().copied().unwrap_or(1)
        };
        self.pool = pool;
        let idx = find_kural_idx(&self.pool, open_num);
        if open_num == self.state.current_kural.kural.number {
            self.state.pool_len = self.pool.len();
            self.state.pool_idx = idx;
            self.publish_snapshot();
        } else {
            self.open_kural_in_current_pool(open_num, idx, true);
        }
    }

    fn update_effective_scholar_and_notify(&mut self, notify: bool) {
        let req = self.state.requested_scholar;
        let eff = resolve_effective_scholar(&self.state.current_kural, req);
        self.state.effective_scholar = eff;
        if notify && req == Scholar::Parimel && eff != Scholar::Parimel {
            self.publish_snapshot();
            self.emit_event(UiTransientEvent::CommentaryFallbackNotice {
                requested: req,
                effective: eff,
                notice_ta: PARIMEL_FALLBACK_NOTICE.ta.to_string(),
                notice_en: PARIMEL_FALLBACK_NOTICE.en.to_string(),
            });
        }
    }

    fn start_voice_age_detect(&mut self, auto_triggered: bool) {
        let max_duration_ms = self.config.audio.max_command_duration_ms;
        self.start_voice_age_detect_with_mode(
            auto_triggered,
            CaptureMode::VadCommand { max_duration_ms },
            VoiceCaptureOwner::UiButton,
        );
    }

    fn start_voice_age_detect_with_mode(
        &mut self,
        auto_triggered: bool,
        capture_mode: CaptureMode,
        owner: VoiceCaptureOwner,
    ) {
        self.cancel_active_tts();
        self.cancel_active_capture();
        self.nav_epoch = self.nav_epoch.wrapping_add(1);
        let session_id = self.voice_session_id;
        let nav_epoch = self.nav_epoch;
        let lang = self.state.prefs.lang;

        let capture_fut = self.audio.start_capture_queued(capture_mode);
        let clf = self.age_classifier.clone();
        let inference_timeout = Duration::from_millis(self.config.ai.inference_timeout_ms);
        let ai_worker = self.ai_worker.clone();
        let internal_tx = self.internal_tx.clone();
        let cancel = CancellationToken::new();
        let task_cancel = cancel.clone();

        let handle = tokio::spawn(async move {
            let mut task_guard =
                VoiceTaskGuard::new(&internal_tx, session_id, nav_epoch, &task_cancel);
            let captured = match capture_fut.await {
                Ok(c) => c,
                Err(AudioError::Cancelled | AudioError::CaptureInProgress) => return,
                Err(AudioError::Timeout) => {
                    if task_cancel.is_cancelled() {
                        return;
                    }
                    task_guard.disarm();
                    let _ = internal_tx
                        .send(InternalMsg::StartVoiceAutoRouteDone {
                            session_id,
                            nav_epoch,
                            lang,
                            detected_language: None,
                            auto_triggered,
                            age_timed_out: false,
                            outcome: AgeOutcome::Retry(RetryReason::TooShort),
                            transcript: None,
                            caps: None,
                        })
                        .await;
                    return;
                }
                Err(AudioError::DeviceUnavailable(_)) => {
                    if auto_triggered || task_cancel.is_cancelled() {
                        return;
                    }
                    task_guard.disarm();
                    let _ = internal_tx
                        .send(InternalMsg::StartVoiceAutoRouteDone {
                            session_id,
                            nav_epoch,
                            lang,
                            detected_language: None,
                            auto_triggered,
                            age_timed_out: false,
                            outcome: AgeOutcome::Retry(RetryReason::HardwareUnavailable),
                            transcript: None,
                            caps: None,
                        })
                        .await;
                    return;
                }
                Err(err) => {
                    tracing::warn!(%err, "Voice age capture error");
                    if auto_triggered || task_cancel.is_cancelled() {
                        return;
                    }
                    task_guard.disarm();
                    let _ = internal_tx
                        .send(InternalMsg::StartVoiceAutoRouteDone {
                            session_id,
                            nav_epoch,
                            lang,
                            detected_language: None,
                            auto_triggered,
                            age_timed_out: false,
                            outcome: AgeOutcome::Retry(RetryReason::TooShort),
                            transcript: None,
                            caps: None,
                        })
                        .await;
                    return;
                }
            };

            if task_cancel.is_cancelled() {
                return;
            }

            let mut age_timed_out = false;
            let (outcome, samples_16k) = match tokio::time::timeout(
                inference_timeout,
                tokio::task::spawn_blocking(move || {
                    let report = clf.classify_with_diagnostics(&captured);
                    let (
                        f0_median,
                        f0_iqr,
                        f1_hz,
                        f2_hz,
                        f3_hz,
                        vtl_cm,
                        formant_dispersion_hz,
                        formant_frames_used,
                    ) = match report.features.as_ref() {
                        Some(f) => (
                            f.f0_median,
                            f.f0_iqr,
                            f.f1_hz,
                            f.f2_hz,
                            f.f3_hz,
                            f.vtl_cm,
                            f.formant_dispersion_hz,
                            f.formant_frames_used,
                        ),
                        None => (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0),
                    };
                    let (predicted_tier, confidence, low_confidence) = match &report.outcome {
                        AgeOutcome::Detected(det) => {
                            (Some(det.age), det.confidence, det.low_confidence)
                        }
                        AgeOutcome::Retry(_) => (None, 0.0, false),
                    };
                    tracing::info!(
                        voiced_ms = captured.voiced_ms,
                        snr_db = captured.snr_db,
                        rms_level = captured.rms_level,
                        f0_median,
                        f0_iqr,
                        f1_hz,
                        f2_hz,
                        f3_hz,
                        vtl_cm,
                        formant_dispersion_hz,
                        formant_frames_used,
                        prob_kids = report.class_probs[0],
                        prob_youth = report.class_probs[1],
                        prob_adult = report.class_probs[2],
                        confidence,
                        confidence_margin = report.confidence_margin,
                        low_confidence,
                        ?predicted_tier,
                        outcome = ?report.outcome,
                        "Start-screen acoustic age classification completed"
                    );
                    (report.outcome, captured.samples_16k)
                }),
            )
            .await
            {
                Ok(Ok(pair)) => pair,
                Ok(Err(join_err)) => {
                    tracing::warn!(%join_err, "Voice age classifier task failed");
                    (AgeOutcome::Retry(RetryReason::TooShort), Vec::new())
                }
                Err(_) => {
                    age_timed_out = true;
                    tracing::warn!(
                        timeout_ms = inference_timeout.as_millis() as u64,
                        "Voice age classifier timed out"
                    );
                    (AgeOutcome::Retry(RetryReason::TooShort), Vec::new())
                }
            };

            if task_cancel.is_cancelled() {
                return;
            }

            let mut primary_txt: Option<String> = None;
            let mut caps: Option<SpeechCapabilities> = None;
            let samples_for_alt = samples_16k.clone();
            if !samples_16k.is_empty()
                && !task_cancel.is_cancelled()
                && let Ok((txt, c)) = ai_worker.transcribe(samples_16k, lang).await
            {
                let trimmed = txt.trim();
                if !trimmed.is_empty() {
                    primary_txt = Some(trimmed.to_string());
                }
                caps = Some(c);
            }

            let primary_det = primary_txt
                .as_deref()
                .map(|t| detect_spoken_language_from_text(t, lang));
            let skip_secondary = matches!(
                primary_det,
                Some(det) if det.source == LanguageDetectSource::ExplicitKeyword && det.language == lang
            );
            let secondary_txt =
                if !skip_secondary && !samples_for_alt.is_empty() && !task_cancel.is_cancelled() {
                    let alt_lang = match lang {
                        kural_core::Language::Tamil => kural_core::Language::English,
                        kural_core::Language::English => kural_core::Language::Tamil,
                    };
                    ai_worker
                        .transcribe_secondary(samples_for_alt, alt_lang)
                        .await
                        .ok()
                        .flatten()
                } else {
                    None
                };

            let resolution = resolve_start_spoken_language(
                primary_txt.as_deref(),
                secondary_txt.as_deref(),
                lang,
            );
            tracing::info!(
                active_lang = %lang,
                detected_lang = %resolution.detected.language,
                detect_source = ?resolution.detected.source,
                detect_confidence = resolution.detected.confidence,
                primary_transcript = ?primary_txt,
                secondary_transcript = ?secondary_txt,
                chosen_transcript = ?resolution.chosen_transcript,
                "Start-screen spoken language detection completed"
            );

            if task_cancel.is_cancelled() {
                return;
            }
            task_guard.disarm();
            let _ = internal_tx
                .send(InternalMsg::StartVoiceAutoRouteDone {
                    session_id,
                    nav_epoch,
                    lang: resolution.detected.language,
                    detected_language: Some(resolution.detected),
                    auto_triggered,
                    age_timed_out,
                    outcome,
                    transcript: resolution.chosen_transcript,
                    caps,
                })
                .await;
        });

        self.active_voice_task = Some((handle, cancel));
        self.active_voice_owner = Some(owner);
        self.sync_mic_busy();
    }

    fn apply_auto_detected_language(&mut self, target_lang: kural_core::Language) {
        if self.state.prefs.lang == target_lang {
            return;
        }
        self.state.prefs.lang = target_lang;
        tracing::info!(
            %target_lang,
            "Auto-switched app language from start-screen speech"
        );
        let worker = self.ai_worker.clone();
        let internal_tx = self.internal_tx.clone();
        tokio::spawn(async move {
            match worker.ensure_language(target_lang).await {
                Ok(caps) => {
                    let _ = internal_tx.send(InternalMsg::SpeechCapsUpdated(caps)).await;
                }
                Err(err) => {
                    tracing::warn!(%err, %target_lang, "Failed to switch STT/TTS language");
                }
            }
        });
    }

    fn handle_simulate_start_voice(
        &mut self,
        pcm_16k: Vec<f32>,
        primary_transcript: Option<String>,
        secondary_transcript: Option<String>,
    ) {
        let voiced_ms = ((pcm_16k.len() * 1000) / 16_000) as u32;
        let rms = if pcm_16k.is_empty() {
            0.0
        } else {
            (pcm_16k.iter().map(|&s| s * s).sum::<f32>() / pcm_16k.len() as f32).sqrt()
        };
        let captured = CapturedAudio {
            speech_only_16k: pcm_16k.clone(),
            samples_16k: pcm_16k,
            pre_roll_noise_16k: vec![0.0; 3200],
            voiced_ms,
            snr_db: 28.0,
            clipping_ratio: 0.0,
            rms_level: rms,
        };
        let report = self.age_classifier.classify_with_diagnostics(&captured);
        let resolution = resolve_start_spoken_language(
            primary_transcript.as_deref(),
            secondary_transcript.as_deref(),
            self.state.prefs.lang,
        );
        self.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
            session_id: self.voice_session_id,
            nav_epoch: self.nav_epoch,
            lang: resolution.detected.language,
            detected_language: Some(resolution.detected),
            auto_triggered: false,
            age_timed_out: false,
            outcome: report.outcome,
            transcript: resolution.chosen_transcript,
            caps: None,
        });
    }

    fn handle_start_voice_auto_route_done(&mut self, data: StartVoiceAutoRouteData) {
        if data.session_id != self.voice_session_id || data.nav_epoch != self.nav_epoch {
            return;
        }
        self.active_voice_task = None;
        self.active_voice_owner = None;
        self.sync_mic_busy();
        if self.state.screen != AppScreen::Start {
            return;
        }
        if let Some(c) = data.caps {
            self.apply_speech_caps(c);
        }

        let resolved_lang = data.detected_language.unwrap_or_else(|| {
            data.transcript
                .as_deref()
                .map(|t| detect_spoken_language_from_text(t, self.state.prefs.lang))
                .unwrap_or(DetectedSpokenLanguage {
                    language: data.lang,
                    source: LanguageDetectSource::Fallback,
                    confidence: 0.5,
                })
        });

        let is_confident_non_fallback = matches!(
            resolved_lang.source,
            LanguageDetectSource::ExplicitKeyword
                | LanguageDetectSource::ScriptDominance
                | LanguageDetectSource::LexicalPhonetic
        ) || (resolved_lang.source
            == LanguageDetectSource::BilingualSttCompare
            && resolved_lang.confidence >= 0.80);

        let Some(target_age) = resolve_session_gated_age_route(
            &data.outcome,
            data.transcript.as_deref(),
            self.session_locked_age,
        ) else {
            if is_confident_non_fallback && resolved_lang.language != self.state.prefs.lang {
                self.apply_auto_detected_language(resolved_lang.language);
                self.flush_prefs_async();
                self.publish_snapshot();
            } else if data.caps.is_some() {
                self.publish_snapshot();
            }
            if !data.auto_triggered {
                self.audio.play_earcon_nowait(EarconKind::RetryTone);
                if data.age_timed_out {
                    let msg = ai_inference_timeout_msg(self.config.ai.inference_timeout_ms);
                    self.emit_event(UiTransientEvent::ErrorToast {
                        message_ta: msg.ta,
                        message_en: msg.en,
                    });
                } else {
                    match &data.outcome {
                        AgeOutcome::Detected(_) => {
                            self.emit_event(UiTransientEvent::InfoToast {
                                message_ta: "குரல் வயது உறுதியாகவில்லை — மீண்டும் தெளிவாகப் பேசுங்கள் அல்லது கீழே உள்ள வயது அட்டையைத் தட்டவும்.".to_string(),
                                message_en: "Voice age uncertain — please speak clearly again or tap your age card below.".to_string(),
                            });
                        }
                        AgeOutcome::Retry(RetryReason::TooShort) => {
                            let msg = retry_copy(RetryReason::TooShort);
                            self.emit_event(UiTransientEvent::InfoToast {
                                message_ta: msg.ta.to_string(),
                                message_en: msg.en.to_string(),
                            });
                        }
                        AgeOutcome::Retry(reason) => {
                            let msg = retry_copy(*reason);
                            self.emit_event(UiTransientEvent::InfoToast {
                                message_ta: msg.ta.to_string(),
                                message_en: msg.en.to_string(),
                            });
                        }
                    }
                }
            }
            self.emit_event(UiTransientEvent::AgeResult(data.outcome));
            return;
        };

        self.apply_auto_detected_language(resolved_lang.language);

        let effective_outcome = match data.outcome {
            AgeOutcome::Detected(mut det) => {
                if det.age != target_age {
                    det.age = target_age;
                    det.confidence = det.confidence.max(0.95);
                    det.low_confidence = false;
                }
                AgeOutcome::Detected(det)
            }
            AgeOutcome::Retry(_) => AgeOutcome::Detected(AgeDetection {
                age: target_age,
                confidence: 1.0,
                low_confidence: false,
                f0_hz: 0.0,
                formant_dispersion_hz: 0.0,
                vtl_cm: 0.0,
                latency_ms: 0,
            }),
        };

        self.audio.play_earcon_nowait(EarconKind::CmdRecognized);
        self.emit_event(UiTransientEvent::AgeResult(effective_outcome));

        let opened_copy = match target_age {
            AgeGroup::Kids => AGE_MODE_OPENED_KIDS,
            AgeGroup::Youth => AGE_MODE_OPENED_YOUTH,
            AgeGroup::Adult => AGE_MODE_OPENED_ADULT,
        };
        self.emit_event(UiTransientEvent::InfoToast {
            message_ta: opened_copy.ta.to_string(),
            message_en: opened_copy.en.to_string(),
        });

        self.switch_age_screen(target_age);

        let ctx = RouterContext {
            screen: self.state.screen,
            modal: self.state.modal,
            active_kural: self.state.current_kural.kural.number,
            active_scholar: self.state.effective_scholar,
            speech_speed: self.state.prefs.speech_speed,
            muted: self.state.prefs.muted,
        };

        if let Some(cmd) =
            extract_opening_followup_command(data.transcript.as_deref(), self.state.prefs.lang, ctx)
        {
            match cmd {
                BackendCommand::OpenKural(_)
                | BackendCommand::OpenAdhikaram(_)
                | BackendCommand::OpenModal(ModalKind::AiChat { .. }) => {
                    self.handle_command(cmd);
                }
                _ => {}
            }
        }
    }

    fn start_voice_command(&mut self) {
        let origin = if matches!(self.state.modal, Some(ModalKind::AiChat { .. })) {
            VoiceOrigin::AiChatModal
        } else {
            VoiceOrigin::Screen
        };
        self.start_voice_command_with_origin(origin);
    }

    fn start_voice_command_with_origin(&mut self, origin: VoiceOrigin) {
        let max_duration_ms = self.config.audio.max_command_duration_ms;
        self.start_voice_command_with_mode(
            CaptureMode::VadCommand { max_duration_ms },
            VoiceCaptureOwner::UiButton,
            origin,
        );
    }

    fn start_voice_command_with_mode(
        &mut self,
        capture_mode: CaptureMode,
        owner: VoiceCaptureOwner,
        origin: VoiceOrigin,
    ) {
        let lang = self.state.prefs.lang;
        self.start_voice_command_with_mode_and_lang(capture_mode, owner, origin, lang);
    }

    fn start_voice_command_with_mode_and_lang(
        &mut self,
        capture_mode: CaptureMode,
        owner: VoiceCaptureOwner,
        origin: VoiceOrigin,
        lang: kural_core::Language,
    ) {
        self.start_voice_command_with_mode_and_lang_and_silence(
            capture_mode,
            owner,
            origin,
            lang,
            None,
        );
    }

    fn start_voice_command_with_mode_and_lang_and_silence(
        &mut self,
        capture_mode: CaptureMode,
        owner: VoiceCaptureOwner,
        origin: VoiceOrigin,
        lang: kural_core::Language,
        trailing_silence_ms: Option<u32>,
    ) {
        self.cancel_active_ai();
        self.cancel_active_tts();
        self.cancel_active_capture();
        self.nav_epoch = self.nav_epoch.wrapping_add(1);
        let session_id = self.voice_session_id;
        let nav_epoch = self.nav_epoch;
        if origin == VoiceOrigin::AiChatModal
            && !matches!(self.state.modal, Some(ModalKind::AiChat { .. }))
        {
            self.state.modal = Some(ModalKind::AiChat {
                seed_kural: Some(self.state.current_kural.kural.number),
            });
        }
        self.state.ai_stage = AiTurnStage::Listening;
        self.state.pending_ai_query = None;
        self.publish_snapshot();

        let active_kural = if origin == VoiceOrigin::AiChatModal
            && let Some(ModalKind::AiChat {
                seed_kural: Some(seed),
            }) = self.state.modal
        {
            seed
        } else {
            self.state.current_kural.kural.number
        };
        let router_ctx = RouterContext {
            screen: self.state.screen,
            modal: self.state.modal,
            active_kural,
            active_scholar: self.state.effective_scholar,
            speech_speed: self.state.prefs.speech_speed,
            muted: self.state.prefs.muted,
        };

        let capture_fut = self
            .audio
            .start_capture_queued_with_trailing_silence(capture_mode, trailing_silence_ms);
        let audio = self.audio.clone();
        let internal_tx = self.internal_tx.clone();
        let cancel = CancellationToken::new();
        let task_cancel = cancel.clone();
        let ai_worker = self.ai_worker.clone();

        let handle = tokio::spawn(async move {
            let mut task_guard =
                VoiceTaskGuard::new(&internal_tx, session_id, nav_epoch, &task_cancel);
            let captured = match capture_fut.await {
                Ok(c) => {
                    let peak = c.samples_16k.iter().fold(0.0_f32, |acc, &s| {
                        if s.is_finite() { acc.max(s.abs()) } else { acc }
                    });
                    let duration_ms = (c.samples_16k.len() as u64 * 1000) / 16_000;
                    tracing::info!(
                        rms = format_args!("{:.4}", c.rms_level),
                        peak = format_args!("{:.4}", peak),
                        voiced_ms = c.voiced_ms,
                        duration_ms,
                        trailing_silence_ms = trailing_silence_ms.unwrap_or(1_400),
                        ?origin,
                        ?lang,
                        "captured utterance metrics"
                    );
                    c
                }
                Err(AudioError::Cancelled | AudioError::CaptureInProgress) => return,
                Err(AudioError::Timeout) => {
                    let retry = retry_copy(RetryReason::TooShort);
                    let _ = audio.play_earcon(EarconKind::RetryTone).await;
                    task_guard.disarm();
                    let _ = internal_tx
                        .send(InternalMsg::VoiceCmdTranscribed {
                            session_id,
                            nav_epoch,
                            lang,
                            origin,
                            is_timeout: true,
                            captured_user_16k: None,
                            transcript: Err(BilingualMsg {
                                ta: retry.ta.to_string(),
                                en: retry.en.to_string(),
                            }),
                            caps: None,
                        })
                        .await;
                    return;
                }
                Err(AudioError::DeviceUnavailable(_)) => {
                    let retry = retry_copy(RetryReason::HardwareUnavailable);
                    task_guard.disarm();
                    let _ = internal_tx
                        .send(InternalMsg::VoiceCmdTranscribed {
                            session_id,
                            nav_epoch,
                            lang,
                            origin,
                            is_timeout: false,
                            captured_user_16k: None,
                            transcript: Err(BilingualMsg {
                                ta: retry.ta.to_string(),
                                en: retry.en.to_string(),
                            }),
                            caps: None,
                        })
                        .await;
                    return;
                }
                Err(e) => {
                    task_guard.disarm();
                    let _ = internal_tx
                        .send(InternalMsg::VoiceCmdTranscribed {
                            session_id,
                            nav_epoch,
                            lang,
                            origin,
                            is_timeout: false,
                            captured_user_16k: None,
                            transcript: Err(BilingualMsg {
                                ta: "குரல் உணர்வில் பிழை ஏற்பட்டது. மீண்டும் பேசவும்.".to_string(),
                                en: format!("Voice recognition error: {e}"),
                            }),
                            caps: None,
                        })
                        .await;
                    return;
                }
            };

            if task_cancel.is_cancelled() {
                return;
            }

            let _ = internal_tx
                .send(InternalMsg::VoiceStageUpdated {
                    session_id,
                    nav_epoch,
                    stage: AiTurnStage::Transcribing,
                })
                .await;

            // Pass continuous 16 kHz audio (including pre-roll, unvoiced consonants, and natural
            // inter-word pauses) to STT; only fall back to speech_only_16k if samples_16k is empty.
            let samples_for_stt = if captured.samples_16k.is_empty() {
                captured.speech_only_16k
            } else {
                captured.samples_16k
            };
            let captured_user_16k: Option<Arc<[f32]>> = if samples_for_stt.is_empty() {
                None
            } else {
                Some(Arc::from(samples_for_stt.as_slice()))
            };

            match ai_worker.transcribe(samples_for_stt, lang).await {
                Ok((txt, caps)) => {
                    // Never trigger a secondary STT model cold-load during Practice recitation /
                    // yes-no turns — keeps latency predictable on Pi 4B.
                    let final_txt = if !task_cancel.is_cancelled()
                        && origin != VoiceOrigin::Practice
                        && should_try_secondary_stt(&txt, lang, router_ctx)
                        && let Some(ref pcm_arc) = captured_user_16k
                    {
                        let alt_lang = match lang {
                            kural_core::Language::Tamil => kural_core::Language::English,
                            kural_core::Language::English => kural_core::Language::Tamil,
                        };
                        let alt_opt = ai_worker
                            .transcribe_secondary(pcm_arc.to_vec(), alt_lang)
                            .await
                            .ok()
                            .flatten();
                        choose_bilingual_transcript(txt, alt_opt, lang, router_ctx)
                    } else {
                        txt
                    };
                    task_guard.disarm();
                    let _ = internal_tx
                        .send(InternalMsg::VoiceCmdTranscribed {
                            session_id,
                            nav_epoch,
                            lang,
                            origin,
                            is_timeout: false,
                            captured_user_16k,
                            transcript: Ok(final_txt),
                            caps: Some(caps),
                        })
                        .await;
                }
                Err(AiError::Timeout { timeout_ms, .. }) => {
                    task_guard.disarm();
                    let _ = internal_tx
                        .send(InternalMsg::VoiceCmdTranscribed {
                            session_id,
                            nav_epoch,
                            lang,
                            origin,
                            is_timeout: false,
                            captured_user_16k: None,
                            transcript: Err(stt_timeout_msg(timeout_ms)),
                            caps: None,
                        })
                        .await;
                }
                Err(err) => {
                    task_guard.disarm();
                    let _ = internal_tx
                        .send(InternalMsg::VoiceCmdTranscribed {
                            session_id,
                            nav_epoch,
                            lang,
                            origin,
                            is_timeout: false,
                            captured_user_16k: None,
                            transcript: Err(BilingualMsg {
                                ta: "குரல் உணர்வில் பிழை ஏற்பட்டது. மீண்டும் பேசவும்.".to_string(),
                                en: format!("Voice recognition error: {err}"),
                            }),
                            caps: None,
                        })
                        .await;
                }
            }
        });

        self.active_voice_task = Some((handle, cancel));
        self.active_voice_owner = Some(owner);
        self.sync_mic_busy();
    }

    #[cfg(test)]
    fn route_recognized_voice(
        &mut self,
        raw: String,
        lang: kural_core::Language,
        captured_user_16k: Option<Arc<[f32]>>,
        session_id: u64,
        nav_epoch: u64,
    ) {
        self.route_recognized_voice_with_origin(
            raw,
            lang,
            captured_user_16k,
            session_id,
            nav_epoch,
            VoiceOrigin::Screen,
        );
    }

    fn route_recognized_voice_with_origin(
        &mut self,
        raw: String,
        lang: kural_core::Language,
        captured_user_16k: Option<Arc<[f32]>>,
        session_id: u64,
        nav_epoch: u64,
        origin: VoiceOrigin,
    ) {
        let trimmed = raw.trim();
        tracing::info!(%lang, ?origin, screen = ?self.state.screen, transcript = %trimmed, "routing recognized voice transcript");
        let valid_chars = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
        let is_single_digit_kural = valid_chars == 1
            && trimmed
                .chars()
                .filter(|c| c.is_alphanumeric())
                .all(|c| matches!(c, '1'..='9' | '\u{0BE7}'..='\u{0BEF}'));
        let is_modal_quiz_choice = matches!(
            self.state.modal,
            Some(ModalKind::KidsWordGame | ModalKind::YouthQuiz)
        ) && parse_quiz_choice(trimmed).is_some();

        if trimmed.is_empty()
            || valid_chars == 0
            || (valid_chars < 2 && !is_single_digit_kural && !is_modal_quiz_choice)
        {
            self.state.ai_stage = AiTurnStage::Idle;
            self.state.pending_ai_query = None;
            let audio = self.audio.clone();
            tokio::spawn(async move {
                let _ = audio.play_earcon(EarconKind::RetryTone).await;
            });
            if self.state.voice_to_voice_loop {
                self.consecutive_silence_timeouts =
                    self.consecutive_silence_timeouts.saturating_add(1);
                if self.consecutive_silence_timeouts
                    >= self.config.audio.voice_loop_max_silence_timeouts
                {
                    self.disarm_voice_loop();
                    self.publish_snapshot();
                    self.emit_event(UiTransientEvent::InfoToast {
                        message_ta: VOICE_LOOP_SILENCE_STOP_NOTICE.ta.to_string(),
                        message_en: VOICE_LOOP_SILENCE_STOP_NOTICE.en.to_string(),
                    });
                } else {
                    self.publish_snapshot();
                    self.rearm_voice_loop_when_ready(self.tts_epoch);
                }
                return;
            }
            self.publish_snapshot();
            self.emit_event(UiTransientEvent::InfoToast {
                message_ta: VOICE_UNCLEAR_RETRY_NOTICE.ta.to_string(),
                message_en: VOICE_UNCLEAR_RETRY_NOTICE.en.to_string(),
            });
            return;
        }

        self.consecutive_silence_timeouts = 0;

        let active_kural = if origin == VoiceOrigin::AiChatModal
            && let Some(ModalKind::AiChat {
                seed_kural: Some(seed),
            }) = self.state.modal
        {
            seed
        } else {
            self.state.current_kural.kural.number
        };
        let ctx = RouterContext {
            screen: self.state.screen,
            modal: self.state.modal,
            active_kural,
            active_scholar: self.state.effective_scholar,
            speech_speed: self.state.prefs.speech_speed,
            muted: self.state.prefs.muted,
        };

        let route_result = match origin {
            VoiceOrigin::Screen => validate_voice_transcript(trimmed, lang, ctx),
            VoiceOrigin::AiChatModal => route_transcript_in_ai_modal(trimmed, &ctx),
            VoiceOrigin::Practice => {
                self.state.ai_stage = AiTurnStage::Idle;
                self.state.pending_ai_query = None;
                self.handle_practice_transcript(raw);
                return;
            }
        };

        match route_result {
            Err(range_err) => {
                self.state.ai_stage = AiTurnStage::Idle;
                self.state.pending_ai_query = None;
                self.publish_snapshot();
                let audio = self.audio.clone();
                tokio::spawn(async move {
                    let _ = audio.play_earcon(EarconKind::RetryTone).await;
                });
                self.emit_event(UiTransientEvent::ErrorToast {
                    message_ta: range_err.ta.to_string(),
                    message_en: range_err.en.to_string(),
                });
            }
            Ok(outcome) => match outcome.cmd {
                BackendCommand::OpenKural(num) => {
                    drop(captured_user_16k);
                    self.state.ai_stage = AiTurnStage::Idle;
                    self.state.pending_ai_query = None;
                    if !(1..=1330).contains(&num) {
                        self.publish_snapshot();
                        let audio = self.audio.clone();
                        tokio::spawn(async move {
                            let _ = audio.play_earcon(EarconKind::RetryTone).await;
                        });
                        self.emit_event(UiTransientEvent::ErrorToast {
                            message_ta: VOICE_KURAL_RANGE_ERROR.ta.to_string(),
                            message_en: VOICE_KURAL_RANGE_ERROR.en.to_string(),
                        });
                        return;
                    }
                    let (heard_ta, heard_en) = format_voice_toast(trimmed);
                    let frag_ta = heard_ta.strip_prefix("கேட்டது: ").unwrap_or(&heard_ta);
                    let frag_en = heard_en.strip_prefix("Heard: ").unwrap_or(&heard_en);
                    let toast_ta = format!("🎙️ \"{frag_ta}\" → குறள் #{num}");
                    let toast_en = format!("🎙️ \"{frag_en}\" → Opening Kural #{num}");
                    self.emit_event(UiTransientEvent::VoiceCommandRecognized {
                        transcript: raw,
                        toast_ta,
                        toast_en,
                        compact_tab: outcome.compact_tab,
                    });
                    if matches!(self.state.modal.take(), Some(ModalKind::AiChat { .. })) {
                        self.last_ai_answer = None;
                    }
                    self.bump_nav_interrupt();
                    self.open_kural_with_pool_fixup(num, false);
                    if self.state.current_kural.kural.number == num {
                        self.force_speak_kural_and_meaning();
                    }
                }
                BackendCommand::AskAiQuestion { query, seed_kural } => {
                    self.emit_event(UiTransientEvent::VoiceCommandRecognized {
                        transcript: raw,
                        toast_ta: outcome.toast_ta,
                        toast_en: outcome.toast_en,
                        compact_tab: outcome.compact_tab,
                    });
                    self.push_voice_turn_and_run_ai(
                        query,
                        seed_kural,
                        lang,
                        captured_user_16k,
                        session_id,
                        nav_epoch,
                    );
                }
                other => {
                    self.state.ai_stage = AiTurnStage::Idle;
                    self.state.pending_ai_query = None;
                    let starts_audio_or_silence = matches!(
                        other,
                        BackendCommand::StopAudio
                            | BackendCommand::SpeakCurrent(_)
                            | BackendCommand::SpeakCustomText { .. }
                            | BackendCommand::ReplayAudio
                            | BackendCommand::ReplayLastTts
                            | BackendCommand::ReplayVoiceTurn { .. }
                            | BackendCommand::SetVoiceToVoiceLoop(_)
                            | BackendCommand::StartVoiceCommand
                            | BackendCommand::StartModalVoiceCommand
                            | BackendCommand::StartVoiceAgeDetect
                    );
                    if !starts_audio_or_silence {
                        self.audio.play_earcon_nowait(EarconKind::CmdRecognized);
                    }
                    self.emit_event(UiTransientEvent::VoiceCommandRecognized {
                        transcript: raw,
                        toast_ta: outcome.toast_ta,
                        toast_en: outcome.toast_en,
                        compact_tab: outcome.compact_tab,
                    });
                    drop(captured_user_16k);
                    self.handle_command(other);
                }
            },
        }
    }

    fn push_voice_turn_and_run_ai(
        &mut self,
        query: String,
        seed_kural: Option<u16>,
        lang: kural_core::Language,
        captured_user_16k: Option<Arc<[f32]>>,
        session_id: u64,
        nav_epoch: u64,
    ) {
        self.cancel_active_tts();
        let turn_id = self.next_voice_turn_id;
        self.next_voice_turn_id = self.next_voice_turn_id.saturating_add(1);
        let summary = VoiceTurnSummary {
            id: turn_id,
            user_text: query.clone(),
            ai_text: String::new(),
            lang,
            has_user_audio: captured_user_16k.is_some(),
            has_ai_audio: false,
            cited_kurals: seed_kural.into_iter().collect(),
        };
        self.state.recent_voice_turns.push(summary);
        while self.state.recent_voice_turns.len() > MAX_VOICE_TURNS {
            self.state.recent_voice_turns.remove(0);
        }
        self.state.can_replay_voice_turn = self
            .state
            .recent_voice_turns
            .iter()
            .any(|t| t.has_user_audio || t.has_ai_audio);

        self.last_ai_answer = None;
        self.state.ai_stage = AiTurnStage::Searching;
        self.state.pending_ai_query = Some(query.clone());
        let modal_seed = seed_kural.or(match self.state.modal {
            Some(ModalKind::AiChat { seed_kural: s }) => s,
            _ => None,
        });
        self.state.modal = Some(ModalKind::AiChat {
            seed_kural: modal_seed,
        });
        self.publish_snapshot();

        self.run_voice_ai_question(
            query,
            seed_kural,
            lang,
            Some(turn_id),
            captured_user_16k,
            session_id,
            nav_epoch,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_voice_ai_question(
        &mut self,
        query: String,
        seed_kural: Option<u16>,
        lang: kural_core::Language,
        turn_id: Option<u64>,
        captured_user_16k: Option<Arc<[f32]>>,
        session_id: u64,
        nav_epoch: u64,
    ) {
        let should_stream_tts =
            self.audio.health().output_ok && self.state.system_health.active_tts_loaded;
        let age = active_age_for_screen(self.state.screen, self.state.prefs.default_age);
        let speed = effective_tts_speed(self.state.prefs.speech_speed, self.state.screen);
        let voice_loop_rearm = self.state.voice_to_voice_loop;

        self.launch_local_llm_turn(LlmTurnLaunch {
            stt_text: Some(query.clone()),
            query,
            seed_kural,
            lang,
            age,
            turn_id,
            captured_user_16k,
            should_stream_tts,
            speed,
            voice_loop_rearm,
            target_kind: LlmTurnKind::Voice {
                session_id,
                nav_epoch,
            },
        });
    }

    fn run_text_ai_question(&mut self, query: String, seed_kural: Option<u16>) {
        self.cancel_active_ai();
        let ai_epoch = self.ai_epoch;
        let age = active_age_for_screen(self.state.screen, self.state.prefs.default_age);
        let lang = self.state.prefs.lang;
        let should_stream_tts = self.state.prefs.auto_speak_text
            && self.audio.health().output_ok
            && self.state.system_health.active_tts_loaded;
        let trimmed_query = query.trim().to_string();
        let turn_id = if !trimmed_query.is_empty() {
            let tid = self.next_voice_turn_id;
            self.next_voice_turn_id = self.next_voice_turn_id.saturating_add(1);
            self.state.recent_voice_turns.push(VoiceTurnSummary {
                id: tid,
                user_text: trimmed_query.clone(),
                ai_text: String::new(),
                lang,
                has_user_audio: false,
                has_ai_audio: false,
                cited_kurals: seed_kural.into_iter().collect(),
            });
            while self.state.recent_voice_turns.len() > MAX_VOICE_TURNS {
                self.state.recent_voice_turns.remove(0);
            }
            self.state.can_replay_voice_turn = self
                .state
                .recent_voice_turns
                .iter()
                .any(|t| t.has_user_audio || t.has_ai_audio);
            Some(tid)
        } else {
            None
        };
        if should_stream_tts {
            self.pending_loop_rearm = None;
            self.cancel_active_capture();
            self.nav_epoch = self.nav_epoch.wrapping_add(1);
            self.state.active_replay_label = None;
        }
        self.last_ai_answer = None;
        self.state.ai_stage = AiTurnStage::Searching;
        self.state.pending_ai_query = if trimmed_query.is_empty() {
            None
        } else {
            Some(trimmed_query)
        };
        let modal_seed = seed_kural.or(match self.state.modal {
            Some(ModalKind::AiChat { seed_kural: s }) => s,
            _ => None,
        });
        self.state.modal = Some(ModalKind::AiChat {
            seed_kural: modal_seed,
        });
        self.publish_snapshot();

        let speed = effective_tts_speed(self.state.prefs.speech_speed, self.state.screen);

        self.launch_local_llm_turn(LlmTurnLaunch {
            stt_text: None,
            query,
            seed_kural,
            lang,
            age,
            turn_id,
            captured_user_16k: None,
            should_stream_tts,
            speed,
            voice_loop_rearm: false,
            target_kind: LlmTurnKind::Text { ai_epoch },
        });
    }

    fn launch_local_llm_turn(&mut self, launch: LlmTurnLaunch) {
        let guard_started = Instant::now();
        let active_screen_kural = self.state.current_kural.clone();
        let stage1 = check_input(
            &launch.query,
            launch.age,
            launch.lang,
            Some(&active_screen_kural),
        );
        let stage1_ms = guard_started
            .elapsed()
            .as_millis()
            .min(u128::from(u32::MAX)) as u32;

        if stage1.decision.short_circuits_llm() {
            let answer_ta = stage1.redirect_ta.clone().unwrap_or_default();
            let answer_en = stage1.redirect_en.clone().unwrap_or_default();
            let primary_spoken = match launch.lang {
                kural_core::Language::Tamil => answer_ta.as_str(),
                kural_core::Language::English => answer_en.as_str(),
            };
            let gov_started = Instant::now();
            let (_, gov_adj, gov_stats) = SentenceGovernor::new(self.config.governance.clone())
                .govern_spoken_response(primary_spoken, launch.lang, launch.age, None);
            let governor_ms = gov_started.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
            let total_ms = stage1_ms.saturating_add(governor_ms);

            record_llm_trace_span(
                &self.trace_sink,
                TraceSpanRecord {
                    age_group: launch.age,
                    ui_lang: launch.lang,
                    route: "guardrail_redirect".to_string(),
                    query: launch.query.clone(),
                    stt_text: launch.stt_text.clone(),
                    parsed_kural_id: stage1.parsed_kural_id,
                    db_hit: false,
                    stage_latencies_ms: StageLatencies {
                        guardrail_ms: stage1_ms,
                        governor_ms,
                        total_ms,
                        ..StageLatencies::default()
                    },
                    cited_kurals: Vec::new(),
                    max_vec_cosine: 0.0,
                    max_rrf_score: 0.0,
                    rerank_top_score: None,
                    out_of_scope: false,
                    guardrail_stage: Some(GuardrailStage::Input.as_str().to_string()),
                    guardrail_decision: Some(stage1.decision.as_str().to_string()),
                    guardrail_flags: stage1.flags.clone(),
                    governance_adjustments: gov_adj,
                    sentence_governor_stats: Some(gov_stats),
                    tts_rtf: None,
                    error_reason: None,
                    degraded_mode: self.state.system_health.degraded_reason.is_some(),
                },
            );

            let ans = GroundedAnswer {
                answer_ta,
                answer_en,
                cited_kurals: Vec::new(),
                kb_hits: Vec::new(),
                out_of_scope: false,
                latency_ms: total_ms,
            };
            let audio = self.audio.clone();
            let internal_tx = self.internal_tx.clone();
            let handle = tokio::spawn(async move {
                if let (Some(tid), Some(pcm)) = (launch.turn_id, launch.captured_user_16k) {
                    let _ = audio.record_voice_turn_user(tid, pcm).await;
                }
                match launch.target_kind {
                    LlmTurnKind::Voice {
                        session_id,
                        nav_epoch: voice_nav_epoch,
                    } => {
                        let _ = internal_tx
                            .send(InternalMsg::VoiceAiDone {
                                session_id,
                                nav_epoch: voice_nav_epoch,
                                turn_id: launch.turn_id,
                                seed_kural: None,
                                lang: launch.lang,
                                already_streamed_tts: false,
                                result: Ok(ans),
                            })
                            .await;
                    }
                    LlmTurnKind::Text { ai_epoch } => {
                        let _ = internal_tx
                            .send(InternalMsg::TextAiDone {
                                ai_epoch,
                                query: launch.query,
                                turn_id: launch.turn_id,
                                already_streamed_tts: false,
                                result: Ok(ans),
                            })
                            .await;
                    }
                }
            });
            self.active_ai_task = Some(handle);
            self.active_ai_cancel = None;
            return;
        }

        let cancel = if launch.should_stream_tts {
            self.cancel_active_tts();
            self.state.can_replay_tts = false;
            self.state.playback_status = AudioPlaybackStatus::Loading;
            self.publish_snapshot();
            CancellationToken::new()
        } else {
            CancellationToken::new()
        };

        let stt_cleaned_query = strip_orphaned_stt_filler(&launch.query);
        let fallback_parsed_kural = match extract_anchored_number(&launch.query)
            .or_else(|| extract_anchored_number(&stt_cleaned_query))
        {
            Some(AnchoredNumber::Kural(n) | AnchoredNumber::Bare(n)) if (1..=1330).contains(&n) => {
                Some(n as u16)
            }
            _ => None,
        };
        let explicit_kural = stage1.parsed_kural_id.or(fallback_parsed_kural);
        let deictic_active = stage1.allow_active_screen_kural
            || (explicit_kural.is_none()
                && stage1.parsed_adhikaram_id.is_none()
                && is_anaphoric_followup(&stt_cleaned_query));
        let effective_seed_kural = explicit_kural.or_else(|| {
            if deictic_active {
                launch.seed_kural.or(Some(active_screen_kural.kural.number))
            } else {
                None
            }
        });

        let tts_epoch = self.tts_epoch;
        let nav_epoch = self.nav_epoch;
        let kural_number = self.state.current_kural.kural.number;
        let speed_pct = (launch.speed * 100.0).round() as u32;
        let tts_model_fingerprint = self.active_tts_model_fingerprint;
        let cache_key = compute_tts_cache_key(
            hash_tts_content(&format!(
                "llm-s{speed_pct}:{:?}:{}",
                effective_seed_kural, launch.query
            )),
            lang_code(launch.lang),
            4 + age_persona_code(launch.age),
            tts_model_fingerprint,
        );
        let corpus = self.corpus.clone();
        let stage2_reranker = self.stage2_reranker.clone();
        let rerank_cache = self.rerank_cache.clone();
        let gov_cfg = self.config.governance.clone();
        let min_vec_cos = self.config.ai.min_vec_candidate_cosine;
        let min_rrf_score = self.config.ai.oos_min_rrf_score;
        let reranker_top_k = self.config.ai.reranker_top_k;
        let reranker_blend_alpha = self.config.ai.reranker_blend_alpha;
        let llm_client = self.llm_client.clone();
        let audio = self.audio.clone();
        let ai_worker = self.ai_worker.clone();
        let internal_tx = self.internal_tx.clone();
        let trace_sink = self.trace_sink.clone();
        let degraded_mode = self.state.system_health.degraded_reason.is_some();
        let task_cancel = cancel.clone();
        let has_user_audio = launch.captured_user_16k.is_some();

        let (tts_done_tx, tts_done_rx) = if launch.should_stream_tts {
            let (tx, rx) = tokio::sync::oneshot::channel::<()>();
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };

        let handle = tokio::spawn(async move {
            let _tts_done_guard = tts_done_tx;
            let turn_started = Instant::now();
            if let (Some(tid), Some(pcm)) = (launch.turn_id, launch.captured_user_16k) {
                let _ = audio.record_voice_turn_user(tid, pcm).await;
            }

            let retrieval = tokio::task::spawn_blocking({
                let corpus = corpus.clone();
                let query = launch.query.clone();
                let active_screen_kural = active_screen_kural.clone();
                let reranker = stage2_reranker.clone();
                let rerank_cache = rerank_cache.clone();
                let age = launch.age;
                let parsed_kural_id = explicit_kural;
                let allow_active_screen_kural = deictic_active;
                move || {
                    retrieve_and_rerank_kurals(
                        &corpus,
                        reranker.as_deref(),
                        rerank_cache.as_deref(),
                        &query,
                        age,
                        effective_seed_kural,
                        parsed_kural_id,
                        allow_active_screen_kural,
                        &active_screen_kural,
                        min_vec_cos,
                        min_rrf_score,
                        reranker_top_k,
                        reranker_blend_alpha,
                    )
                }
            })
            .await
            .unwrap_or_else(|_| GroundedRetrievalOutcome {
                verified_kurals: Vec::new(),
                db_hit: false,
                rrf_ms: 0,
                rerank_ms: 0,
                max_vec_cosine: 0.0,
                max_rrf_score: 0.0,
                rerank_top_score: None,
                guardrail_decision: GuardrailDecision::Allow,
                guardrail_flags: Vec::new(),
                guardrail_ms: 0,
            });

            if task_cancel.is_cancelled() {
                tracing::info!(
                    query = %launch.query.trim(),
                    ?effective_seed_kural,
                    "AI Q&A turn cancelled after DB grounding lookup"
                );
                return;
            }

            let _ = internal_tx
                .send(InternalMsg::AiStageUpdated {
                    target_kind: launch.target_kind,
                    stage: AiTurnStage::Thinking,
                })
                .await;

            let verified_kurals = retrieval.verified_kurals;
            let grounded_kurals: Vec<GroundedKuralContext> = verified_kurals
                .iter()
                .take(1)
                .map(build_grounded_kural_context)
                .collect();
            let cited_nums: Vec<u16> = verified_kurals.iter().map(|k| k.kural.number).collect();

            struct StreamedTtsResult {
                caps: Option<SpeechCapabilities>,
                has_saved_audio: bool,
                ok: bool,
                error_msg: Option<BilingualMsg>,
                tts_rtf: Option<f32>,
            }
            struct GovStreamAccum {
                spoken_prefix: String,
                stats: SentenceGovernorStats,
                adjustments: Vec<String>,
                governor_ms: u32,
                first_audio_ms: Option<u32>,
            }
            let gov_accum = Arc::new(Mutex::new(GovStreamAccum {
                spoken_prefix: String::new(),
                stats: SentenceGovernorStats::default(),
                adjustments: Vec::new(),
                governor_ms: 0,
                first_audio_ms: None,
            }));

            let full_turn_cache_hit = Arc::new(AtomicBool::new(false));
            let mut llm_sent_tx: Option<mpsc::Sender<String>> = None;
            let mut tts_join: Option<JoinHandle<StreamedTtsResult>> = None;
            let mut synth_rtf_rx: Option<tokio::sync::oneshot::Receiver<Option<f32>>> = None;

            if launch.should_stream_tts {
                let (rtf_tx, rtf_rx) = tokio::sync::oneshot::channel::<Option<f32>>();
                synth_rtf_rx = Some(rtf_rx);

                // Prepare governed DB-direct couplet plan and independent couplet cache key.
                let direct_couplet_plan: Option<(u64, Vec<String>)> = if let Some(primary) =
                    verified_kurals.first()
                {
                    let (direct_speech, dedup_prefix) =
                        verified_direct_couplet_speech(primary, launch.lang);
                    if !direct_speech.trim().is_empty() {
                        let g_t0 = Instant::now();
                        let (chunks, adj, stats) = SentenceGovernor::new(gov_cfg.clone())
                            .govern_spoken_response(&direct_speech, launch.lang, launch.age, None);
                        let g_ms = g_t0.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
                        if !chunks.is_empty() {
                            if let Ok(mut acc) = gov_accum.lock() {
                                acc.spoken_prefix = dedup_prefix;
                                for c in &chunks {
                                    acc.spoken_prefix.push('\n');
                                    acc.spoken_prefix.push_str(c);
                                }
                                merge_governor_stats(&mut acc.stats, &stats);
                                merge_unique_strings(&mut acc.adjustments, adj);
                                acc.governor_ms = acc.governor_ms.saturating_add(g_ms);
                            }
                            let couplet_key = direct_couplet_cache_key(
                                primary.kural.number,
                                &chunks.join("\n"),
                                speed_pct,
                                launch.lang,
                                age_persona_code(launch.age),
                                tts_model_fingerprint,
                            );
                            Some((couplet_key, chunks))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                let (raw_tx, mut raw_rx) = mpsc::channel::<String>(32);
                llm_sent_tx = Some(raw_tx);

                let tts_cancel = task_cancel.clone();
                let tts_audio = audio.clone();
                let tts_lang = launch.lang;
                let tts_age = launch.age;
                let tts_speed = launch.speed;
                let tts_tid = launch.turn_id;
                let tts_gov_cfg = gov_cfg.clone();
                let tts_gov_acc = Arc::clone(&gov_accum);
                let tts_cache_hit_flag = Arc::clone(&full_turn_cache_hit);
                let mut rtf_tx = Some(rtf_tx);

                tts_join = Some(tokio::spawn(async move {
                    // 1. Fast path: full dialogue turn cached in TtsPcmCache (~0 CPU).
                    let cache_probe_ms =
                        turn_started.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
                    match tts_audio.play_cached_tts_by_key(cache_key, tts_speed).await {
                        Ok(true) => {
                            tts_cache_hit_flag.store(true, Ordering::Release);
                            if let Ok(mut acc) = tts_gov_acc.lock()
                                && acc.first_audio_ms.is_none()
                            {
                                acc.first_audio_ms = Some(cache_probe_ms);
                            }
                            if let Some(tid) = tts_tid {
                                if !has_user_audio {
                                    let _ = tts_audio
                                        .record_voice_turn_user(tid, Arc::from([0.0_f32]))
                                        .await;
                                }
                                let _ = tts_audio
                                    .attach_cached_tts_to_voice_turn(tid, cache_key)
                                    .await;
                            }
                            if let Some(tx) = rtf_tx.take() {
                                let _ = tx.send(Some(0.0));
                            }
                            // Drain LLM sentence channel so stream_answer does not abort with Cancelled.
                            let drain_cancel = tts_cancel.clone();
                            tokio::spawn(async move {
                                while tokio::select! {
                                    _ = drain_cancel.cancelled() => None,
                                    msg = raw_rx.recv() => msg,
                                }
                                .is_some()
                                {}
                            });
                            return StreamedTtsResult {
                                caps: None,
                                has_saved_audio: true,
                                ok: true,
                                error_msg: None,
                                tts_rtf: Some(0.0),
                            };
                        }
                        Err(AudioError::Cancelled) => {
                            return StreamedTtsResult {
                                caps: None,
                                has_saved_audio: false,
                                ok: false,
                                error_msg: None,
                                tts_rtf: None,
                            };
                        }
                        Ok(false) | Err(_) => {}
                    }

                    // 2. If DB-direct couplet is already cached, play it now (~0 CPU) while LLM
                    //    prefills uncontested on Pi 4B.
                    let mut couplet_cache_hit = false;
                    if let Some((couplet_key, _)) = direct_couplet_plan.as_ref() {
                        let cp_probe_ms =
                            turn_started.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
                        match tts_audio
                            .play_cached_tts_by_key(*couplet_key, tts_speed)
                            .await
                        {
                            Ok(true) => {
                                couplet_cache_hit = true;
                                if let Ok(mut acc) = tts_gov_acc.lock()
                                    && acc.first_audio_ms.is_none()
                                {
                                    acc.first_audio_ms = Some(cp_probe_ms);
                                }
                            }
                            Err(AudioError::Cancelled) => {
                                return StreamedTtsResult {
                                    caps: None,
                                    has_saved_audio: false,
                                    ok: false,
                                    error_msg: None,
                                    tts_rtf: None,
                                };
                            }
                            Ok(false) | Err(_) => {}
                        }
                    }

                    // 3. Relaxed Q3 barrier: when an uncached verified DB-direct couplet is ready,
                    //    start synthesizing and playing it immediately in parallel with llama-server
                    //    prefill, then overlap Sentence 1 synthesis with couplet playback over the
                    //    same continuous PCM output stream. When no uncached couplet exists, keep
                    //    the non-starving Q3 barrier so TTS never competes with prefill.
                    let mut couplet_saved = couplet_cache_hit;
                    let mut last_caps: Option<SpeechCapabilities> = None;
                    let mut couplet_pcm: Option<(Vec<i16>, u32)> = None;
                    let mut unified_out_tx: Option<mpsc::Sender<PcmChunk>> = None;
                    let mut unified_play_handle: Option<JoinHandle<Result<(), AudioError>>> = None;

                    if !couplet_cache_hit
                        && let Some((couplet_key, couplet_chunks)) = direct_couplet_plan
                    {
                        let (out_pcm_tx, out_pcm_rx) = mpsc::channel::<PcmChunk>(16);
                        let play_audio = tts_audio.clone();
                        unified_play_handle = Some(tokio::spawn(async move {
                            play_audio.play_pcm_stream(out_pcm_rx, None).await
                        }));

                        let (cp_pcm_tx, mut cp_pcm_rx) = mpsc::channel::<PcmChunk>(8);
                        let fwd_out_tx = out_pcm_tx.clone();
                        let fwd_acc = Arc::clone(&tts_gov_acc);
                        let fwd_handle = tokio::spawn(async move {
                            let mut marked_first = false;
                            while let Some(mut chunk) = cp_pcm_rx.recv().await {
                                // Keep the unified audio stream open for Sentence 1..N.
                                chunk.is_final = false;
                                if !marked_first && !chunk.samples.is_empty() {
                                    marked_first = true;
                                    if let Ok(mut acc) = fwd_acc.lock()
                                        && acc.first_audio_ms.is_none()
                                    {
                                        acc.first_audio_ms = Some(
                                            turn_started
                                                .elapsed()
                                                .as_millis()
                                                .min(u128::from(u32::MAX))
                                                as u32,
                                        );
                                    }
                                }
                                if fwd_out_tx.send(chunk).await.is_err() {
                                    break;
                                }
                            }
                        });

                        let cp_synth_res = ai_worker
                            .speak_collecting(
                                couplet_chunks,
                                tts_lang,
                                tts_speed,
                                tts_cancel.clone(),
                                cp_pcm_tx,
                            )
                            .await;
                        let _ = fwd_handle.await;

                        // If the audio output task already ended with an error/cancel, surface it now.
                        let early_play_err = if let Some(h) = unified_play_handle.as_ref()
                            && h.is_finished()
                        {
                            drop(out_pcm_tx);
                            match unified_play_handle.take() {
                                Some(h) => match h.await {
                                    Ok(Err(e)) => Some(e),
                                    Err(e) => Some(AudioError::StreamError(format!(
                                        "playback task panicked: {e}"
                                    ))),
                                    Ok(Ok(())) => None,
                                },
                                None => None,
                            }
                        } else {
                            unified_out_tx = Some(out_pcm_tx);
                            None
                        };

                        if let Some(AudioError::Cancelled) = early_play_err {
                            return StreamedTtsResult {
                                caps: None,
                                has_saved_audio: false,
                                ok: false,
                                error_msg: None,
                                tts_rtf: None,
                            };
                        }
                        if let Some(e) = early_play_err {
                            let drain_cancel = tts_cancel.clone();
                            tokio::spawn(async move {
                                while tokio::select! {
                                    _ = drain_cancel.cancelled() => None,
                                    msg = raw_rx.recv() => msg,
                                }
                                .is_some()
                                {}
                            });
                            return StreamedTtsResult {
                                caps: None,
                                has_saved_audio: false,
                                ok: false,
                                error_msg: Some(BilingualMsg {
                                    ta: "ஒலி இயக்கத்தில் பிழை ஏற்பட்டது.".to_string(),
                                    en: format!("Audio playback error: {e}"),
                                }),
                                tts_rtf: None,
                            };
                        }

                        match cp_synth_res {
                            Ok((caps, maybe_cp_pcm)) => {
                                last_caps = Some(caps);
                                if !tts_cancel.is_cancelled()
                                    && let Some((pcm, sr)) = maybe_cp_pcm
                                    && !pcm.is_empty()
                                {
                                    let arc_pcm: Arc<[i16]> = Arc::from(pcm.clone());
                                    if tts_audio
                                        .commit_completed_tts_with_speed(
                                            couplet_key,
                                            arc_pcm,
                                            sr,
                                            tts_speed,
                                        )
                                        .await
                                        .is_ok()
                                    {
                                        couplet_saved = true;
                                    }
                                    couplet_pcm = Some((pcm, sr));
                                }
                                if let Ok(mut acc) = tts_gov_acc.lock()
                                    && acc.first_audio_ms.is_none()
                                {
                                    acc.first_audio_ms = Some(
                                        turn_started.elapsed().as_millis().min(u128::from(u32::MAX))
                                            as u32,
                                    );
                                }
                            }
                            Err(AiError::Cancelled) => {
                                drop(unified_out_tx.take());
                                if let Some(h) = unified_play_handle.take() {
                                    let _ = h.await;
                                }
                                return StreamedTtsResult {
                                    caps: None,
                                    has_saved_audio: false,
                                    ok: false,
                                    error_msg: None,
                                    tts_rtf: None,
                                };
                            }
                            Err(AiError::Timeout { timeout_ms, .. }) => {
                                drop(unified_out_tx.take());
                                if let Some(h) = unified_play_handle.take() {
                                    let _ = h.await;
                                }
                                let drain_cancel = tts_cancel.clone();
                                tokio::spawn(async move {
                                    while tokio::select! {
                                        _ = drain_cancel.cancelled() => None,
                                        msg = raw_rx.recv() => msg,
                                    }
                                    .is_some()
                                    {}
                                });
                                return StreamedTtsResult {
                                    caps: None,
                                    has_saved_audio: false,
                                    ok: false,
                                    error_msg: Some(tts_timeout_msg(timeout_ms)),
                                    tts_rtf: None,
                                };
                            }
                            Err(e) => {
                                drop(unified_out_tx.take());
                                if let Some(h) = unified_play_handle.take() {
                                    let _ = h.await;
                                }
                                let drain_cancel = tts_cancel.clone();
                                tokio::spawn(async move {
                                    while tokio::select! {
                                        _ = drain_cancel.cancelled() => None,
                                        msg = raw_rx.recv() => msg,
                                    }
                                    .is_some()
                                    {}
                                });
                                return StreamedTtsResult {
                                    caps: None,
                                    has_saved_audio: false,
                                    ok: false,
                                    error_msg: Some(BilingualMsg {
                                        ta: "ஒலி இயக்கத்தில் பிழை ஏற்பட்டது.".to_string(),
                                        en: format!("Audio playback error: {e}"),
                                    }),
                                    tts_rtf: None,
                                };
                            }
                        }
                    }

                    // 4. Wait for Sentence 1 (now overlapped with couplet playback when present;
                    //    preserves the Q3 barrier when no uncached DB-direct couplet existed).
                    let first_raw = tokio::select! {
                        _ = tts_cancel.cancelled() => None,
                        msg = raw_rx.recv() => msg,
                    };
                    let Some(first_raw) = first_raw else {
                        drop(unified_out_tx.take());
                        if let Some(h) = unified_play_handle.take() {
                            let _ = h.await;
                        }
                        if let Some(tx) = rtf_tx.take() {
                            let _ = tx.send(None);
                        }
                        return StreamedTtsResult {
                            caps: last_caps,
                            has_saved_audio: couplet_saved,
                            ok: !tts_cancel.is_cancelled() && couplet_saved,
                            error_msg: None,
                            tts_rtf: None,
                        };
                    };

                    // 5. Stream governed explanation sentences via 1-ahead lookahead TTS worker.
                    let (stx, mut srx) = mpsc::channel::<String>(24);
                    let (std_tx, std_rx) = std::sync::mpsc::channel::<String>();
                    let fwd_cancel = tts_cancel.clone();
                    tokio::spawn(async move {
                        while let Some(sentence) = tokio::select! {
                            _ = fwd_cancel.cancelled() => None,
                            msg = srx.recv() => msg,
                        } {
                            if std_tx.send(sentence).is_err() {
                                break;
                            }
                        }
                        drop(std_tx);
                    });

                    let gov_fwd_cancel = tts_cancel.clone();
                    tokio::spawn(async move {
                        let governor = SentenceGovernor::new(tts_gov_cfg);
                        let mut pending_first = Some(first_raw);
                        loop {
                            let raw_chunk = match pending_first.take() {
                                Some(c) => c,
                                None => match tokio::select! {
                                    _ = gov_fwd_cancel.cancelled() => None,
                                    msg = raw_rx.recv() => msg,
                                } {
                                    Some(c) => c,
                                    None => break,
                                },
                            };
                            let g_t0 = Instant::now();
                            let prefix_snap = tts_gov_acc
                                .lock()
                                .ok()
                                .map(|g| g.spoken_prefix.clone())
                                .unwrap_or_default();
                            let prefix_opt =
                                (!prefix_snap.is_empty()).then_some(prefix_snap.as_str());
                            let (chunks, adj, stats) = governor
                                .govern_spoken_response(&raw_chunk, tts_lang, tts_age, prefix_opt);
                            let g_ms = g_t0.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
                            if let Ok(mut acc) = tts_gov_acc.lock() {
                                merge_governor_stats(&mut acc.stats, &stats);
                                merge_unique_strings(&mut acc.adjustments, adj);
                                acc.governor_ms = acc.governor_ms.saturating_add(g_ms);
                                for c in &chunks {
                                    if !acc.spoken_prefix.is_empty() {
                                        acc.spoken_prefix.push('\n');
                                    }
                                    acc.spoken_prefix.push_str(c);
                                }
                                if !chunks.is_empty() && acc.first_audio_ms.is_none() {
                                    acc.first_audio_ms = Some(
                                        turn_started.elapsed().as_millis().min(u128::from(u32::MAX))
                                            as u32,
                                    );
                                }
                            }
                            let mut send_closed = false;
                            for chunk in chunks {
                                if stx.send(chunk).await.is_err() {
                                    send_closed = true;
                                    break;
                                }
                            }
                            if send_closed {
                                while tokio::select! {
                                    _ = gov_fwd_cancel.cancelled() => None,
                                    msg = raw_rx.recv() => msg,
                                }
                                .is_some()
                                {}
                                break;
                            }
                        }
                        drop(stx);
                    });

                    let (pcm_tx, maybe_play_handle) = if let (Some(out_tx), Some(handle)) =
                        (unified_out_tx.take(), unified_play_handle.take())
                    {
                        (out_tx, Some(handle))
                    } else {
                        let (tx, rx) = mpsc::channel(8);
                        let play_audio = tts_audio.clone();
                        let handle =
                            tokio::spawn(async move { play_audio.play_pcm_stream(rx, None).await });
                        (tx, Some(handle))
                    };
                    let s_t0 = Instant::now();
                    let synth_fut = async {
                        let res = ai_worker
                            .speak_sentence_stream(
                                std_rx,
                                tts_lang,
                                tts_speed,
                                tts_cancel.clone(),
                                pcm_tx,
                            )
                            .await;
                        let synth_ms = s_t0.elapsed().as_secs_f32() * 1000.0;
                        let computed_rtf = match &res {
                            Ok((_, Some((pcm, sr)))) => compute_tts_rtf(synth_ms, pcm.len(), *sr),
                            _ => None,
                        };
                        if let Some(tx) = rtf_tx.take() {
                            let _ = tx.send(computed_rtf);
                        }
                        (res, computed_rtf)
                    };
                    let play_fut = async {
                        match maybe_play_handle {
                            Some(h) => h.await.unwrap_or_else(|e| {
                                Err(AudioError::StreamError(format!(
                                    "playback task panicked: {e}"
                                )))
                            }),
                            None => Ok(()),
                        }
                    };
                    let ((synth_res, tts_rtf), play_res) = tokio::join!(synth_fut, play_fut);

                    match (play_res, synth_res) {
                        (Ok(()), Ok((caps, maybe_pcm))) => {
                            last_caps = Some(caps);
                            let mut saved_audio = couplet_saved;
                            if !tts_cancel.is_cancelled()
                                && let Some((expl_pcm, expl_sr)) = maybe_pcm
                                && !expl_pcm.is_empty()
                            {
                                let (full_turn_opt, turn_arc) = match couplet_pcm {
                                    Some((mut cp_pcm, cp_sr)) if cp_sr == expl_sr => {
                                        cp_pcm.extend_from_slice(&expl_pcm);
                                        let arc: Arc<[i16]> = Arc::from(cp_pcm);
                                        (Some((arc.clone(), expl_sr)), arc)
                                    }
                                    Some(_) => (None, Arc::from(expl_pcm)),
                                    None if couplet_cache_hit => (None, Arc::from(expl_pcm)),
                                    None => {
                                        let arc: Arc<[i16]> = Arc::from(expl_pcm);
                                        (Some((arc.clone(), expl_sr)), arc)
                                    }
                                };
                                if let Some((full_arc, full_sr)) = full_turn_opt
                                    && tts_audio
                                        .commit_completed_tts_with_speed(
                                            cache_key, full_arc, full_sr, tts_speed,
                                        )
                                        .await
                                        .is_ok()
                                {
                                    saved_audio = true;
                                }
                                if let Some(tid) = tts_tid {
                                    if !has_user_audio {
                                        let _ = tts_audio
                                            .record_voice_turn_user(tid, Arc::from([0.0_f32]))
                                            .await;
                                    }
                                    let _ = tts_audio
                                        .attach_voice_turn_ai_with_speed(
                                            tid, turn_arc, expl_sr, tts_speed,
                                        )
                                        .await;
                                    saved_audio = true;
                                }
                            }
                            StreamedTtsResult {
                                caps: last_caps,
                                has_saved_audio: saved_audio,
                                ok: true,
                                error_msg: None,
                                tts_rtf,
                            }
                        }
                        (Err(AudioError::Cancelled), _) | (_, Err(AiError::Cancelled)) => {
                            StreamedTtsResult {
                                caps: last_caps,
                                has_saved_audio: couplet_saved,
                                ok: false,
                                error_msg: None,
                                tts_rtf: None,
                            }
                        }
                        (Err(e), _) => StreamedTtsResult {
                            caps: last_caps,
                            has_saved_audio: couplet_saved,
                            ok: false,
                            error_msg: Some(BilingualMsg {
                                ta: "ஒலி இயக்கத்தில் பிழை ஏற்பட்டது.".to_string(),
                                en: format!("Audio playback error: {e}"),
                            }),
                            tts_rtf: None,
                        },
                        (Ok(()), Err(AiError::Timeout { timeout_ms, .. })) => StreamedTtsResult {
                            caps: last_caps,
                            has_saved_audio: couplet_saved,
                            ok: false,
                            error_msg: Some(tts_timeout_msg(timeout_ms)),
                            tts_rtf: None,
                        },
                        (Ok(()), Err(e)) => StreamedTtsResult {
                            caps: last_caps,
                            has_saved_audio: couplet_saved,
                            ok: false,
                            error_msg: Some(BilingualMsg {
                                ta: "ஒலி இயக்கத்தில் பிழை ஏற்பட்டது.".to_string(),
                                en: format!("Audio playback error: {e}"),
                            }),
                            tts_rtf: None,
                        },
                    }
                }));
            }

            let req = LlmRequest {
                query: launch.query.clone(),
                lang: launch.lang,
                age: launch.age,
                seed_kural: effective_seed_kural,
                grounded_kurals,
            };
            let llm_res = llm_client
                .stream_answer(&req, &task_cancel, llm_sent_tx)
                .await;

            let (done_res, streamed_tts, llm_status, answer_chars, mut pending_trace) =
                match llm_res {
                    Ok(llm_ans) => {
                        let out_g_t0 = Instant::now();
                        let out_guard = validate_output(
                            &llm_ans.text,
                            &verified_kurals,
                            launch.lang,
                            Some(&corpus),
                        );
                        let out_g_ms =
                            out_g_t0.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
                        let final_text = out_guard.text;
                        let answer_chars = final_text.chars().count();
                        let (answer_ta, answer_en) = match launch.lang {
                            kural_core::Language::Tamil => (final_text.clone(), String::new()),
                            kural_core::Language::English => (String::new(), final_text.clone()),
                        };
                        let ans = GroundedAnswer {
                            answer_ta,
                            answer_en,
                            cited_kurals: verified_kurals,
                            kb_hits: Vec::new(),
                            out_of_scope: false,
                            latency_ms: llm_ans.metrics.total_ms.min(u64::from(u32::MAX)) as u32,
                        };

                        let (gov_stats, gov_adj, gov_ms, first_audio_ms) = if tts_join.is_some() {
                            if let Ok(acc) = gov_accum.lock() {
                                (
                                    acc.stats.clone(),
                                    acc.adjustments.clone(),
                                    acc.governor_ms,
                                    acc.first_audio_ms.unwrap_or(0),
                                )
                            } else {
                                (SentenceGovernorStats::default(), Vec::new(), 0, 0)
                            }
                        } else {
                            let g_t0 = Instant::now();
                            let (_, adj, stats) = SentenceGovernor::new(gov_cfg.clone())
                                .govern_spoken_response(&final_text, launch.lang, launch.age, None);
                            let ms = g_t0.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
                            (stats, adj, ms, 0)
                        };

                        let mut all_flags = stage1.flags.clone();
                        merge_unique_strings(&mut all_flags, retrieval.guardrail_flags.clone());
                        merge_unique_strings(&mut all_flags, out_guard.flags);

                        let (g_stage, g_decision) =
                            if out_guard.decision != GuardrailDecision::Allow {
                                (GuardrailStage::Output, out_guard.decision)
                            } else if retrieval.guardrail_decision != GuardrailDecision::Allow {
                                (
                                    GuardrailStage::GroundedContext,
                                    retrieval.guardrail_decision,
                                )
                            } else {
                                (GuardrailStage::Output, GuardrailDecision::Allow)
                            };

                        let llm_ttft_ms = llm_ans.metrics.ttft_ms.min(u64::from(u32::MAX)) as u32;
                        let llm_total_ms = llm_ans.metrics.total_ms.min(u64::from(u32::MAX)) as u32;
                        let rec = TraceSpanRecord {
                            age_group: launch.age,
                            ui_lang: launch.lang,
                            route: "local_llm".to_string(),
                            query: launch.query.clone(),
                            stt_text: launch.stt_text.clone(),
                            parsed_kural_id: explicit_kural,
                            db_hit: retrieval.db_hit,
                            stage_latencies_ms: StageLatencies {
                                rrf_ms: retrieval.rrf_ms,
                                rerank_ms: retrieval.rerank_ms,
                                guardrail_ms: stage1_ms
                                    .saturating_add(retrieval.guardrail_ms)
                                    .saturating_add(out_g_ms),
                                governor_ms: gov_ms,
                                llm_ttft_ms,
                                llm_total_ms,
                                first_audio_ms,
                                embed_ms: llm_ttft_ms,
                                total_ms: turn_started
                                    .elapsed()
                                    .as_millis()
                                    .min(u128::from(u32::MAX))
                                    as u32,
                                ..StageLatencies::default()
                            },
                            cited_kurals: ans.cited_kurals.iter().map(|k| k.kural.number).collect(),
                            max_vec_cosine: retrieval.max_vec_cosine,
                            max_rrf_score: retrieval.max_rrf_score,
                            rerank_top_score: retrieval.rerank_top_score,
                            out_of_scope: ans.out_of_scope,
                            guardrail_stage: Some(g_stage.as_str().to_string()),
                            guardrail_decision: Some(g_decision.as_str().to_string()),
                            guardrail_flags: all_flags,
                            governance_adjustments: gov_adj,
                            sentence_governor_stats: Some(gov_stats),
                            tts_rtf: None,
                            error_reason: None,
                            degraded_mode,
                        };
                        (
                            Ok(ans),
                            tts_join.is_some(),
                            "ok".to_string(),
                            answer_chars,
                            Some(rec),
                        )
                    }
                    Err(AiError::Cancelled) => {
                        tracing::info!(
                            query = %launch.query.trim(),
                            ?effective_seed_kural,
                            db_hits = ?cited_nums,
                            "Local LLM turn cancelled before completion"
                        );
                        task_cancel.cancel();
                        audio.stop_playback_nowait();
                        if let Some(j) = tts_join {
                            j.abort();
                        }
                        let _ = internal_tx
                            .send(InternalMsg::TtsFinished {
                                tts_epoch,
                                nav_epoch,
                                target: kural_core::SpeakTarget::AiAnswer,
                                kural_number,
                                voice_turn_id: launch.turn_id,
                                has_saved_audio: false,
                                voice_loop_rearm: false,
                                ok: false,
                                error_msg: None,
                            })
                            .await;
                        return;
                    }
                    Err(err) => {
                        let err_code = categorize_llm_error(&err);
                        let err_s = format!("{err_code}: {err}");
                        tracing::warn!(
                            error = %err,
                            error_code = %err_code,
                            db_hit = retrieval.db_hit,
                            query = %launch.query.trim(),
                            ?effective_seed_kural,
                            db_hits = ?cited_nums,
                            "Local LLM inference failed"
                        );
                        if !full_turn_cache_hit.load(Ordering::Acquire) {
                            task_cancel.cancel();
                            audio.stop_playback_nowait();
                            if let Some(j) = tts_join {
                                j.abort();
                            }
                            if launch.should_stream_tts {
                                let _ = internal_tx
                                    .send(InternalMsg::TtsFinished {
                                        tts_epoch,
                                        nav_epoch,
                                        target: kural_core::SpeakTarget::AiAnswer,
                                        kural_number,
                                        voice_turn_id: launch.turn_id,
                                        has_saved_audio: false,
                                        voice_loop_rearm: false,
                                        ok: false,
                                        error_msg: None,
                                    })
                                    .await;
                            }
                            tts_join = None;
                        }
                        let total_ms =
                            turn_started.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
                        if !verified_kurals.is_empty() {
                            let fallback_ans =
                                build_verified_db_fallback_answer(&verified_kurals, &err, total_ms);
                            let chars = fallback_ans.answer_en.chars().count();
                            let rec = TraceSpanRecord {
                                age_group: launch.age,
                                ui_lang: launch.lang,
                                route: "db_fallback".to_string(),
                                query: launch.query.clone(),
                                stt_text: launch.stt_text.clone(),
                                parsed_kural_id: explicit_kural,
                                db_hit: retrieval.db_hit,
                                stage_latencies_ms: StageLatencies {
                                    rrf_ms: retrieval.rrf_ms,
                                    rerank_ms: retrieval.rerank_ms,
                                    guardrail_ms: stage1_ms.saturating_add(retrieval.guardrail_ms),
                                    total_ms,
                                    ..StageLatencies::default()
                                },
                                cited_kurals: fallback_ans
                                    .cited_kurals
                                    .iter()
                                    .map(|k| k.kural.number)
                                    .collect(),
                                max_vec_cosine: retrieval.max_vec_cosine,
                                max_rrf_score: retrieval.max_rrf_score,
                                rerank_top_score: retrieval.rerank_top_score,
                                out_of_scope: false,
                                guardrail_stage: Some(
                                    GuardrailStage::GroundedContext.as_str().to_string(),
                                ),
                                guardrail_decision: Some(
                                    retrieval.guardrail_decision.as_str().to_string(),
                                ),
                                guardrail_flags: retrieval.guardrail_flags.clone(),
                                governance_adjustments: Vec::new(),
                                sentence_governor_stats: None,
                                tts_rtf: None,
                                error_reason: Some(err_s.clone()),
                                degraded_mode: true,
                            };
                            (
                                Ok(fallback_ans),
                                full_turn_cache_hit.load(Ordering::Acquire),
                                format!("db_fallback_after_err: {err_s}"),
                                chars,
                                Some(rec),
                            )
                        } else {
                            let rec = TraceSpanRecord {
                                age_group: launch.age,
                                ui_lang: launch.lang,
                                route: "local_llm_error".to_string(),
                                query: launch.query.clone(),
                                stt_text: launch.stt_text.clone(),
                                parsed_kural_id: explicit_kural,
                                db_hit: false,
                                stage_latencies_ms: StageLatencies {
                                    rrf_ms: retrieval.rrf_ms,
                                    rerank_ms: retrieval.rerank_ms,
                                    guardrail_ms: stage1_ms.saturating_add(retrieval.guardrail_ms),
                                    total_ms,
                                    ..StageLatencies::default()
                                },
                                cited_kurals: Vec::new(),
                                max_vec_cosine: retrieval.max_vec_cosine,
                                max_rrf_score: retrieval.max_rrf_score,
                                rerank_top_score: retrieval.rerank_top_score,
                                out_of_scope: false,
                                guardrail_stage: Some(
                                    GuardrailStage::GroundedContext.as_str().to_string(),
                                ),
                                guardrail_decision: Some(
                                    retrieval.guardrail_decision.as_str().to_string(),
                                ),
                                guardrail_flags: retrieval.guardrail_flags.clone(),
                                governance_adjustments: Vec::new(),
                                sentence_governor_stats: None,
                                tts_rtf: None,
                                error_reason: Some(err_s.clone()),
                                degraded_mode: true,
                            };
                            (
                                Err(local_llm_unavailable_msg(&err, !retrieval.db_hit)),
                                full_turn_cache_hit.load(Ordering::Acquire),
                                format!("error: {err_s}"),
                                0,
                                Some(rec),
                            )
                        }
                    }
                };

            if let Some(mut rec) = pending_trace.take() {
                if let Some(mut rtf_rx) = synth_rtf_rx.take() {
                    rec.tts_rtf = rtf_rx.try_recv().ok().flatten();
                }
                record_llm_trace_span(&trace_sink, rec);
            }

            tracing::info!(
                query = %launch.query.trim(),
                ?effective_seed_kural,
                db_hits = ?cited_nums,
                llm_status = %llm_status,
                answer_chars,
                streamed_tts,
                tts_enabled = launch.should_stream_tts,
                "End-to-end AI Q&A turn finished"
            );

            match launch.target_kind {
                LlmTurnKind::Voice {
                    session_id,
                    nav_epoch: voice_nav_epoch,
                } => {
                    let _ = internal_tx
                        .send(InternalMsg::VoiceAiDone {
                            session_id,
                            nav_epoch: voice_nav_epoch,
                            turn_id: launch.turn_id,
                            seed_kural: effective_seed_kural,
                            lang: launch.lang,
                            already_streamed_tts: streamed_tts,
                            result: done_res,
                        })
                        .await;
                }
                LlmTurnKind::Text { ai_epoch } => {
                    let _ = internal_tx
                        .send(InternalMsg::TextAiDone {
                            ai_epoch,
                            query: launch.query,
                            turn_id: launch.turn_id,
                            already_streamed_tts: streamed_tts,
                            result: done_res,
                        })
                        .await;
                }
            }

            if let Some(j) = tts_join {
                let outcome = j.await.unwrap_or(StreamedTtsResult {
                    caps: None,
                    has_saved_audio: false,
                    ok: false,
                    error_msg: None,
                    tts_rtf: None,
                });
                if let Some(rtf) = outcome.tts_rtf {
                    tracing::debug!(tts_rtf = rtf, "Streamed TTS playback finished");
                }
                if let Some(caps) = outcome.caps {
                    let _ = internal_tx.send(InternalMsg::SpeechCapsUpdated(caps)).await;
                }
                let _ = internal_tx
                    .send(InternalMsg::TtsFinished {
                        tts_epoch,
                        nav_epoch,
                        target: kural_core::SpeakTarget::AiAnswer,
                        kural_number,
                        voice_turn_id: launch.turn_id,
                        has_saved_audio: outcome.has_saved_audio,
                        voice_loop_rearm: launch.voice_loop_rearm,
                        ok: outcome.ok,
                        error_msg: outcome.error_msg,
                    })
                    .await;
            }
        });

        self.active_ai_task = Some(handle);
        self.active_ai_cancel = Some(cancel.clone());
        if let Some(rx) = tts_done_rx {
            let tts_watch = tokio::spawn(async move {
                let _ = rx.await;
            });
            self.active_tts_task = Some((tts_watch, cancel));
        }
    }

    fn run_text_search(&mut self, query: String, division_id: Option<u8>) {
        self.search_epoch = self.search_epoch.wrapping_add(1);
        let search_epoch = self.search_epoch;
        let corpus = self.corpus.clone();
        let min_cos = self.config.ai.min_vec_candidate_cosine;
        let internal_tx = self.internal_tx.clone();
        let is_kids = self.state.screen == AppScreen::Kids;
        tokio::spawn(async move {
            let res = tokio::task::spawn_blocking(move || {
                let fetch_limit = if is_kids {
                    TEXT_SEARCH_LIMIT.saturating_mul(3)
                } else {
                    TEXT_SEARCH_LIMIT
                };
                let mut outcome = corpus
                    .search_hybrid_rrf(&query, division_id, min_cos, RRF_K, fetch_limit)
                    .map(|h| h.outcome)
                    .map_err(|e| e.to_string())?;
                if is_kids {
                    outcome
                        .hits
                        .retain(|hit| hit.kural.division_id != 3 && hit.kural.number <= 1080);
                    if outcome.hits.is_empty()
                        && division_id != Some(3)
                        && is_kids_love_search_query(&query)
                        && let Ok(adhikaram_8) = corpus.get_kurals_by_adhikaram(8)
                    {
                        outcome.did_you_mean = None;
                        outcome.hits = adhikaram_8
                            .into_iter()
                            .filter(|k| k.division_id != 3 && k.number <= 1080)
                            .map(|kural| SearchHit {
                                kural,
                                match_kind: SearchMatchKind::AdhikaramMatch,
                                score: 1.0,
                            })
                            .collect();
                    }
                    outcome.hits.truncate(TEXT_SEARCH_LIMIT);
                }
                Ok(outcome)
            })
            .await
            .unwrap_or_else(|e| Err(e.to_string()));
            let _ = internal_tx
                .send(InternalMsg::SearchDone {
                    search_epoch,
                    result: res,
                })
                .await;
        });
    }

    fn default_content_target(&self) -> Option<kural_core::SpeakTarget> {
        if matches!(self.state.modal, Some(ModalKind::KidsStory)) {
            return Some(kural_core::SpeakTarget::KuttyStory);
        }
        if matches!(self.state.modal, Some(ModalKind::YouthDeepDive)) {
            return Some(kural_core::SpeakTarget::YouthBriefing);
        }
        match self.state.screen {
            AppScreen::Start | AppScreen::Practice => None,
            AppScreen::Kids => Some(kural_core::SpeakTarget::KuralAndMeaning),
            AppScreen::Youth => Some(kural_core::SpeakTarget::KuralAndMeaning),
            AppScreen::Adult => Some(kural_core::SpeakTarget::KuralAndMeaning),
        }
    }

    fn content_audio_key(&self, target: kural_core::SpeakTarget) -> ContentAudioKey {
        ContentAudioKey {
            screen: self.state.screen,
            kural_number: self.state.current_kural.kural.number,
            lang: self.state.prefs.lang,
            effective_scholar: self.state.effective_scholar,
            target,
        }
    }

    fn trigger_auto_playback_for_current_content(&mut self, force: bool) {
        let Some(target) = self.default_content_target() else {
            self.active_content_key = None;
            self.state.can_replay_tts = false;
            self.state.playback_status = AudioPlaybackStatus::Idle;
            self.publish_snapshot();
            return;
        };

        let key = self.content_audio_key(target);
        if !force
            && self.active_content_key == Some(key)
            && matches!(
                self.state.playback_status,
                AudioPlaybackStatus::Loading
                    | AudioPlaybackStatus::Playing
                    | AudioPlaybackStatus::Completed
                    | AudioPlaybackStatus::Replaying
            )
        {
            return;
        }

        self.active_content_key = Some(key);
        self.state.can_replay_tts = false;

        if !self.state.prefs.auto_speak_text || !self.audio.health().output_ok {
            self.state.playback_status = AudioPlaybackStatus::FallbackReady;
            self.publish_snapshot();
            return;
        }

        self.state.playback_status = AudioPlaybackStatus::Loading;
        self.publish_snapshot();
        self.start_speak_target(target);
    }

    fn start_speak_target(&mut self, target: kural_core::SpeakTarget) {
        let lang = self.state.prefs.lang;
        let Some(raw_payload) = build_speech_payload(
            &self.state.current_kural,
            self.state.screen,
            target,
            lang,
            self.state.effective_scholar,
            self.state.prefs.speech_speed,
            self.last_ai_answer.as_ref(),
        ) else {
            return;
        };
        let Some((payload, gov_adjustments)) = govern_speech_payload(
            raw_payload,
            &self.state.current_kural,
            self.state.screen,
            target,
            self.state.effective_scholar,
            self.last_ai_answer.as_ref(),
            &self.config.governance,
        ) else {
            return;
        };
        if !gov_adjustments.is_empty() {
            tracing::debug!(
                ?gov_adjustments,
                "SentenceGovernor adjusted pre-TTS payload"
            );
            self.trace_sink.try_record(RagTraceSpan {
                trace_id: next_trace_id(),
                timestamp_utc: current_utc_rfc3339(),
                age_group: active_age_for_screen(self.state.screen, self.state.prefs.default_age),
                ui_lang: lang,
                route: "sentence_governor_tts".to_string(),
                redacted_query: format!(
                    "tts:{target:?}:#{}",
                    self.state.current_kural.kural.number
                ),
                stage_latencies_ms: kural_ai::StageLatencies::default(),
                cited_kurals: vec![self.state.current_kural.kural.number],
                max_vec_cosine: 1.0,
                max_rrf_score: 1.0,
                rerank_top_score: None,
                out_of_scope: false,
                guardrail_flags: Vec::new(),
                governance_adjustments: gov_adjustments,
                degraded_mode: self.state.system_health.degraded_reason.is_some(),
                ..RagTraceSpan::default()
            });
        }
        if let kural_core::SpeakTarget::ScholarCommentary(req) = target
            && req == Scholar::Parimel
            && self.state.current_kural.kural.meaning_parimel.is_none()
            && self.state.requested_scholar != Scholar::Parimel
        {
            self.emit_event(UiTransientEvent::CommentaryFallbackNotice {
                requested: Scholar::Parimel,
                effective: Scholar::MuVa,
                notice_ta: PARIMEL_FALLBACK_NOTICE.ta.to_string(),
                notice_en: PARIMEL_FALLBACK_NOTICE.en.to_string(),
            });
        }
        let persona = target_persona_code(self.state.screen, target);
        self.speak_raw_chunks(payload.chunks, lang, target, persona, None, false);
    }

    fn speak_custom_text(
        &mut self,
        text: String,
        lang: kural_core::Language,
        label: Option<String>,
    ) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        self.pending_loop_rearm = None;
        self.cancel_active_capture();
        self.cancel_active_tts();
        self.nav_epoch = self.nav_epoch.wrapping_add(1);
        let spoken_lang = detect_text_language(trimmed, lang);
        self.state.active_replay_label = label;
        self.publish_snapshot();
        self.speak_raw_chunks(
            vec![trimmed.to_string()],
            spoken_lang,
            kural_core::SpeakTarget::AiAnswer,
            4,
            None,
            false,
        );
    }

    fn start_replay_last_tts(&mut self) {
        if matches!(
            self.state.playback_status,
            AudioPlaybackStatus::Loading
                | AudioPlaybackStatus::Playing
                | AudioPlaybackStatus::Replaying
        ) {
            return;
        }
        if !self.state.can_replay_tts {
            self.emit_event(UiTransientEvent::InfoToast {
                message_ta: NOTHING_TO_REPLAY_NOTICE.ta.to_string(),
                message_en: NOTHING_TO_REPLAY_NOTICE.en.to_string(),
            });
            return;
        }
        self.pending_loop_rearm = None;
        self.cancel_active_capture();
        self.cancel_active_tts();
        self.nav_epoch = self.nav_epoch.wrapping_add(1);

        let lang = self.state.prefs.lang;
        let speed = effective_tts_speed(self.state.prefs.speech_speed, self.state.screen);
        let notice = REPLAY_AUDIO_NOTICE;
        let label = match lang {
            kural_core::Language::Tamil => notice.ta,
            kural_core::Language::English => notice.en,
        };
        self.state.playback_status = AudioPlaybackStatus::Replaying;
        self.state.active_replay_label = Some(label.to_string());
        self.publish_snapshot();
        self.emit_event(UiTransientEvent::InfoToast {
            message_ta: notice.ta.to_string(),
            message_en: notice.en.to_string(),
        });

        let audio = self.audio.clone();
        let internal_tx = self.internal_tx.clone();
        let tts_epoch = self.tts_epoch;
        let nav_epoch = self.nav_epoch;
        let kural_num = self.state.current_kural.kural.number;
        let cancel = CancellationToken::new();
        let task_cancel = cancel.clone();
        let handle = tokio::spawn(async move {
            if task_cancel.is_cancelled() {
                return;
            }
            let res = audio.play_last_completed_tts(speed).await;
            if task_cancel.is_cancelled() {
                return;
            }
            let (ok, error_msg) = match res {
                Ok(()) => (true, None),
                Err(AudioError::Cancelled) => (false, None),
                Err(e) => (
                    false,
                    Some(BilingualMsg {
                        ta: "ஒலி இயக்கத்தில் பிழை ஏற்பட்டது.".to_string(),
                        en: format!("Audio playback error: {e}"),
                    }),
                ),
            };
            let _ = internal_tx
                .send(InternalMsg::TtsFinished {
                    tts_epoch,
                    nav_epoch,
                    target: kural_core::SpeakTarget::KuralOnly,
                    kural_number: kural_num,
                    voice_turn_id: None,
                    has_saved_audio: ok,
                    voice_loop_rearm: false,
                    ok,
                    error_msg,
                })
                .await;
        });
        self.active_tts_task = Some((handle, cancel));
    }

    fn start_replay_voice_turn(&mut self, turn_id: Option<u64>, mode: VoiceReplayMode) {
        let resolved = match turn_id {
            Some(id) => self
                .state
                .recent_voice_turns
                .iter()
                .find(|t| t.id == id)
                .cloned(),
            None => self.state.recent_voice_turns.last().cloned(),
        };
        let Some(turn) = resolved else {
            self.emit_event(UiTransientEvent::InfoToast {
                message_ta: NOTHING_TO_REPLAY_NOTICE.ta.to_string(),
                message_en: NOTHING_TO_REPLAY_NOTICE.en.to_string(),
            });
            return;
        };
        let available = match mode {
            VoiceReplayMode::UserVoiceOnly => turn.has_user_audio,
            VoiceReplayMode::AiReplyOnly => turn.has_ai_audio,
            VoiceReplayMode::FullExchange => turn.has_user_audio && turn.has_ai_audio,
        };
        if !available {
            self.emit_event(UiTransientEvent::InfoToast {
                message_ta: NOTHING_TO_REPLAY_NOTICE.ta.to_string(),
                message_en: NOTHING_TO_REPLAY_NOTICE.en.to_string(),
            });
            return;
        }

        self.pending_loop_rearm = None;
        self.cancel_active_capture();
        self.cancel_active_tts();
        self.nav_epoch = self.nav_epoch.wrapping_add(1);

        let lang = self.state.prefs.lang;
        let speed = effective_tts_speed(self.state.prefs.speech_speed, self.state.screen);
        let notice = match mode {
            VoiceReplayMode::UserVoiceOnly => REPLAY_USER_VOICE_NOTICE,
            VoiceReplayMode::AiReplyOnly => REPLAY_AUDIO_NOTICE,
            VoiceReplayMode::FullExchange => REPLAY_FULL_EXCHANGE_NOTICE,
        };
        let label = match lang {
            kural_core::Language::Tamil => notice.ta,
            kural_core::Language::English => notice.en,
        };
        self.state.active_replay_label = Some(label.to_string());
        self.publish_snapshot();
        self.emit_event(UiTransientEvent::InfoToast {
            message_ta: notice.ta.to_string(),
            message_en: notice.en.to_string(),
        });

        let audio = self.audio.clone();
        let internal_tx = self.internal_tx.clone();
        let tts_epoch = self.tts_epoch;
        let nav_epoch = self.nav_epoch;
        let kural_num = self.state.current_kural.kural.number;
        let resolved_id = turn.id;
        let cancel = CancellationToken::new();
        let task_cancel = cancel.clone();
        let handle = tokio::spawn(async move {
            if task_cancel.is_cancelled() {
                return;
            }
            let res = audio.play_voice_turn(Some(resolved_id), mode, speed).await;
            if task_cancel.is_cancelled() {
                return;
            }
            let (ok, error_msg) = match res {
                Ok(()) => (true, None),
                Err(AudioError::Cancelled) => (false, None),
                Err(e) => (
                    false,
                    Some(BilingualMsg {
                        ta: "ஒலி இயக்கத்தில் பிழை ஏற்பட்டது.".to_string(),
                        en: format!("Audio playback error: {e}"),
                    }),
                ),
            };
            let _ = internal_tx
                .send(InternalMsg::TtsFinished {
                    tts_epoch,
                    nav_epoch,
                    target: kural_core::SpeakTarget::AiAnswer,
                    kural_number: kural_num,
                    voice_turn_id: None,
                    has_saved_audio: false,
                    voice_loop_rearm: false,
                    ok,
                    error_msg,
                })
                .await;
        });
        self.active_tts_task = Some((handle, cancel));
    }

    fn set_voice_to_voice_loop(&mut self, enabled: bool) {
        self.pending_loop_rearm = None;
        self.consecutive_silence_timeouts = 0;
        self.state.voice_to_voice_loop = enabled;
        self.publish_snapshot();
        let notice = if enabled {
            VOICE_LOOP_ON_NOTICE
        } else {
            VOICE_LOOP_OFF_NOTICE
        };
        self.emit_event(UiTransientEvent::InfoToast {
            message_ta: notice.ta.to_string(),
            message_en: notice.en.to_string(),
        });
        if enabled {
            self.rearm_voice_loop_when_ready(self.tts_epoch);
        } else {
            self.cancel_active_capture();
        }
    }

    fn disarm_voice_loop(&mut self) {
        self.pending_loop_rearm = None;
        self.consecutive_silence_timeouts = 0;
        self.state.voice_to_voice_loop = false;
        self.state.active_replay_label = None;
    }

    fn rearm_voice_loop_when_ready(&mut self, expected_tts_epoch: u64) {
        if !self.state.voice_to_voice_loop {
            self.pending_loop_rearm = None;
            return;
        }
        let live_state = *self.audio.subscribe_state().borrow();
        if live_state == AudioState::Idle
            && self.active_tts_task.is_none()
            && self.active_voice_task.is_none()
        {
            self.pending_loop_rearm = None;
            self.start_voice_command();
        } else {
            self.pending_loop_rearm = Some(expected_tts_epoch);
        }
    }

    fn speak_raw_chunks(
        &mut self,
        chunks: Vec<String>,
        lang: kural_core::Language,
        target: kural_core::SpeakTarget,
        persona_code: u8,
        voice_turn_id: Option<u64>,
        voice_loop_rearm: bool,
    ) {
        self.cancel_active_tts();
        self.state.can_replay_tts = false;
        self.state.playback_status = AudioPlaybackStatus::Loading;
        self.publish_snapshot();
        let tts_epoch = self.tts_epoch;
        let nav_epoch = self.nav_epoch;
        let kural_number = self.state.current_kural.kural.number;
        let speed = effective_tts_speed(self.state.prefs.speech_speed, self.state.screen);
        let speed_pct = (speed * 100.0).round() as u32;
        let content = chunks.join("\n");
        let keyed_content = format!("s{speed_pct}:{content}");
        let u64_key = compute_tts_cache_key(
            hash_tts_content(&keyed_content),
            lang_code(lang),
            persona_code,
            self.active_tts_model_fingerprint,
        );

        let cancel = CancellationToken::new();
        let worker_cancel = cancel.clone();
        let task_cancel = cancel.clone();
        let (pcm_tx, pcm_rx) = mpsc::channel(8);
        let audio = self.audio.clone();
        let ai_worker = self.ai_worker.clone();
        let internal_tx = self.internal_tx.clone();
        let needs_turn_slot = voice_turn_id.is_some_and(|tid| {
            self.state
                .recent_voice_turns
                .iter()
                .any(|t| t.id == tid && !t.has_user_audio)
        });

        let handle = tokio::spawn(async move {
            let hit = audio.play_cached_tts_by_key(u64_key, speed).await;
            let (ok, has_saved_audio, error_msg) = if task_cancel.is_cancelled() {
                (false, false, None)
            } else if let Ok(true) = hit {
                if let Some(tid) = voice_turn_id {
                    if needs_turn_slot {
                        let _ = audio
                            .record_voice_turn_user(tid, Arc::from([0.0_f32]))
                            .await;
                    }
                    let _ = audio.attach_cached_tts_to_voice_turn(tid, u64_key).await;
                }
                (true, true, None)
            } else if matches!(hit, Err(AudioError::Cancelled)) {
                (false, false, None)
            } else {
                let synth_fut =
                    ai_worker.speak_collecting(chunks, lang, speed, worker_cancel, pcm_tx);
                let play_fut = audio.play_pcm_stream(pcm_rx, None);
                let (synth_res, play_res) = tokio::join!(synth_fut, play_fut);

                match (play_res, synth_res) {
                    (Ok(()), Ok((caps, maybe_pcm))) => {
                        let _ = internal_tx.send(InternalMsg::SpeechCapsUpdated(caps)).await;
                        let mut saved_audio = false;
                        if !task_cancel.is_cancelled()
                            && let Some((pcm, sr)) = maybe_pcm
                            && !pcm.is_empty()
                        {
                            let arc_pcm: Arc<[i16]> = Arc::from(pcm);
                            if audio
                                .commit_completed_tts_with_speed(
                                    u64_key,
                                    arc_pcm.clone(),
                                    sr,
                                    speed,
                                )
                                .await
                                .is_ok()
                            {
                                saved_audio = true;
                            }
                            if let Some(tid) = voice_turn_id {
                                if needs_turn_slot {
                                    let _ = audio
                                        .record_voice_turn_user(tid, Arc::from([0.0_f32]))
                                        .await;
                                }
                                let _ = audio
                                    .attach_voice_turn_ai_with_speed(tid, arc_pcm, sr, speed)
                                    .await;
                            }
                        }
                        (true, saved_audio, None)
                    }
                    (Err(AudioError::Cancelled), _) | (_, Err(kural_ai::AiError::Cancelled)) => {
                        (false, false, None)
                    }
                    (Err(e), _) => (
                        false,
                        false,
                        Some(BilingualMsg {
                            ta: "ஒலி இயக்கத்தில் பிழை ஏற்பட்டது.".to_string(),
                            en: format!("Audio playback error: {e}"),
                        }),
                    ),
                    (Ok(()), Err(AiError::Timeout { timeout_ms, .. })) => {
                        (false, false, Some(tts_timeout_msg(timeout_ms)))
                    }
                    (Ok(()), Err(e)) => (
                        false,
                        false,
                        Some(BilingualMsg {
                            ta: "ஒலி இயக்கத்தில் பிழை ஏற்பட்டது.".to_string(),
                            en: format!("Audio playback error: {e}"),
                        }),
                    ),
                }
            };

            let _ = internal_tx
                .send(InternalMsg::TtsFinished {
                    tts_epoch,
                    nav_epoch,
                    target,
                    kural_number,
                    voice_turn_id,
                    has_saved_audio,
                    voice_loop_rearm,
                    ok,
                    error_msg,
                })
                .await;
        });

        self.active_tts_task = Some((handle, cancel));
    }

    fn cancel_practice_audio_only(&mut self) {
        self.practice_epoch = self.practice_epoch.wrapping_add(1);
        if let Some((handle, token)) = self.active_practice_task.take() {
            token.cancel();
            handle.abort();
        }
        self.cancel_active_tts();
    }

    fn cancel_practice_task(&mut self) {
        self.cancel_practice_audio_only();
        self.cancel_active_capture();
    }

    fn practice_capture_max_ms(&self) -> u32 {
        let stage = self
            .state
            .practice
            .as_ref()
            .map(|p| p.stage)
            .unwrap_or(PracticeStage::AskWhichKural);
        match stage {
            PracticeStage::ListenRecitation => {
                self.config.audio.max_command_duration_ms.max(14_000)
            }
            PracticeStage::AskWhichKural
            | PracticeStage::AskAnother
            | PracticeStage::DeliverFeedback
            | PracticeStage::PlayingStory
            | PracticeStage::Evaluating => 8_000,
        }
    }

    fn enter_practice_mode(&mut self) {
        self.disarm_voice_loop();
        self.cancel_active_ai();
        self.cancel_practice_task();
        self.bump_nav_interrupt();

        if self.state.screen != AppScreen::Practice {
            self.practice_prev_state = Some(PreviousScreenState {
                screen: self.state.screen,
                lang: self.state.prefs.lang,
                kural_number: self.state.current_kural.kural.number,
                requested_scholar: self.state.requested_scholar,
                active_filter: self.state.active_filter.clone(),
                modal: self.state.modal,
            });
        }

        let caller_screen = match self.practice_prev_state.as_ref().map(|p| p.screen) {
            Some(s @ (AppScreen::Kids | AppScreen::Youth | AppScreen::Adult)) => s,
            _ => AppScreen::from(self.state.prefs.default_age),
        };
        let age_tier = active_age_for_screen(caller_screen, self.state.prefs.default_age);
        let ui_lang = self.state.prefs.lang;

        self.state.modal = None;
        self.state.screen = AppScreen::Practice;
        self.state.playback_status = AudioPlaybackStatus::Idle;
        self.state.can_replay_tts = false;
        self.state.active_replay_label = None;
        self.state.practice = Some(PracticeSessionSnapshot {
            caller_screen,
            age_tier,
            stage: PracticeStage::AskWhichKural,
            recite_lang: ui_lang,
            target_kural_number: None,
            target_couplet_line1: String::new(),
            target_couplet_line2: String::new(),
            target_meaning: String::new(),
            last_transcript: String::new(),
            diff: None,
            prompt_text_ta: ask_which_kural_prompt(kural_core::Language::Tamil).to_string(),
            prompt_text_en: ask_which_kural_prompt(kural_core::Language::English).to_string(),
            feedback_summary_ta: String::new(),
            feedback_summary_en: String::new(),
            story_title: None,
            story_body: None,
            story_moral: None,
            showing_story: false,
            clarify_attempts: 0,
            turn_count: 0,
        });
        self.publish_snapshot();
        self.spawn_practice_prompt_and_then(
            vec![(ask_which_kural_prompt(ui_lang).to_string(), ui_lang)],
            PracticePromptNext::ListenSelection,
        );
    }

    fn exit_practice_to_previous(&mut self) {
        self.disarm_voice_loop();
        self.cancel_active_ai();
        self.cancel_practice_task();
        self.bump_nav_interrupt();
        self.state.practice = None;

        if let Some(prev) = self.practice_prev_state.take() {
            let lang_changed = self.state.prefs.lang != prev.lang;
            self.state.screen = prev.screen;
            self.state.prefs.lang = prev.lang;
            self.state.requested_scholar = prev.requested_scholar;
            self.state.active_filter = prev.active_filter.clone();
            self.state.modal = prev.modal;

            if lang_changed {
                let worker = self.ai_worker.clone();
                let internal_tx = self.internal_tx.clone();
                let target_lang = prev.lang;
                tokio::spawn(async move {
                    if let Ok(caps) = worker.ensure_language(target_lang).await {
                        let _ = internal_tx.send(InternalMsg::SpeechCapsUpdated(caps)).await;
                    }
                });
            }

            if let Some(ref filter) = prev.active_filter {
                let kids_only = prev.screen == AppScreen::Kids;
                self.pool = self
                    .corpus
                    .get_pool_numbers_for_filter(Some(filter), kids_only)
                    .unwrap_or_else(|_| (1..=1330).collect());
            } else {
                self.pool = default_pool_or_fallback(&self.corpus, prev.screen, prev.kural_number)
                    .unwrap_or_else(|_| (1..=1330).collect());
            }

            if let Ok(full) = self.corpus.get_kural_full(prev.kural_number) {
                self.state.current_kural = full;
            }
            self.state.pool_len = self.pool.len();
            self.state.pool_idx = find_kural_idx(&self.pool, self.state.current_kural.kural.number);
            self.update_effective_scholar_and_notify(prev.screen == AppScreen::Adult);
            self.state.playback_status = if prev.screen == AppScreen::Start {
                AudioPlaybackStatus::Idle
            } else {
                AudioPlaybackStatus::FallbackReady
            };
            self.state.can_replay_tts = false;
            self.flush_prefs_async();
        } else {
            self.state.screen = AppScreen::from(self.state.prefs.default_age);
        }
        self.publish_snapshot();
    }

    fn reset_practice_another(&mut self) {
        if self.state.screen != AppScreen::Practice {
            return;
        }
        self.cancel_practice_task();
        self.bump_nav_interrupt();
        let ui_lang = self.state.prefs.lang;
        if let Some(session) = self.state.practice.as_mut() {
            session.stage = PracticeStage::AskWhichKural;
            session.target_kural_number = None;
            session.target_couplet_line1.clear();
            session.target_couplet_line2.clear();
            session.target_meaning.clear();
            session.last_transcript.clear();
            session.diff = None;
            session.feedback_summary_ta.clear();
            session.feedback_summary_en.clear();
            session.story_title = None;
            session.story_body = None;
            session.story_moral = None;
            session.showing_story = false;
            session.clarify_attempts = 0;
            session.turn_count = session.turn_count.saturating_add(1);
            session.prompt_text_ta =
                ask_which_kural_prompt(kural_core::Language::Tamil).to_string();
            session.prompt_text_en =
                ask_which_kural_prompt(kural_core::Language::English).to_string();
        }
        self.publish_snapshot();
        self.spawn_practice_prompt_and_then(
            vec![(ask_which_kural_prompt(ui_lang).to_string(), ui_lang)],
            PracticePromptNext::ListenSelection,
        );
    }

    fn sync_practice_ui_language(&mut self, lang: kural_core::Language) {
        let Some(session) = self.state.practice.as_mut() else {
            return;
        };
        session.recite_lang = lang;
        let selected_num = session.target_kural_number;
        let tier = session.age_tier;
        if let Some(num) = selected_num
            && let Ok(full) = self.corpus.get_kural_full(num)
        {
            Self::populate_practice_target_fields(session, &full, lang, lang, tier);
        }
        self.publish_snapshot();
    }

    fn toggle_practice_recite_lang(&mut self) {
        if self.state.screen != AppScreen::Practice {
            return;
        }
        let ui_lang = self.state.prefs.lang;
        let Some(session) = self.state.practice.as_mut() else {
            return;
        };
        session.recite_lang = match session.recite_lang {
            kural_core::Language::English => kural_core::Language::Tamil,
            kural_core::Language::Tamil => kural_core::Language::English,
        };
        let next_recite = session.recite_lang;
        let tier = session.age_tier;
        if let Some(num) = session.target_kural_number
            && let Ok(full) = self.corpus.get_kural_full(num)
        {
            Self::populate_practice_target_fields(session, &full, ui_lang, next_recite, tier);
        }
        self.publish_snapshot();
    }

    fn populate_practice_target_fields(
        session: &mut PracticeSessionSnapshot,
        full: &FullKural,
        ui_lang: kural_core::Language,
        recite_lang: kural_core::Language,
        tier: AgeGroup,
    ) {
        session.target_kural_number = Some(full.kural.number);
        match recite_lang {
            kural_core::Language::Tamil => {
                session.target_couplet_line1 = full.kural.line1_ta.clone();
                session.target_couplet_line2 = full.kural.line2_ta.clone();
            }
            kural_core::Language::English => {
                let c = full.kural.couplet_en.trim();
                if c.is_empty() {
                    session.target_couplet_line1 = full.kural.translation_en.clone();
                    session.target_couplet_line2.clear();
                } else {
                    session.target_couplet_line1 = c.to_string();
                    session.target_couplet_line2.clear();
                }
            }
        }
        session.target_meaning = match ui_lang {
            kural_core::Language::Tamil => {
                if tier == AgeGroup::Kids
                    && let Some(ch) = full.child.as_ref()
                    && !ch.simple_meaning_ta.trim().is_empty()
                {
                    ch.simple_meaning_ta.clone()
                } else {
                    full.kural.meaning_mu_va.clone()
                }
            }
            kural_core::Language::English => {
                if tier == AgeGroup::Kids
                    && let Some(ch) = full.child.as_ref()
                    && !ch.simple_meaning_en.trim().is_empty()
                {
                    ch.simple_meaning_en.clone()
                } else if !full.kural.translation_en.trim().is_empty() {
                    full.kural.translation_en.clone()
                } else {
                    full.kural.explanation_en.clone()
                }
            }
        };
        if tier == AgeGroup::Kids
            && let Some(ch) = full.child.as_ref()
        {
            match ui_lang {
                kural_core::Language::Tamil => {
                    session.story_title = Some(ch.story_title_ta.clone());
                    session.story_body = Some(ch.kutty_story_ta.clone());
                    session.story_moral = Some(ch.moral_ta.clone());
                }
                kural_core::Language::English => {
                    session.story_title = Some(ch.story_title_en.clone());
                    session.story_body = Some(ch.kutty_story_en.clone());
                    session.story_moral = Some(ch.moral_en.clone());
                }
            }
        }
    }

    fn start_practice_capture(&mut self, capture_mode: CaptureMode, owner: VoiceCaptureOwner) {
        if self.state.screen != AppScreen::Practice {
            return;
        }
        if self.active_voice_task.is_some()
            || matches!(
                self.state.audio_state,
                AudioState::Listening | AudioState::CapturingSpeech | AudioState::Processing
            )
        {
            return;
        }
        self.cancel_practice_audio_only();
        let (stt_lang, trailing_silence_ms) = match self.state.practice.as_ref() {
            Some(p) if p.stage == PracticeStage::ListenRecitation => {
                (p.recite_lang, Some(2_000_u32))
            }
            _ => (self.state.prefs.lang, Some(1_400_u32)),
        };
        self.start_voice_command_with_mode_and_lang_and_silence(
            capture_mode,
            owner,
            VoiceOrigin::Practice,
            stt_lang,
            trailing_silence_ms,
        );
    }

    fn spawn_practice_prompt_and_then(
        &mut self,
        segments: Vec<(String, kural_core::Language)>,
        next: PracticePromptNext,
    ) {
        self.cancel_practice_audio_only();
        let practice_epoch = self.practice_epoch;
        let auto_speak = self.state.prefs.auto_speak_text && !self.state.prefs.muted;
        let active_tts_loaded = self.state.system_health.active_tts_loaded;
        let speed = self.practice_tts_speed();
        let persona_code = self.practice_persona_code();
        let model_fingerprint = self.active_tts_model_fingerprint;
        let ai_worker = self.ai_worker.clone();
        let audio = self.audio.clone();
        let internal_tx = self.internal_tx.clone();
        let cancel = CancellationToken::new();
        let task_cancel = cancel.clone();

        let handle = tokio::spawn(async move {
            if auto_speak
                && !speak_practice_segments(
                    &ai_worker,
                    &audio,
                    &segments,
                    speed,
                    persona_code,
                    model_fingerprint,
                    active_tts_loaded,
                    &task_cancel,
                )
                .await
            {
                return;
            }
            if !task_cancel.is_cancelled() {
                let _ = internal_tx
                    .send(InternalMsg::PracticePromptDone {
                        practice_epoch,
                        next,
                    })
                    .await;
            }
        });
        self.active_practice_task = Some((handle, cancel));
    }

    fn practice_tts_speed(&self) -> f32 {
        let tier = self
            .state
            .practice
            .as_ref()
            .map(|p| p.age_tier)
            .unwrap_or(self.state.prefs.default_age);
        effective_tts_speed(self.state.prefs.speech_speed, AppScreen::from(tier))
    }

    fn practice_persona_code(&self) -> u8 {
        let tier = self
            .state
            .practice
            .as_ref()
            .map(|p| p.age_tier)
            .unwrap_or(self.state.prefs.default_age);
        target_persona_code(
            AppScreen::Practice,
            kural_core::SpeakTarget::KuralAndMeaning,
        ) + age_persona_code(tier)
    }

    fn handle_practice_prompt_done(&mut self, practice_epoch: u64, next: PracticePromptNext) {
        if practice_epoch != self.practice_epoch || self.state.screen != AppScreen::Practice {
            return;
        }
        self.active_practice_task = None;
        if !self.audio.health().input_ok {
            return;
        }
        let max_duration_ms = match next {
            PracticePromptNext::ListenSelection => 8_000,
            PracticePromptNext::ListenRecitation => {
                self.config.audio.max_command_duration_ms.max(14_000)
            }
            PracticePromptNext::ListenAskAnother => 8_000,
            PracticePromptNext::StayIdle => return,
        };
        self.start_practice_capture(
            CaptureMode::VadCommand { max_duration_ms },
            VoiceCaptureOwner::UiButton,
        );
    }

    fn handle_practice_transcript(&mut self, raw: String) {
        if self.state.screen != AppScreen::Practice {
            return;
        }
        let trimmed = normalize_nfc_trimmed(&raw);
        let ui_lang = self.state.prefs.lang;
        let Some((stage, age_tier, recite_lang, target_num)) = self
            .state
            .practice
            .as_ref()
            .map(|s| (s.stage, s.age_tier, s.recite_lang, s.target_kural_number))
        else {
            return;
        };

        if trimmed.is_empty() {
            let audio = self.audio.clone();
            tokio::spawn(async move {
                let _ = audio.play_earcon(EarconKind::RetryTone).await;
            });
            self.emit_event(UiTransientEvent::InfoToast {
                message_ta: "குரல் கேட்கவில்லை — மீண்டும் முயற்சிக்கவும்".to_string(),
                message_en: "No speech heard — please try again".to_string(),
            });
            return;
        }

        match stage {
            PracticeStage::AskWhichKural => {
                if matches!(
                    trimmed.to_ascii_lowercase().as_str(),
                    "back" | "exit" | "quit" | "பின்செல்" | "வெளியே"
                ) {
                    self.exit_practice_to_previous();
                    return;
                }
                match parse_kural_selection_and_recitation(&trimmed, &self.corpus, ui_lang) {
                    KuralSelectionParse::SingleBreath {
                        number,
                        recitation_tail,
                    } => {
                        self.evaluate_practice_recitation(number, &recitation_tail);
                    }
                    KuralSelectionParse::SelectedOnly { number } => {
                        let Ok(full) = self.corpus.get_kural_full(number) else {
                            return;
                        };
                        if let Some(session) = self.state.practice.as_mut() {
                            session.stage = PracticeStage::ListenRecitation;
                            session.clarify_attempts = 0;
                            session.last_transcript.clear();
                            session.diff = None;
                            session.showing_story = false;
                            session.feedback_summary_ta.clear();
                            session.feedback_summary_en.clear();
                            session.prompt_text_ta =
                                listen_recitation_prompt(number, kural_core::Language::Tamil);
                            session.prompt_text_en =
                                listen_recitation_prompt(number, kural_core::Language::English);
                            Self::populate_practice_target_fields(
                                session,
                                &full,
                                ui_lang,
                                recite_lang,
                                age_tier,
                            );
                        }
                        self.publish_snapshot();
                        self.spawn_practice_prompt_and_then(
                            vec![(listen_recitation_prompt(number, ui_lang), ui_lang)],
                            PracticePromptNext::ListenRecitation,
                        );
                    }
                    KuralSelectionParse::NeedsClarification { out_of_range } => {
                        let mut re_listen = false;
                        if let Some(session) = self.state.practice.as_mut() {
                            session.clarify_attempts = session.clarify_attempts.saturating_add(1);
                            session.last_transcript = trimmed.clone();
                            session.prompt_text_ta =
                                clarify_prompt(out_of_range, kural_core::Language::Tamil)
                                    .to_string();
                            session.prompt_text_en =
                                clarify_prompt(out_of_range, kural_core::Language::English)
                                    .to_string();
                            re_listen = session.clarify_attempts < 3;
                        }
                        self.publish_snapshot();
                        let next = if re_listen {
                            PracticePromptNext::ListenSelection
                        } else {
                            PracticePromptNext::StayIdle
                        };
                        self.spawn_practice_prompt_and_then(
                            vec![(clarify_prompt(out_of_range, ui_lang).to_string(), ui_lang)],
                            next,
                        );
                    }
                }
            }
            PracticeStage::ListenRecitation => {
                if let Some(num) = target_num {
                    self.evaluate_practice_recitation(num, &trimmed);
                }
            }
            PracticeStage::DeliverFeedback
            | PracticeStage::Evaluating
            | PracticeStage::PlayingStory
            | PracticeStage::AskAnother => match parse_yes_no_intent_in_lang(&trimmed, ui_lang) {
                YesNoIntent::Yes => self.reset_practice_another(),
                YesNoIntent::No => self.exit_practice_to_previous(),
                YesNoIntent::Story if age_tier == AgeGroup::Kids => self.launch_practice_story(),
                YesNoIntent::Story | YesNoIntent::Unclear => {
                    if stage == PracticeStage::DeliverFeedback
                        && let Some(num) = target_num
                    {
                        self.evaluate_practice_recitation(num, &trimmed);
                    }
                }
            },
        }
    }

    fn evaluate_practice_recitation(&mut self, kural_number: u16, spoken: &str) {
        if self.state.screen != AppScreen::Practice {
            return;
        }
        self.cancel_practice_task();
        let Ok(full) = self.corpus.get_kural_full(kural_number) else {
            self.emit_event(UiTransientEvent::ErrorToast {
                message_ta: VOICE_KURAL_RANGE_ERROR.ta.to_string(),
                message_en: VOICE_KURAL_RANGE_ERROR.en.to_string(),
            });
            return;
        };

        let ui_lang = self.state.prefs.lang;
        let (age_tier, recite_lang, cycle_seed) = self
            .state
            .practice
            .as_ref()
            .map(|s| (s.age_tier, s.recite_lang, u64::from(s.turn_count)))
            .unwrap_or((self.state.prefs.default_age, ui_lang, 0));

        let expected = match recite_lang {
            kural_core::Language::Tamil => {
                format!("{} {}", full.kural.line1_ta, full.kural.line2_ta)
            }
            kural_core::Language::English => {
                let c = full.kural.couplet_en.trim();
                if c.is_empty() {
                    full.kural.translation_en.clone()
                } else {
                    c.to_string()
                }
            }
        };

        let diff = align_recitation(&expected, spoken, recite_lang);
        let bundle =
            build_feedback_speech_and_summary(&full, age_tier, ui_lang, recite_lang, &diff);
        let cue = select_feedback_cue(age_tier, ui_lang, diff.is_correct);
        let speak_full_verse = !diff.is_correct;

        if let Some(session) = self.state.practice.as_mut() {
            session.stage = PracticeStage::DeliverFeedback;
            session.last_transcript = spoken.to_string();
            session.showing_story = false;
            session.feedback_summary_ta = bundle.summary_ta.clone();
            session.feedback_summary_en = bundle.summary_en.clone();
            session.prompt_text_ta = bundle.summary_ta.clone();
            session.prompt_text_en = bundle.summary_en.clone();
            session.diff = Some(diff);
            Self::populate_practice_target_fields(session, &full, ui_lang, recite_lang, age_tier);
        }
        self.publish_snapshot();

        let practice_epoch = self.practice_epoch;
        let auto_speak = self.state.prefs.auto_speak_text && !self.state.prefs.muted;
        let active_tts_loaded = self.state.system_health.active_tts_loaded;
        let speed = self.practice_tts_speed();
        let persona_code = self.practice_persona_code();
        let model_fingerprint = self.active_tts_model_fingerprint;
        let warmed_keys = Arc::clone(&self.warmed_practice_keys);
        let ai_worker = self.ai_worker.clone();
        let audio = self.audio.clone();
        let internal_tx = self.internal_tx.clone();
        let cancel = CancellationToken::new();
        let task_cancel = cancel.clone();

        let handle = tokio::spawn(async move {
            if auto_speak {
                // Keep static segments (cue_phrase, full_kural_text, verified_meaning) cached
                // independently from dynamic `mistake_replay` so retries hit RAM cache.
                let mut ordered_segments: Vec<(String, kural_core::Language)> =
                    Vec::with_capacity(4);
                if !bundle.cue_phrase.trim().is_empty() {
                    ordered_segments.push((bundle.cue_phrase, ui_lang));
                }
                if speak_full_verse {
                    if let Some(replay) = bundle.mistake_replay
                        && !replay.trim().is_empty()
                    {
                        ordered_segments.push((replay, ui_lang));
                    }
                    if !bundle.full_kural_text.trim().is_empty() {
                        ordered_segments.push((bundle.full_kural_text, recite_lang));
                    }
                    if !bundle.verified_meaning.trim().is_empty() {
                        ordered_segments.push((bundle.verified_meaning, ui_lang));
                    }
                }

                // Choose which segment to pre-synthesize concurrently while the SFX plays on the
                // audio thread (preferring the first segment not yet known to be warm in cache).
                let can_tts = active_tts_loaded && audio.health().output_ok;
                let presynth_idx = if can_tts {
                    let warm_snap = warmed_keys.lock().ok();
                    ordered_segments
                        .iter()
                        .enumerate()
                        .find_map(|(idx, (t, l))| {
                            let key = practice_tts_cache_key(
                                *l,
                                speed,
                                persona_code,
                                model_fingerprint,
                                std::slice::from_ref(t),
                            );
                            let is_warm = warm_snap.as_ref().is_some_and(|s| s.contains(&key));
                            (!is_warm).then_some(idx)
                        })
                } else {
                    None
                };

                let (sfx_ok, presynthed) = if let Some(idx) = presynth_idx {
                    let (text, lang) = ordered_segments[idx].clone();
                    let sfx_fut =
                        play_practice_cue_sfx(&audio, cue, ui_lang, cycle_seed, &task_cancel);
                    let synth_fut =
                        presynth_practice_segment(&ai_worker, text, lang, speed, &task_cancel);
                    let (sfx_res, synth_res) = tokio::join!(sfx_fut, synth_fut);
                    (sfx_res, synth_res.map(|pcm| (idx, pcm)))
                } else {
                    let sfx_res =
                        play_practice_cue_sfx(&audio, cue, ui_lang, cycle_seed, &task_cancel).await;
                    (sfx_res, None)
                };

                if !sfx_ok || task_cancel.is_cancelled() {
                    return;
                }

                if !play_practice_segments_independent(
                    &ai_worker,
                    &audio,
                    &ordered_segments,
                    presynthed,
                    speed,
                    persona_code,
                    model_fingerprint,
                    active_tts_loaded,
                    &warmed_keys,
                    &task_cancel,
                )
                .await
                {
                    return;
                }
            }
            if !task_cancel.is_cancelled() {
                let _ = internal_tx
                    .send(InternalMsg::PracticeFeedbackDone { practice_epoch })
                    .await;
            }
        });
        self.active_practice_task = Some((handle, cancel));
    }

    fn handle_practice_feedback_done(&mut self, practice_epoch: u64) {
        if practice_epoch != self.practice_epoch || self.state.screen != AppScreen::Practice {
            return;
        }
        self.active_practice_task = None;
        let ui_lang = self.state.prefs.lang;
        if let Some(session) = self.state.practice.as_mut() {
            session.stage = PracticeStage::AskAnother;
            session.prompt_text_ta = ask_another_prompt(kural_core::Language::Tamil).to_string();
            session.prompt_text_en = ask_another_prompt(kural_core::Language::English).to_string();
        }
        self.publish_snapshot();
        self.spawn_practice_prompt_and_then(
            vec![(ask_another_prompt(ui_lang).to_string(), ui_lang)],
            PracticePromptNext::ListenAskAnother,
        );
    }

    fn launch_practice_story(&mut self) {
        if self.state.screen != AppScreen::Practice {
            return;
        }
        let ui_lang = self.state.prefs.lang;
        let Some((age_tier, Some(kural_num))) = self
            .state
            .practice
            .as_ref()
            .map(|s| (s.age_tier, s.target_kural_number))
        else {
            return;
        };
        if age_tier != AgeGroup::Kids {
            return;
        }

        // Cancel any pending "Another Kural?" prompt or Yes/No listening window immediately so
        // story playback never overlaps with existing Practice audio.
        self.cancel_practice_task();
        self.bump_nav_interrupt();

        let Ok(full) = self.corpus.get_kural_full(kural_num) else {
            return;
        };
        let mut story_segments: Vec<(String, kural_core::Language)> = Vec::new();
        if let Some(session) = self.state.practice.as_mut() {
            session.stage = PracticeStage::PlayingStory;
            session.showing_story = true;
            session.prompt_text_ta = "குறள் கதை கேளுங்கள்…".to_string();
            session.prompt_text_en = "Listen to the story for this Kural…".to_string();
            Self::populate_practice_target_fields(
                session,
                &full,
                ui_lang,
                session.recite_lang,
                age_tier,
            );
            if let Some(t) = session.story_title.as_deref()
                && !t.trim().is_empty()
            {
                story_segments.push((t.trim().to_string(), ui_lang));
            }
            if let Some(b) = session.story_body.as_deref()
                && !b.trim().is_empty()
            {
                story_segments.push((b.trim().to_string(), ui_lang));
            }
            if let Some(m) = session.story_moral.as_deref()
                && !m.trim().is_empty()
            {
                story_segments.push((m.trim().to_string(), ui_lang));
            }
        }
        self.publish_snapshot();

        let practice_epoch = self.practice_epoch;
        let auto_speak = self.state.prefs.auto_speak_text && !self.state.prefs.muted;
        let active_tts_loaded = self.state.system_health.active_tts_loaded;
        let speed = self.practice_tts_speed();
        let persona_code = self.practice_persona_code();
        let model_fingerprint = self.active_tts_model_fingerprint;
        let ai_worker = self.ai_worker.clone();
        let audio = self.audio.clone();
        let internal_tx = self.internal_tx.clone();
        let cancel = CancellationToken::new();
        let task_cancel = cancel.clone();

        let handle = tokio::spawn(async move {
            if auto_speak {
                let played_custom_wav =
                    play_optional_practice_story_wav(&audio, ui_lang, kural_num, &task_cancel)
                        .await;
                if task_cancel.is_cancelled() {
                    return;
                }
                if !played_custom_wav
                    && !speak_practice_segments(
                        &ai_worker,
                        &audio,
                        &story_segments,
                        speed,
                        persona_code,
                        model_fingerprint,
                        active_tts_loaded,
                        &task_cancel,
                    )
                    .await
                {
                    return;
                }
            }
            if !task_cancel.is_cancelled() {
                let _ = internal_tx
                    .send(InternalMsg::PracticeStoryDone { practice_epoch })
                    .await;
            }
        });
        self.active_practice_task = Some((handle, cancel));
    }

    fn handle_practice_story_done(&mut self, practice_epoch: u64) {
        if practice_epoch != self.practice_epoch || self.state.screen != AppScreen::Practice {
            return;
        }
        self.active_practice_task = None;
        if let Some(session) = self.state.practice.as_mut() {
            session.stage = PracticeStage::AskAnother;
            session.prompt_text_ta = ask_another_prompt(kural_core::Language::Tamil).to_string();
            session.prompt_text_en = ask_another_prompt(kural_core::Language::English).to_string();
        }
        self.publish_snapshot();
    }

    fn handle_kids_game_answer(&mut self, kural_number: u16, choice_idx: u8) {
        if !(1..=1330).contains(&kural_number) || choice_idx >= 4 {
            self.emit_event(UiTransientEvent::ErrorToast {
                message_ta: "தவறான விளையாட்டுத் தேர்வு.".to_string(),
                message_en: "Invalid Word Game selection.".to_string(),
            });
            return;
        }
        let full = if self.state.current_kural.kural.number == kural_number {
            Ok(self.state.current_kural.clone())
        } else {
            self.corpus.get_kural_full(kural_number)
        };
        let Ok(full) = full else {
            self.emit_event(UiTransientEvent::ErrorToast {
                message_ta: VOICE_KURAL_RANGE_ERROR.ta.to_string(),
                message_en: VOICE_KURAL_RANGE_ERROR.en.to_string(),
            });
            return;
        };
        let Some(child) = full.child.as_ref() else {
            self.emit_event(UiTransientEvent::ErrorToast {
                message_ta: "இந்தக் குறளுக்கு விளையாட்டு இல்லை.".to_string(),
                message_en: "Word Game unavailable for this Kural.".to_string(),
            });
            return;
        };
        let correct_idx = child
            .game_options_ta
            .iter()
            .position(|opt| opt == &child.game_blank_word_ta)
            .unwrap_or(0) as u8;
        let correct = choice_idx == correct_idx;

        match self
            .user_state
            .record_kids_game_attempt(kural_number, correct)
        {
            Ok(progress) => {
                let stars = progress.stars_earned;
                self.state.kids_progress = progress;
                self.publish_snapshot();
                self.emit_event(UiTransientEvent::KidsGameEvaluated {
                    kural_number,
                    correct,
                    correct_idx,
                    stars_earned: stars,
                });
            }
            Err(err) => self.emit_event(UiTransientEvent::ErrorToast {
                message_ta: "முன்னேற்றத்தைச் சேமிப்பதில் பிழை ஏற்பட்டது.".to_string(),
                message_en: format!("Progress save error: {err}"),
            }),
        }
    }

    fn handle_complete_kids_story(&mut self, kural_number: u16) {
        if !(1..=1330).contains(&kural_number) {
            return;
        }
        if let Ok(progress) = self.user_state.record_kids_story_completed(kural_number) {
            self.state.kids_progress = progress;
            self.publish_snapshot();
        }
    }

    fn handle_youth_quiz_answer(&mut self, kural_number: u16, choice_idx: u8) {
        if !(1..=1330).contains(&kural_number) || choice_idx >= 4 {
            self.emit_event(UiTransientEvent::ErrorToast {
                message_ta: "தவறான வினாத் தேர்வு.".to_string(),
                message_en: "Invalid Quiz choice.".to_string(),
            });
            return;
        }
        let full = if self.state.current_kural.kural.number == kural_number {
            Ok(self.state.current_kural.clone())
        } else {
            self.corpus.get_kural_full(kural_number)
        };
        let Ok(full) = full else {
            return;
        };
        let Some(youth) = full.youth.as_ref() else {
            return;
        };
        let correct_idx = youth.quiz_correct_idx.min(3);
        let correct = choice_idx == correct_idx;

        let now = Local::now();
        let today = now.format("%Y-%m-%d").to_string();
        let yesterday = now
            .checked_sub_days(Days::new(1))
            .map_or_else(|| today.clone(), |d| d.format("%Y-%m-%d").to_string());

        match self
            .user_state
            .record_youth_quiz_attempt(kural_number, correct, &today, &yesterday)
        {
            Ok(progress) => {
                let streak = progress.daily_streak;
                let xp = progress.quiz_xp;
                self.state.youth_progress = progress;
                self.publish_snapshot();
                self.emit_event(UiTransientEvent::YouthQuizEvaluated {
                    kural_number,
                    correct,
                    correct_idx,
                    daily_streak: streak,
                    quiz_xp: xp,
                });
            }
            Err(err) => self.emit_event(UiTransientEvent::ErrorToast {
                message_ta: "வினாடி வினா முன்னேற்றத்தைச் சேமிப்பதில் பிழை ஏற்பட்டது.".to_string(),
                message_en: format!("Quiz save error: {err}"),
            }),
        }
    }

    fn handle_toggle_bookmark(&mut self, kural_number: u16) {
        if !(1..=1330).contains(&kural_number) {
            return;
        }
        let now_rfc3339 = Local::now().to_rfc3339();
        match self.user_state.toggle_bookmark(
            kural_number,
            self.state.effective_scholar,
            &now_rfc3339,
            &self.corpus,
        ) {
            Ok(bookmarks) => {
                self.state.bookmarks = bookmarks;
                self.publish_snapshot();
            }
            Err(err) => self.emit_event(UiTransientEvent::ErrorToast {
                message_ta: "புத்தகக்குறி சேமிப்பில் பிழை ஏற்பட்டது.".to_string(),
                message_en: format!("Bookmark error: {err}"),
            }),
        }
    }

    fn schedule_prefs_debounce(&mut self) {
        self.prefs_dirty_deadline =
            Some(tokio::time::Instant::now() + Duration::from_secs(PREFS_DEBOUNCE_SECS));
    }

    fn flush_prefs_async(&mut self) {
        self.prefs_dirty_deadline = None;
        let store = self.user_state.clone();
        let prefs = self.state.prefs.clone();
        tokio::task::spawn_blocking(move || {
            let _ = store.save_prefs(&prefs);
        });
    }

    fn flush_prefs_now_sync(&mut self) {
        self.prefs_dirty_deadline = None;
        let _ = self.user_state.save_prefs(&self.state.prefs);
    }

    fn publish_snapshot(&self) {
        let _ = self.snapshot_tx.send(Arc::new(self.state.clone()));
    }

    fn emit_event(&mut self, evt: UiTransientEvent) {
        self.event_sinks
            .retain(|tx| match tx.try_send(evt.clone()) {
                Ok(()) | Err(mpsc::error::TrySendError::Full(_)) => true,
                Err(mpsc::error::TrySendError::Closed(_)) => false,
            });
    }
}

struct StartVoiceAutoRouteData {
    session_id: u64,
    nav_epoch: u64,
    lang: kural_core::Language,
    detected_language: Option<DetectedSpokenLanguage>,
    auto_triggered: bool,
    age_timed_out: bool,
    outcome: AgeOutcome,
    transcript: Option<String>,
    caps: Option<SpeechCapabilities>,
}

#[inline]
fn is_start_route_token_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '\u{0B80}'..='\u{0BFF}')
}

fn tokenize_start_utterance(raw: &str) -> Vec<String> {
    let nfc = normalize_nfc_trimmed(raw);
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in nfc.chars().flat_map(char::to_lowercase) {
        if is_start_route_token_char(ch) {
            current.push(ch);
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn is_kids_love_search_query(raw: &str) -> bool {
    let nfc = normalize_nfc_trimmed(raw);
    let lower: String = nfc.chars().flat_map(char::to_lowercase).collect();
    if lower.contains("அன்பு") || lower.contains("நேசம்") {
        return true;
    }
    lower
        .split(|c: char| !c.is_alphanumeric() && !('\u{0B80}'..='\u{0BFF}').contains(&c))
        .any(|tok| matches!(tok, "love" | "affection" | "loving" | "அன்பு" | "நேசம்"))
}

/// Apply low-confidence confirmation and session-lock hysteresis on Start-screen routing.
fn resolve_session_gated_age_route(
    outcome: &AgeOutcome,
    transcript: Option<&str>,
    session_locked_age: Option<AgeGroup>,
) -> Option<AgeGroup> {
    if let Some(raw) = transcript
        && let Some(age) = match_age_keyword_fuzzy(raw)
    {
        return Some(age);
    }
    if let Some(locked) = session_locked_age {
        return Some(locked);
    }
    match outcome {
        AgeOutcome::Detected(det) if !det.low_confidence => Some(det.age),
        AgeOutcome::Detected(_) | AgeOutcome::Retry(_) => None,
    }
}

/// Extract an explicit navigation or Discuss follow-up command (`OpenKural`, `OpenAdhikaram`, or
/// explicit `OpenModal(ModalKind::AiChat { .. })` when `"discuss"` / `"விவாதி"` is spoken) from
/// an opening Start-screen utterance. Never auto-triggers `AskAiQuestion` on landing.
fn extract_opening_followup_command(
    transcript: Option<&str>,
    lang: kural_core::Language,
    ctx: RouterContext,
) -> Option<BackendCommand> {
    let raw = transcript.map(normalize_nfc_trimmed)?;
    let valid_chars = raw
        .chars()
        .filter(|&c| is_start_route_token_char(c))
        .count();
    if valid_chars < 2 {
        return None;
    }

    let outcome = validate_voice_transcript(&raw, lang, ctx).ok()?;
    match outcome.cmd {
        BackendCommand::OpenKural(_) | BackendCommand::OpenAdhikaram(_) => Some(outcome.cmd),
        BackendCommand::OpenModal(ModalKind::AiChat { .. }) => {
            let tokens = tokenize_start_utterance(&raw);
            if tokens
                .iter()
                .any(|t| matches!(t.as_str(), "discuss" | "விவாதி"))
            {
                Some(outcome.cmd)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn default_pool_or_fallback(
    corpus: &KuralDb,
    screen: AppScreen,
    must_include: u16,
) -> Result<Vec<u16>, BackendError> {
    let kids_only = screen == AppScreen::Kids;
    let mut pool = corpus.get_pool_numbers_for_filter(None, kids_only)?;
    if pool.is_empty() || (kids_only && !pool.contains(&must_include)) {
        pool = corpus.get_pool_numbers_for_filter(None, false)?;
        if kids_only && must_include <= 1080 {
            pool.retain(|&n| n <= 1080);
        }
    }
    Ok(pool)
}

fn find_kural_idx(pool: &[u16], target: u16) -> usize {
    pool.iter().position(|&n| n == target).unwrap_or(0)
}

fn active_age_for_screen(screen: AppScreen, default_age: AgeGroup) -> AgeGroup {
    match screen {
        AppScreen::Start | AppScreen::Practice => default_age,
        AppScreen::Kids => AgeGroup::Kids,
        AppScreen::Youth => AgeGroup::Youth,
        AppScreen::Adult => AgeGroup::Adult,
    }
}

async fn play_practice_cue_sfx(
    audio: &AudioHandle,
    cue: PracticeMediaCue,
    ui_lang: kural_core::Language,
    cycle_seed: u64,
    cancel: &CancellationToken,
) -> bool {
    if cancel.is_cancelled() {
        return false;
    }
    if !audio.health().output_ok {
        return true;
    }
    let audio_root = resolve_practice_assets_dir().map(|d| d.join("audio"));
    let candidates = cue.rel_candidates_for_lang(ui_lang);
    let cand_refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
    let fb = match cue {
        PracticeMediaCue::Clap => FallbackCueKind::Clap,
        PracticeMediaCue::KidsCorrect => FallbackCueKind::KidsCorrect,
        PracticeMediaCue::KidsOops => FallbackCueKind::KidsOops,
        PracticeMediaCue::YouthWrong | PracticeMediaCue::AdultWrong => FallbackCueKind::Wrong,
        PracticeMediaCue::ChimeNext | PracticeMediaCue::StoryAudio { .. } => {
            FallbackCueKind::ChimeNext
        }
    };
    let (samples, sr) = load_practice_audio_clip(audio_root.as_deref(), &cand_refs, cycle_seed, fb);
    if samples.is_empty() {
        return !cancel.is_cancelled();
    }
    tokio::select! {
        biased;
        () = cancel.cancelled() => false,
        res = audio.play_pcm_i16(samples, sr, None) => !matches!(res, Err(AudioError::Cancelled)),
    }
}

async fn play_optional_practice_story_wav(
    audio: &AudioHandle,
    ui_lang: kural_core::Language,
    kural_number: u16,
    cancel: &CancellationToken,
) -> bool {
    if cancel.is_cancelled() || !audio.health().output_ok {
        return false;
    }
    let Some(assets_dir) = resolve_practice_assets_dir() else {
        return false;
    };
    let cue = PracticeMediaCue::StoryAudio {
        lang: ui_lang,
        kural_number,
    };
    let candidates = cue.rel_candidates_for_lang(ui_lang);
    let Some(rel) = candidates.first() else {
        return false;
    };
    let path = assets_dir.join("audio").join(rel);
    if !path.is_file() {
        return false;
    }
    let Ok((samples, sr)) = load_pcm16_wav_mono(&path) else {
        return false;
    };
    if samples.is_empty() {
        return false;
    }
    tokio::select! {
        biased;
        () = cancel.cancelled() => false,
        res = audio.play_pcm_i16(samples, sr, None) => res.is_ok(),
    }
}

fn group_practice_segments_by_lang(
    segments: &[(String, kural_core::Language)],
) -> Vec<(kural_core::Language, Vec<String>)> {
    let mut groups: Vec<(kural_core::Language, Vec<String>)> = Vec::new();
    for (text, seg_lang) in segments {
        let clean = text.trim();
        if clean.is_empty() {
            continue;
        }
        if let Some((last_lang, last_chunks)) = groups.last_mut()
            && *last_lang == *seg_lang
        {
            last_chunks.push(clean.to_string());
        } else {
            groups.push((*seg_lang, vec![clean.to_string()]));
        }
    }
    groups
}

fn practice_tts_cache_key(
    lang: kural_core::Language,
    speed: f32,
    persona_code: u8,
    model_fingerprint: u64,
    chunks: &[String],
) -> u64 {
    let speed_pct = (speed * 100.0).round().clamp(50.0, 200.0) as u32;
    let joined = chunks.join("\n---\n");
    compute_tts_cache_key(
        hash_tts_content(&format!("practice-s{speed_pct}:{joined}")),
        lang_code(lang),
        persona_code,
        model_fingerprint,
    )
}

async fn presynth_practice_segment(
    ai_worker: &AiWorkerHandle,
    text: String,
    lang: kural_core::Language,
    speed: f32,
    cancel: &CancellationToken,
) -> Option<(Vec<i16>, u32)> {
    if cancel.is_cancelled() || text.trim().is_empty() {
        return None;
    }
    let (pcm_tx, mut pcm_rx) = mpsc::channel::<PcmChunk>(16);
    let drain = tokio::spawn(async move { while pcm_rx.recv().await.is_some() {} });
    let res = ai_worker
        .speak_collecting(vec![text], lang, speed, cancel.clone(), pcm_tx)
        .await;
    let _ = drain.await;
    match res {
        Ok((_, Some((samples, sr)))) if !cancel.is_cancelled() && !samples.is_empty() && sr > 0 => {
            Some((samples, sr))
        }
        _ => None,
    }
}

fn record_warmed_practice_key(warmed: &Arc<Mutex<std::collections::HashSet<u64>>>, key: u64) {
    if let Ok(mut guard) = warmed.lock() {
        if guard.len() >= 64 {
            guard.clear();
        }
        guard.insert(key);
    }
}

#[allow(clippy::too_many_arguments)]
async fn play_practice_segments_independent(
    ai_worker: &AiWorkerHandle,
    audio: &AudioHandle,
    segments: &[(String, kural_core::Language)],
    mut presynthed: Option<(usize, (Vec<i16>, u32))>,
    speed: f32,
    persona_code: u8,
    model_fingerprint: u64,
    active_tts_loaded: bool,
    warmed_keys: &Arc<Mutex<std::collections::HashSet<u64>>>,
    cancel: &CancellationToken,
) -> bool {
    if cancel.is_cancelled() {
        return false;
    }
    if !active_tts_loaded || !audio.health().output_ok {
        return true;
    }
    for (idx, (text, seg_lang)) in segments.iter().enumerate() {
        if cancel.is_cancelled() {
            return false;
        }
        let clean = text.trim();
        if clean.is_empty() {
            continue;
        }
        let chunk = std::slice::from_ref(text);
        let cache_key =
            practice_tts_cache_key(*seg_lang, speed, persona_code, model_fingerprint, chunk);

        if let Some((pre_idx, _)) = presynthed.as_ref()
            && *pre_idx == idx
            && let Some((_, (samples, sr))) = presynthed.take()
        {
            let arc_samples: Arc<[i16]> = Arc::from(samples.clone());
            let play_ok = tokio::select! {
                biased;
                () = cancel.cancelled() => return false,
                res = audio.play_pcm_i16(samples, sr, None) => !matches!(res, Err(AudioError::Cancelled)),
            };
            if !play_ok || cancel.is_cancelled() {
                return false;
            }
            if audio
                .commit_completed_tts_with_speed(cache_key, arc_samples, sr, speed)
                .await
                .is_ok()
            {
                record_warmed_practice_key(warmed_keys, cache_key);
            }
            continue;
        }

        let cache_hit = tokio::select! {
            biased;
            () = cancel.cancelled() => return false,
            res = audio.play_cached_tts_by_key(cache_key, speed) => match res {
                Ok(hit) => hit,
                Err(AudioError::Cancelled) => return false,
                Err(_) => false,
            }
        };
        if cache_hit {
            record_warmed_practice_key(warmed_keys, cache_key);
            continue;
        }

        let (pcm_tx, pcm_rx) = mpsc::channel(8);
        let synth_fut = ai_worker.speak_collecting(
            vec![clean.to_string()],
            *seg_lang,
            speed,
            cancel.clone(),
            pcm_tx,
        );
        let play_fut = audio.play_pcm_stream(pcm_rx, None);
        let (cancelled, collected) = tokio::select! {
            biased;
            () = cancel.cancelled() => (true, None),
            (s_res, p_res) = async { tokio::join!(synth_fut, play_fut) } => {
                let aborted = matches!(s_res, Err(AiError::Cancelled))
                    || matches!(p_res, Err(AudioError::Cancelled));
                let pcm = match (s_res, p_res) {
                    (Ok((_, Some(collected))), Ok(())) if !aborted => Some(collected),
                    _ => None,
                };
                (aborted, pcm)
            }
        };
        if cancelled || cancel.is_cancelled() {
            return false;
        }
        if let Some((samples, sr)) = collected
            && !samples.is_empty()
            && sr > 0
            && audio
                .commit_completed_tts_with_speed(cache_key, samples.into(), sr, speed)
                .await
                .is_ok()
        {
            record_warmed_practice_key(warmed_keys, cache_key);
        }
    }
    !cancel.is_cancelled()
}

#[allow(clippy::too_many_arguments)]
async fn speak_practice_segments(
    ai_worker: &AiWorkerHandle,
    audio: &AudioHandle,
    segments: &[(String, kural_core::Language)],
    speed: f32,
    persona_code: u8,
    model_fingerprint: u64,
    active_tts_loaded: bool,
    cancel: &CancellationToken,
) -> bool {
    if cancel.is_cancelled() {
        return false;
    }
    if !active_tts_loaded || !audio.health().output_ok {
        return true;
    }
    // Group consecutive same-language segments into a single continuous stream so TTS lookahead
    // runs without intermediate `stop_and_clear()` teardowns or re-prebuffer gaps, and cache each
    // completed group in `TtsPcmCache` for instant 0 ms replays.
    let groups = group_practice_segments_by_lang(segments);
    for (seg_lang, chunks) in groups {
        if cancel.is_cancelled() {
            return false;
        }
        let cache_key =
            practice_tts_cache_key(seg_lang, speed, persona_code, model_fingerprint, &chunks);
        let cache_hit = tokio::select! {
            biased;
            () = cancel.cancelled() => return false,
            res = audio.play_cached_tts_by_key(cache_key, speed) => match res {
                Ok(hit) => hit,
                Err(AudioError::Cancelled) => return false,
                Err(_) => false,
            }
        };
        if cache_hit {
            continue;
        }

        let (pcm_tx, pcm_rx) = mpsc::channel(8);
        let synth_fut = ai_worker.speak_collecting(chunks, seg_lang, speed, cancel.clone(), pcm_tx);
        let play_fut = audio.play_pcm_stream(pcm_rx, None);
        let (cancelled, collected) = tokio::select! {
            biased;
            () = cancel.cancelled() => (true, None),
            (s_res, p_res) = async { tokio::join!(synth_fut, play_fut) } => {
                let aborted = matches!(s_res, Err(AiError::Cancelled))
                    || matches!(p_res, Err(AudioError::Cancelled));
                let pcm = match (s_res, p_res) {
                    (Ok((_, Some(collected))), Ok(())) if !aborted => Some(collected),
                    _ => None,
                };
                (aborted, pcm)
            }
        };
        if cancelled || cancel.is_cancelled() {
            return false;
        }
        if let Some((samples, sr)) = collected
            && !samples.is_empty()
            && sr > 0
        {
            let _ = audio
                .commit_completed_tts_with_speed(cache_key, samples.into(), sr, speed)
                .await;
        }
    }
    !cancel.is_cancelled()
}

const fn lang_code(lang: kural_core::Language) -> u8 {
    match lang {
        kural_core::Language::Tamil => 1,
        kural_core::Language::English => 2,
    }
}

const fn target_persona_code(screen: AppScreen, target: kural_core::SpeakTarget) -> u8 {
    let base = match screen {
        AppScreen::Start => 0,
        AppScreen::Kids => 10,
        AppScreen::Youth => 20,
        AppScreen::Adult => 30,
        AppScreen::Practice => 40,
    };
    let sub = match target {
        kural_core::SpeakTarget::KuralOnly => 1,
        kural_core::SpeakTarget::KuralAndMeaning => 2,
        kural_core::SpeakTarget::KuttyStory => 3,
        kural_core::SpeakTarget::YouthBriefing => 4,
        kural_core::SpeakTarget::ScholarCommentary(s) => match s {
            Scholar::MuVa => 5,
            Scholar::Solomon => 6,
            Scholar::Kalaignar => 7,
            Scholar::Parimel => 8,
            Scholar::English => 9,
        },
        kural_core::SpeakTarget::AiAnswer => 0,
    };
    base + sub
}

/// Synthesize a realistic 1.8 s `16 kHz` glottal-plus-formant vowel probe for E2E verification
/// of the production DSP Voice Age Classifier across `Kids`, `Youth`, and `Adult` speakers.
#[must_use]
pub fn synthesize_voice_age_probe_pcm(target: AgeGroup) -> Vec<f32> {
    let (f0_hz, formants_hz): (f32, [f32; 3]) = match target {
        AgeGroup::Kids => (285.0, [760.0, 2280.0, 3800.0]),
        AgeGroup::Youth => (175.0, [640.0, 1920.0, 3200.0]),
        AgeGroup::Adult => (115.0, [500.0, 1500.0, 2500.0]),
    };

    let fs = 16_000.0_f64;
    let total_samples = (1_800_usize * 16_000) / 1000;
    let bandwidths = [70.0_f64, 100.0_f64, 140.0_f64];
    let mut r = [0.0_f64; 3];
    let mut two_r_cos = [0.0_f64; 3];
    let mut gain = [0.0_f64; 3];
    for i in 0..3 {
        let rad = (-std::f64::consts::PI * bandwidths[i] / fs).exp();
        let theta = 2.0 * std::f64::consts::PI * f64::from(formants_hz[i]) / fs;
        let a1 = 2.0 * rad * theta.cos();
        let a2 = rad * rad;
        r[i] = a2;
        two_r_cos[i] = a1;
        gain[i] = 1.0 - a1 + a2;
    }

    let mut glottal_state = 0.0_f64;
    let mut res_y1 = [0.0_f64; 3];
    let mut res_y2 = [0.0_f64; 3];
    let mut phase = 0.0_f64;
    let mut rng_state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut out = Vec::with_capacity(total_samples);

    for n in 0..total_samples {
        let t = (n as f64) / fs;
        let inst_f0 =
            f64::from(f0_hz) * (1.0 + 0.012 * (2.0 * std::f64::consts::PI * 4.5 * t).sin());
        phase += inst_f0 / fs;

        let pulse = if phase >= 1.0 {
            phase -= 1.0;
            1.0_f64
        } else {
            0.0_f64
        };

        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        let rand_unit = ((rng_state >> 11) as f64) / ((1_u64 << 53) as f64) * 2.0 - 1.0;

        let exc = pulse + 0.01 * rand_unit;
        glottal_state = 0.95 * glottal_state + 0.05 * exc;

        let mut y = glottal_state;
        for i in 0..3 {
            let next = gain[i] * y + two_r_cos[i] * res_y1[i] - r[i] * res_y2[i];
            res_y2[i] = res_y1[i];
            res_y1[i] = next;
            y = next;
        }
        out.push(y as f32);
    }

    let rms = (out.iter().map(|&s| s * s).sum::<f32>() / out.len().max(1) as f32)
        .sqrt()
        .max(1e-6);
    let scale = 0.08 / rms;
    for s in &mut out {
        *s *= scale;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use kural_core::{Language, ResearchTheme, SearchTab, Theme};
    use tempfile::TempDir;

    fn test_config(tmp: &TempDir) -> AppConfig {
        let ws_cfg = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config.toml");
        let mut cfg = AppConfig::load(Some(&ws_cfg)).expect("load workspace default config");
        cfg.paths.user_state_db = tmp.path().join("user_state.db");
        cfg.paths.models_dir = tmp.path().join("empty_models");
        cfg.ai.llm_auto_spawn = false;
        cfg
    }

    struct MockLlmServer {
        endpoint: String,
        captured_requests: Arc<Mutex<Vec<String>>>,
        stop_tx: Option<std::sync::mpsc::Sender<()>>,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    impl Drop for MockLlmServer {
        fn drop(&mut self) {
            if let Some(tx) = self.stop_tx.take() {
                let _ = tx.send(());
            }
            if let Some(t) = self.thread.take() {
                let _ = t.join();
            }
        }
    }

    fn spawn_mock_llm_sse_server(reply_ta: &'static str, reply_en: &'static str) -> MockLlmServer {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<String>(1);
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let captured_requests = Arc::new(Mutex::new(Vec::new()));
        let cap_clone = Arc::clone(&captured_requests);

        let thread = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("mock llm runtime");
            rt.block_on(async move {
                let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
                let addr = listener.local_addr().unwrap();
                let _ = ready_tx.send(format!("http://{addr}/v1/chat/completions"));

                loop {
                    if stop_rx.try_recv().is_ok() {
                        break;
                    }
                    let accept_res =
                        tokio::time::timeout(Duration::from_millis(25), listener.accept()).await;
                    let Ok(Ok((mut sock, _))) = accept_res else {
                        continue;
                    };
                    let cap_req = Arc::clone(&cap_clone);
                    tokio::spawn(async move {
                        let mut raw = Vec::with_capacity(4096);
                        let mut buf = [0u8; 2048];
                        let mut expected_total: Option<usize> = None;
                        while let Ok(Ok(n)) =
                            tokio::time::timeout(Duration::from_millis(200), sock.read(&mut buf))
                                .await
                        {
                            if n == 0 {
                                break;
                            }
                            raw.extend_from_slice(&buf[..n]);
                            if expected_total.is_none()
                                && let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                            {
                                let hdrs = String::from_utf8_lossy(&raw[..hdr_end]);
                                let cl = hdrs
                                    .lines()
                                    .find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        if k.trim().eq_ignore_ascii_case("content-length") {
                                            v.trim().parse::<usize>().ok()
                                        } else {
                                            None
                                        }
                                    })
                                    .unwrap_or(0);
                                expected_total = Some(hdr_end + 4 + cl);
                            }
                            if let Some(total) = expected_total
                                && raw.len() >= total
                            {
                                break;
                            }
                        }

                        let req_text = String::from_utf8_lossy(&raw).into_owned();
                        if let Ok(mut guard) = cap_req.lock() {
                            guard.push(req_text.clone());
                        }
                        let is_tamil = req_text.contains("நீங்கள் திருவள்ளுவர்");
                        let reply = if is_tamil { reply_ta } else { reply_en };

                        let mut body = String::from(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                        );
                        let words: Vec<&str> = reply.split_inclusive(' ').collect();
                        for piece in words {
                            let mut esc = String::with_capacity(piece.len());
                            for ch in piece.chars() {
                                match ch {
                                    '\\' => esc.push_str("\\\\"),
                                    '"' => esc.push_str("\\\""),
                                    '\n' => esc.push_str("\\n"),
                                    '\r' => esc.push_str("\\r"),
                                    c => esc.push(c),
                                }
                            }
                            body.push_str(&format!(
                                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{esc}\"}}}}]}}\n\n"
                            ));
                        }
                        body.push_str("data: [DONE]\n\n");

                        for chunk in body.as_bytes().chunks(64) {
                            if sock.write_all(chunk).await.is_err() {
                                break;
                            }
                            let _ = sock.flush().await;
                        }
                    });
                }
            });
        });

        let endpoint = ready_rx.recv().expect("mock server endpoint");
        MockLlmServer {
            endpoint,
            captured_requests,
            stop_tx: Some(stop_tx),
            thread: Some(thread),
        }
    }

    async fn recv_until<F>(
        rx: &mut mpsc::Receiver<UiTransientEvent>,
        mut pred: F,
    ) -> Option<UiTransientEvent>
    where
        F: FnMut(&UiTransientEvent) -> bool,
    {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while tokio::time::Instant::now() < deadline {
            match tokio::time::timeout(Duration::from_millis(250), rx.recv()).await {
                Ok(Some(evt)) if pred(&evt) => return Some(evt),
                Ok(Some(_)) => continue,
                Ok(None) | Err(_) => continue,
            }
        }
        None
    }

    #[test]
    fn backend_controller_handles_navigation_parimel_fallback_games_quizzes_and_bookmarks() {
        let tmp = TempDir::new().expect("tempdir");
        let mock_llm = spawn_mock_llm_sse_server(
            "அகர முதல எழுத்தெல்லாம் ஆதி. எல்லா எழுத்துகளுக்கும் அகரம் முதல்.",
            "Virtue brings lasting joy. Learning builds wisdom every day.",
        );
        let mut cfg = test_config(&tmp);
        cfg.ai.llm_endpoint = mock_llm.endpoint.clone();
        let handle = BackendHandle::start(cfg.clone()).expect("BackendHandle::start");
        let mut events = handle.subscribe_events();
        let snap0 = handle.current_snapshot();

        assert_eq!(snap0.screen, AppScreen::Start);
        assert!(!handle.catalog().divisions.is_empty());
        assert_eq!(handle.catalog().adhikarams.len(), 133);
        assert!(snap0.system_health.db_ok);
        assert!(snap0.system_health.user_state_ok);

        // Select Adult, open Kural 395, request Parimel -> auto fallback to MuVa + notice
        handle.dispatch(BackendCommand::SelectAge(AgeGroup::Adult));
        handle.dispatch(BackendCommand::SelectCommentary(Scholar::Parimel));
        handle.dispatch(BackendCommand::OpenKural(395));

        let rt = tokio::runtime::Runtime::new().unwrap();
        let notice = rt.block_on(recv_until(&mut events, |e| {
            matches!(
                e,
                UiTransientEvent::CommentaryFallbackNotice {
                    requested: Scholar::Parimel,
                    effective: Scholar::MuVa,
                    ..
                }
            )
        }));
        assert!(notice.is_some(), "expected Parimel -> MuVa fallback notice");
        let snap_395 = handle.current_snapshot();
        assert_eq!(snap_395.current_kural.kural.number, 395);
        assert_eq!(snap_395.requested_scholar, Scholar::Parimel);
        assert_eq!(snap_395.effective_scholar, Scholar::MuVa);

        // Toggle bookmark -> captures MuVa (effective scholar)
        handle.dispatch(BackendCommand::ToggleBookmark(395));
        std::thread::sleep(Duration::from_millis(80));
        let snap_bm = handle.current_snapshot();
        assert!(snap_bm.bookmarks.iter().any(|b| b.kural_number == 395));

        // Open Kural #1 -> Parimel restores cleanly!
        handle.dispatch(BackendCommand::OpenKural(1));
        std::thread::sleep(Duration::from_millis(80));
        let snap_1 = handle.current_snapshot();
        assert_eq!(snap_1.effective_scholar, Scholar::Parimel);

        // Kids Game evaluation awards +1 star
        handle.dispatch(BackendCommand::SelectAge(AgeGroup::Kids));
        handle.dispatch(BackendCommand::OpenKural(1));
        std::thread::sleep(Duration::from_millis(80));
        let k1 = handle.current_snapshot().current_kural.clone();
        let child = k1.child.as_ref().expect("kural 1 child");
        let correct_slot = child
            .game_options_ta
            .iter()
            .position(|o| o == &child.game_blank_word_ta)
            .expect("valid game slot") as u8;
        handle.dispatch(BackendCommand::SubmitKidsGameAnswer {
            kural_number: 1,
            choice_idx: correct_slot,
        });
        let game_evt = rt.block_on(recv_until(&mut events, |e| {
            matches!(
                e,
                UiTransientEvent::KidsGameEvaluated {
                    correct: true,
                    stars_earned: 1,
                    ..
                }
            )
        }));
        assert!(game_evt.is_some());

        // Out-of-bounds Kids Game choice -> ErrorToast, zero panic
        handle.dispatch(BackendCommand::SubmitKidsGameAnswer {
            kural_number: 1,
            choice_idx: 9,
        });
        let err_evt = rt.block_on(recv_until(&mut events, |e| {
            matches!(e, UiTransientEvent::ErrorToast { .. })
        }));
        assert!(err_evt.is_some());

        // Youth Quiz & Research Theme & Adhikaram & Search
        handle.dispatch(BackendCommand::SelectAge(AgeGroup::Youth));
        handle.dispatch(BackendCommand::FilterByResearchTheme(Some(
            ResearchTheme::Polity,
        )));
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!(
            handle.current_snapshot().active_filter,
            Some(ActiveFilter::ResearchTheme(ResearchTheme::Polity))
        );
        handle.dispatch(BackendCommand::ClearFilter);
        handle.dispatch(BackendCommand::OpenModal(ModalKind::Search {
            initial_tab: SearchTab::Divisions,
        }));
        handle.dispatch(BackendCommand::OpenAdhikaram(10));
        std::thread::sleep(Duration::from_millis(80));
        let snap_ad = handle.current_snapshot();
        assert_eq!(snap_ad.current_kural.adhikaram.id, 10);
        assert!(snap_ad.modal.is_none());

        let k_cur = handle.current_snapshot().current_kural.clone();
        let youth = k_cur.youth.as_ref().expect("kural youth");
        handle.dispatch(BackendCommand::SubmitYouthQuizAnswer {
            kural_number: k_cur.kural.number,
            choice_idx: youth.quiz_correct_idx,
        });
        let quiz_evt = rt.block_on(recv_until(&mut events, |e| {
            matches!(
                e,
                UiTransientEvent::YouthQuizEvaluated {
                    correct: true,
                    quiz_xp: 20,
                    ..
                }
            )
        }));
        assert!(quiz_evt.is_some());

        // Language, Theme, Speech speed persistence on shutdown
        handle.dispatch(BackendCommand::SetLanguage(Language::English));
        handle.dispatch(BackendCommand::SetTheme(Theme::Light));
        handle.dispatch(BackendCommand::SetSpeechSpeed(1.25));
        handle.dispatch(BackendCommand::AskAiQuestion {
            query: "What does Kural 1 mean?".to_string(),
            seed_kural: None,
        });
        let ai_evt = rt.block_on(recv_until(&mut events, |e| {
            matches!(e, UiTransientEvent::AiAnswerReady(_))
        }));
        assert!(ai_evt.is_some());

        handle.shutdown();

        // Reopen and verify persisted user_state.db survived cleanly
        let handle2 = BackendHandle::start(cfg).expect("restart BackendHandle");
        let reloaded = handle2.current_snapshot();
        assert_eq!(reloaded.prefs.lang, Language::English);
        assert_eq!(reloaded.prefs.theme, Theme::Light);
        assert_eq!(reloaded.prefs.speech_speed, 1.25);
        assert_eq!(reloaded.kids_progress.stars_earned, 1);
        assert_eq!(reloaded.youth_progress.quiz_xp, 20);
        assert!(reloaded.bookmarks.iter().any(|b| b.kural_number == 395));
        assert!(reloaded.auto_speak_text);
        handle2.shutdown();
    }

    #[test]
    fn backend_auto_speak_replay_and_voice_loop_behave_cleanly() {
        let tmp = TempDir::new().expect("tempdir");
        let mock_llm = spawn_mock_llm_sse_server(
            "திருக்குறள் அறத்தைக் கற்பிக்கிறது.",
            "Thirukkural teaches virtue and clarity.",
        );
        let mut cfg = test_config(&tmp);
        cfg.ai.llm_endpoint = mock_llm.endpoint.clone();
        let handle = BackendHandle::start(cfg.clone()).expect("BackendHandle::start");
        let mut events = handle.subscribe_events();
        let rt = tokio::runtime::Runtime::new().unwrap();

        let snap0 = handle.current_snapshot();
        assert!(snap0.auto_speak_text);
        assert!(!snap0.can_replay_tts);
        assert!(!snap0.can_replay_voice_turn);
        assert!(!snap0.voice_to_voice_loop);
        assert!(snap0.recent_voice_turns.is_empty());

        // Empty replay requests emit friendly notice without crashing.
        handle.dispatch(BackendCommand::ReplayLastTts);
        let empty_evt = rt.block_on(recv_until(&mut events, |e| {
            matches!(
                e,
                UiTransientEvent::InfoToast { message_en, .. }
                if message_en == NOTHING_TO_REPLAY_NOTICE.en
            )
        }));
        assert!(empty_evt.is_some());

        handle.dispatch(BackendCommand::ReplayVoiceTurn {
            turn_id: None,
            mode: VoiceReplayMode::UserVoiceOnly,
        });
        let empty_voice_evt = rt.block_on(recv_until(&mut events, |e| {
            matches!(
                e,
                UiTransientEvent::InfoToast { message_en, .. }
                if message_en == NOTHING_TO_REPLAY_NOTICE.en
            )
        }));
        assert!(empty_voice_evt.is_some());

        // Auto-Speak Text toggles, emits toast, and persists across restart.
        handle.dispatch(BackendCommand::SetAutoSpeakText(false));
        let off_evt = rt.block_on(recv_until(&mut events, |e| {
            matches!(
                e,
                UiTransientEvent::InfoToast { message_en, .. }
                if message_en == AUTO_SPEAK_OFF_NOTICE.en
            )
        }));
        assert!(off_evt.is_some());
        assert!(!handle.current_snapshot().auto_speak_text);

        // Voice-to-Voice Loop arms cleanly and disarms on StopAudio & navigation.
        handle.dispatch(BackendCommand::SetVoiceToVoiceLoop(true));
        let loop_on_evt = rt.block_on(recv_until(&mut events, |e| {
            matches!(
                e,
                UiTransientEvent::InfoToast { message_en, .. }
                if message_en == VOICE_LOOP_ON_NOTICE.en
            )
        }));
        assert!(loop_on_evt.is_some());

        handle.dispatch(BackendCommand::StopAudio);
        let loop_off_evt = rt.block_on(recv_until(&mut events, |e| {
            matches!(
                e,
                UiTransientEvent::InfoToast { message_en, .. }
                if message_en == VOICE_LOOP_OFF_NOTICE.en
            )
        }));
        assert!(loop_off_evt.is_some());
        assert!(!handle.current_snapshot().voice_to_voice_loop);

        // SpeakCustomText with empty whitespace is a clean no-op; AskAiQuestion works with auto_speak off.
        handle.dispatch(BackendCommand::SpeakCustomText {
            text: "   ".to_string(),
            lang: Language::Tamil,
            label: None,
        });
        handle.dispatch(BackendCommand::AskAiQuestion {
            query: "Explain Kural 1".to_string(),
            seed_kural: Some(1),
        });
        let ai_evt = rt.block_on(recv_until(&mut events, |e| {
            matches!(e, UiTransientEvent::AiAnswerReady(_))
        }));
        assert!(ai_evt.is_some());

        handle.shutdown();

        let handle2 = BackendHandle::start(cfg).expect("restart BackendHandle");
        let reloaded = handle2.current_snapshot();
        assert!(!reloaded.prefs.auto_speak_text);
        assert!(!reloaded.auto_speak_text);
        // Verify UI-thread calls inside an active Tokio runtime do not panic.
        rt.block_on(async {
            let kurals = handle2
                .kurals_in_adhikaram(1)
                .expect("query kurals inside runtime");
            assert!(!kurals.is_empty());
            handle2.shutdown_ref();
        });
    }

    #[test]
    fn backend_automatic_initial_playback_and_persistent_replay_lifecycle() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let handle = BackendHandle::start(cfg).expect("BackendHandle::start");
        let mut events = handle.subscribe_events();
        let rt = tokio::runtime::Runtime::new().unwrap();

        // Start screen begins Idle without active content playback or Replay Audio.
        let snap0 = handle.current_snapshot();
        assert_eq!(snap0.screen, AppScreen::Start);
        assert_eq!(snap0.playback_status, AudioPlaybackStatus::Idle);
        assert!(!snap0.can_replay_tts);

        // When auto_speak_text is disabled (or autoplay blocked), entering content moves cleanly to FallbackReady.
        handle.dispatch(BackendCommand::SetAutoSpeakText(false));
        let off_evt = rt.block_on(recv_until(&mut events, |e| {
            matches!(
                e,
                UiTransientEvent::InfoToast { message_en, .. }
                if message_en == AUTO_SPEAK_OFF_NOTICE.en
            )
        }));
        assert!(off_evt.is_some());

        handle.dispatch(BackendCommand::SelectAge(AgeGroup::Kids));
        std::thread::sleep(Duration::from_millis(80));
        let fallback_snap = handle.current_snapshot();
        assert_eq!(fallback_snap.screen, AppScreen::Kids);
        assert_eq!(
            fallback_snap.playback_status,
            AudioPlaybackStatus::FallbackReady
        );
        assert!(!fallback_snap.can_replay_tts);

        // With auto_speak_text enabled, navigating to new content triggers Loading/Playing or clean FallbackReady.
        handle.dispatch(BackendCommand::SetAutoSpeakText(true));
        handle.dispatch(BackendCommand::OpenKural(2));
        std::thread::sleep(Duration::from_millis(80));
        let nav_snap = handle.current_snapshot();
        assert_eq!(nav_snap.current_kural.kural.number, 2);
        assert!(matches!(
            nav_snap.playback_status,
            AudioPlaybackStatus::Loading
                | AudioPlaybackStatus::Playing
                | AudioPlaybackStatus::Completed
                | AudioPlaybackStatus::FallbackReady
        ));

        // Returning to Start resets content playback state cleanly back to Idle.
        handle.dispatch(BackendCommand::Navigate(AppScreen::Start));
        std::thread::sleep(Duration::from_millis(80));
        let end_snap = handle.current_snapshot();
        assert_eq!(end_snap.screen, AppScreen::Start);
        assert_eq!(end_snap.playback_status, AudioPlaybackStatus::Idle);
        assert!(!end_snap.can_replay_tts);

        handle.shutdown();
    }

    fn make_detected_outcome(age: AgeGroup) -> AgeOutcome {
        AgeOutcome::Detected(AgeDetection {
            age,
            confidence: 0.88,
            low_confidence: false,
            f0_hz: match age {
                AgeGroup::Kids => 290.0,
                AgeGroup::Youth => 195.0,
                AgeGroup::Adult => 130.0,
            },
            formant_dispersion_hz: 1050.0,
            vtl_cm: 14.5,
            latency_ms: 12,
        })
    }

    fn spawn_test_controller(
        cfg: &AppConfig,
    ) -> (
        BackendController,
        watch::Receiver<Arc<UiSnapshot>>,
        mpsc::Receiver<UiTransientEvent>,
        AudioHandle,
        AiWorkerHandle,
    ) {
        let corpus = KuralDb::open_with_models_dir(&cfg.paths.kural_db, &cfg.paths.models_dir)
            .expect("open corpus");
        let catalog = corpus.get_catalog().expect("catalog");
        let user_state = UserStateStore::open(&cfg.paths.user_state_db, cfg.audio.master_volume)
            .expect("open user_state");
        let (prefs, kids_progress, youth_progress, bookmarks) =
            user_state.load_snapshot_state(&corpus).expect("load state");
        let current_kural = corpus.get_kural_full(1).expect("kural 1");
        let pool = default_pool_or_fallback(&corpus, AppScreen::Start, 1).expect("pool");
        let (ai_worker, speech_caps) =
            AiWorkerHandle::spawn(&cfg.paths.models_dir, prefs.lang, &cfg.ai).expect("ai worker");
        let audio = AudioHandle::spawn_with_cache_limits(
            &cfg.audio,
            None,
            cfg.ai.tts_cache_max_entries,
            cfg.ai.tts_cache_max_bytes,
        );
        let age_classifier = Arc::new(AgeClassifier::new(cfg.age_ai.clone()));
        let llm_client = LocalLlmClient::new(cfg.ai.clone());
        let requested_scholar = Scholar::MuVa;
        let effective_scholar = resolve_effective_scholar(&current_kural, requested_scholar);
        let initial_snapshot = Arc::new(UiSnapshot {
            prefs: prefs.clone(),
            screen: AppScreen::Start,
            modal: None,
            current_kural,
            requested_scholar,
            effective_scholar,
            active_filter: None,
            pool_len: pool.len(),
            pool_idx: 0,
            kids_progress,
            youth_progress,
            bookmarks,
            audio_state: AudioState::Idle,
            playback_status: AudioPlaybackStatus::Idle,
            has_replay_clip: false,
            recent_voice_turns: Vec::new(),
            can_replay_tts: false,
            can_replay_voice_turn: false,
            auto_speak_text: prefs.auto_speak_text,
            auto_age_route_on_start: true,
            voice_to_voice_loop: false,
            active_replay_label: None,
            system_health: SystemHealth {
                db_ok: true,
                user_state_ok: true,
                audio_ok: audio.is_healthy(),
                embeddings_loaded: corpus.embeddings_loaded(),
                vad_loaded: false,
                active_stt_loaded: speech_caps.active_stt_loaded,
                active_tts_loaded: speech_caps.active_tts_loaded,
                degraded_reason: None,
                governance_verified: None,
            },
            ai_stage: AiTurnStage::Idle,
            pending_ai_query: None,
            practice: None,
        });
        let (snapshot_tx, snapshot_rx) = watch::channel(initial_snapshot.clone());
        let (event_tx, event_rx) = mpsc::channel(EVENT_QUEUE_CAP);
        let ctrl = BackendController::new(
            cfg.clone(),
            corpus,
            catalog,
            user_state,
            audio.clone(),
            age_classifier,
            llm_client,
            None,
            ai_worker.clone(),
            snapshot_tx,
            initial_snapshot,
            event_tx,
            pool,
            speech_caps.tts_model_fingerprint,
            if cfg.telemetry.trace_enabled {
                TraceSinkHandle::spawn(
                    cfg.resolved_trace_path(),
                    cfg.telemetry.trace_max_bytes,
                    cfg.telemetry.trace_max_rotated,
                    cfg.telemetry.scrub_pii,
                )
                .unwrap_or_else(|_| TraceSinkHandle::noop())
            } else {
                TraceSinkHandle::noop()
            },
            Arc::new(AtomicBool::new(false)),
        );
        (ctrl, snapshot_rx, event_rx, audio, ai_worker)
    }

    #[test]
    fn resolve_start_voice_age_route_handles_acoustic_keywords_and_retry() {
        assert_eq!(
            resolve_session_gated_age_route(&make_detected_outcome(AgeGroup::Kids), None, None),
            Some(AgeGroup::Kids)
        );
        assert_eq!(
            resolve_session_gated_age_route(
                &make_detected_outcome(AgeGroup::Youth),
                Some("hello"),
                None
            ),
            Some(AgeGroup::Youth)
        );
        assert_eq!(
            resolve_session_gated_age_route(&make_detected_outcome(AgeGroup::Adult), None, None),
            Some(AgeGroup::Adult)
        );

        // Explicit English & Tamil keywords override acoustic detection or Retry.
        let retry = AgeOutcome::Retry(RetryReason::TooShort);
        assert_eq!(resolve_session_gated_age_route(&retry, None, None), None);
        assert_eq!(
            resolve_session_gated_age_route(&retry, Some("I am a kid"), None),
            Some(AgeGroup::Kids)
        );
        assert_eq!(
            resolve_session_gated_age_route(
                &make_detected_outcome(AgeGroup::Adult),
                Some("சிறுவர் பகுதி"),
                None
            ),
            Some(AgeGroup::Kids)
        );
        assert_eq!(
            resolve_session_gated_age_route(&retry, Some("குழந்தை"), None),
            Some(AgeGroup::Kids)
        );
        assert_eq!(
            resolve_session_gated_age_route(&retry, Some("Open youth student mode"), None),
            Some(AgeGroup::Youth)
        );
        assert_eq!(
            resolve_session_gated_age_route(&retry, Some("இளைஞர் மாணவர்"), None),
            Some(AgeGroup::Youth)
        );
        assert_eq!(
            resolve_session_gated_age_route(
                &make_detected_outcome(AgeGroup::Kids),
                Some("elder scholar"),
                None
            ),
            Some(AgeGroup::Adult)
        );
        assert_eq!(
            resolve_session_gated_age_route(&retry, Some("பெரியவர் அறிஞர்"), None),
            Some(AgeGroup::Adult)
        );
        assert_eq!(
            resolve_session_gated_age_route(&retry, Some("பெரியோர்"), None),
            Some(AgeGroup::Adult)
        );
    }

    #[test]
    fn extract_opening_followup_command_ignores_greetings_and_routes_commands() {
        let ctx = RouterContext {
            screen: AppScreen::Youth,
            modal: None,
            active_kural: 481,
            active_scholar: Scholar::MuVa,
            speech_speed: 1.0,
            muted: false,
        };

        for ignored in [
            None,
            Some(""),
            Some("hello"),
            Some("hi"),
            Some("vanakkam"),
            Some("வணக்கம்"),
            Some("hello i want to learn thirukkural"),
            Some("tell me"),
            Some("Explain Kural 1"),
            Some("kids"),
            Some("open youth mode"),
            Some("i am an adult"),
            Some("சிறுவர் பகுதி"),
            Some("பெரியவர் பகுதி"),
        ] {
            assert_eq!(
                extract_opening_followup_command(ignored, Language::English, ctx),
                None,
                "expected greeting/age/non-nav utterance to be ignored: {ignored:?}"
            );
        }

        assert_eq!(
            extract_opening_followup_command(Some("Open Kural 42"), Language::English, ctx),
            Some(BackendCommand::OpenKural(42))
        );
        assert_eq!(
            extract_opening_followup_command(Some("Adhikaram 10"), Language::English, ctx),
            Some(BackendCommand::OpenAdhikaram(10))
        );
        assert_eq!(
            extract_opening_followup_command(Some("Discuss"), Language::English, ctx),
            Some(BackendCommand::OpenModal(ModalKind::AiChat {
                seed_kural: Some(481),
            }))
        );
        assert_eq!(
            extract_opening_followup_command(Some("விவாதி"), Language::Tamil, ctx),
            Some(BackendCommand::OpenModal(ModalKind::AiChat {
                seed_kural: Some(481),
            }))
        );
    }

    #[test]
    fn start_voice_auto_route_navigates_with_toast_and_guards_stale_results() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let rt = tokio::runtime::Runtime::new().unwrap();

        rt.block_on(async {
            for (age, expected_screen, expected_toast_en) in [
                (AgeGroup::Kids, AppScreen::Kids, AGE_MODE_OPENED_KIDS.en),
                (AgeGroup::Youth, AppScreen::Youth, AGE_MODE_OPENED_YOUTH.en),
                (AgeGroup::Adult, AppScreen::Adult, AGE_MODE_OPENED_ADULT.en),
            ] {
                let sub_dir = tmp.path().join(format!("case_{age}"));
                std::fs::create_dir_all(&sub_dir).unwrap();
                let mut sub_cfg = cfg.clone();
                sub_cfg.paths.user_state_db = sub_dir.join("user_state.db");

                let (mut ctrl, snap_rx, mut evt_rx, audio, ai_worker) =
                    spawn_test_controller(&sub_cfg);
                assert!(snap_rx.borrow().auto_age_route_on_start);

                ctrl.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                    session_id: ctrl.voice_session_id,
                    nav_epoch: ctrl.nav_epoch,
                    lang: Language::English,
                    detected_language: None,
                    auto_triggered: true,
                    age_timed_out: false,
                    outcome: make_detected_outcome(age),
                    transcript: Some("hello i want to learn thirukkural".to_string()),
                    caps: None,
                });

                assert_eq!(ctrl.state.screen, expected_screen);
                assert_eq!(snap_rx.borrow().screen, expected_screen);

                let mut saw_toast = false;
                let mut saw_age_result = false;
                while let Ok(evt) = evt_rx.try_recv() {
                    match evt {
                        UiTransientEvent::InfoToast { message_en, .. }
                            if message_en == expected_toast_en =>
                        {
                            saw_toast = true;
                        }
                        UiTransientEvent::AgeResult(AgeOutcome::Detected(det))
                            if det.age == age =>
                        {
                            saw_age_result = true;
                        }
                        _ => {}
                    }
                }
                assert!(saw_toast, "expected bilingual opened toast for {age}");
                assert!(saw_age_result, "expected AgeResult for {age}");

                ctrl.cancel_active_tts();
                ctrl.cancel_active_capture();
                ai_worker.shutdown();
                audio.shutdown();
            }

            // Race guard: manual SelectAge increments nav_epoch and leaves Start; stale result is dropped.
            let stale_dir = tmp.path().join("case_stale");
            std::fs::create_dir_all(&stale_dir).unwrap();
            let mut stale_cfg = cfg.clone();
            stale_cfg.paths.user_state_db = stale_dir.join("user_state.db");
            let (mut ctrl, _snap_rx, mut evt_rx, audio, ai_worker) =
                spawn_test_controller(&stale_cfg);

            let stale_session = ctrl.voice_session_id;
            let stale_epoch = ctrl.nav_epoch;
            ctrl.handle_command(BackendCommand::SelectAge(AgeGroup::Adult));
            assert_eq!(ctrl.state.screen, AppScreen::Adult);
            assert_ne!(ctrl.nav_epoch, stale_epoch);

            ctrl.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                session_id: stale_session,
                nav_epoch: stale_epoch,
                lang: Language::English,
                detected_language: None,
                auto_triggered: true,
                age_timed_out: false,
                outcome: make_detected_outcome(AgeGroup::Kids),
                transcript: Some("Open Kural 42".to_string()),
                caps: None,
            });
            assert_eq!(ctrl.state.screen, AppScreen::Adult);
            assert_ne!(ctrl.state.current_kural.kural.number, 42);
            while let Ok(evt) = evt_rx.try_recv() {
                assert!(
                    !matches!(evt, UiTransientEvent::AgeResult(_)),
                    "stale result must not emit AgeResult"
                );
            }

            // Opening follow-up command & question routing.
            let cmd_dir = tmp.path().join("case_followup_cmd");
            std::fs::create_dir_all(&cmd_dir).unwrap();
            let mut cmd_cfg = cfg.clone();
            cmd_cfg.paths.user_state_db = cmd_dir.join("user_state.db");
            let (mut ctrl_cmd, _snap_rx2, _evt_rx2, audio2, ai_worker2) =
                spawn_test_controller(&cmd_cfg);
            ctrl_cmd.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                session_id: ctrl_cmd.voice_session_id,
                nav_epoch: ctrl_cmd.nav_epoch,
                lang: Language::English,
                detected_language: None,
                auto_triggered: true,
                age_timed_out: false,
                outcome: make_detected_outcome(AgeGroup::Youth),
                transcript: Some("Open Kural 42".to_string()),
                caps: None,
            });
            assert_eq!(ctrl_cmd.state.screen, AppScreen::Youth);
            assert_eq!(ctrl_cmd.state.current_kural.kural.number, 42);

            // Reset back to Start and verify multi-word Start speech NEVER auto-opens Discuss.
            ctrl_cmd.handle_command(BackendCommand::Navigate(AppScreen::Start));
            ctrl_cmd.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                session_id: ctrl_cmd.voice_session_id,
                nav_epoch: ctrl_cmd.nav_epoch,
                lang: Language::English,
                detected_language: None,
                auto_triggered: false,
                age_timed_out: false,
                outcome: make_detected_outcome(AgeGroup::Adult),
                transcript: Some("Explain Kural 1".to_string()),
                caps: None,
            });
            assert_eq!(ctrl_cmd.state.screen, AppScreen::Adult);
            assert!(ctrl_cmd.state.modal.is_none());
            assert!(ctrl_cmd.state.recent_voice_turns.is_empty());
            assert_eq!(
                ctrl_cmd.default_content_target(),
                Some(kural_core::SpeakTarget::KuralAndMeaning)
            );

            // Explicit "Discuss" on Start-screen voice detection opens ModalKind::AiChat.
            ctrl_cmd.handle_command(BackendCommand::Navigate(AppScreen::Start));
            ctrl_cmd.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                session_id: ctrl_cmd.voice_session_id,
                nav_epoch: ctrl_cmd.nav_epoch,
                lang: Language::English,
                detected_language: None,
                auto_triggered: false,
                age_timed_out: false,
                outcome: make_detected_outcome(AgeGroup::Adult),
                transcript: Some("Discuss".to_string()),
                caps: None,
            });
            assert_eq!(ctrl_cmd.state.screen, AppScreen::Adult);
            assert!(matches!(
                ctrl_cmd.state.modal,
                Some(ModalKind::AiChat { .. })
            ));

            ctrl_cmd.cancel_active_tts();
            ctrl_cmd.cancel_active_capture();
            ai_worker2.shutdown();
            audio2.shutdown();
            ctrl.cancel_active_tts();
            ctrl.cancel_active_capture();
            ai_worker.shutdown();
            audio.shutdown();
        });
    }

    #[test]
    fn start_voice_auto_route_switches_language_to_tamil_and_english_and_preserves_mixed_fallback()
    {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let rt = tokio::runtime::Runtime::new().unwrap();

        rt.block_on(async {
            let (mut ctrl, snap_rx, _evt_rx, audio, ai_worker) = spawn_test_controller(&cfg);
            ctrl.handle_command(BackendCommand::SetAutoSpeakText(false));

            // 1. Tamil wake & query speech while app starts in English -> switches to Tamil + age screen.
            for (age, expected_screen, phrase) in [
                (AgeGroup::Kids, AppScreen::Kids, "Thiruvalluvar AI Tamil"),
                (
                    AgeGroup::Youth,
                    AppScreen::Youth,
                    "வணக்கம் திருக்குறள் சொல்லுங்கள்",
                ),
                (AgeGroup::Adult, AppScreen::Adult, "vanakkam sollungal"),
            ] {
                ctrl.handle_command(BackendCommand::SetLanguage(Language::English));
                ctrl.handle_command(BackendCommand::Navigate(AppScreen::Start));
                assert_eq!(ctrl.state.prefs.lang, Language::English);

                ctrl.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                    session_id: ctrl.voice_session_id,
                    nav_epoch: ctrl.nav_epoch,
                    lang: Language::Tamil,
                    detected_language: None,
                    auto_triggered: false,
                    age_timed_out: false,
                    outcome: make_detected_outcome(age),
                    transcript: Some(phrase.to_string()),
                    caps: None,
                });

                assert_eq!(ctrl.state.prefs.lang, Language::Tamil, "phrase={phrase}");
                assert_eq!(snap_rx.borrow().prefs.lang, Language::Tamil);
                assert_eq!(ctrl.state.screen, expected_screen);
                assert_eq!(snap_rx.borrow().screen, expected_screen);
            }

            // 2. English wake & query speech while app starts in Tamil -> switches to English + age screen.
            for (age, expected_screen, phrase) in [
                (AgeGroup::Kids, AppScreen::Kids, "Thiruvalluvar AI English"),
                (
                    AgeGroup::Youth,
                    AppScreen::Youth,
                    "Hello I want to learn Thirukkural",
                ),
                (AgeGroup::Adult, AppScreen::Adult, "திருவள்ளுவர் ஏ ஐ இங்கிலீஷ்"),
            ] {
                ctrl.handle_command(BackendCommand::SetLanguage(Language::Tamil));
                ctrl.handle_command(BackendCommand::Navigate(AppScreen::Start));
                assert_eq!(ctrl.state.prefs.lang, Language::Tamil);

                ctrl.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                    session_id: ctrl.voice_session_id,
                    nav_epoch: ctrl.nav_epoch,
                    lang: Language::English,
                    detected_language: None,
                    auto_triggered: false,
                    age_timed_out: false,
                    outcome: make_detected_outcome(age),
                    transcript: Some(phrase.to_string()),
                    caps: None,
                });

                assert_eq!(ctrl.state.prefs.lang, Language::English, "phrase={phrase}");
                assert_eq!(snap_rx.borrow().prefs.lang, Language::English);
                assert_eq!(ctrl.state.screen, expected_screen);
                assert_eq!(snap_rx.borrow().screen, expected_screen);
            }

            // 3. Mixed/Tanglish & neutral utterances preserve current language while routing age tier.
            for start_lang in [Language::Tamil, Language::English] {
                for mixed in ["vanakkam hello", "Thiruvalluvar AI"] {
                    ctrl.handle_command(BackendCommand::SetLanguage(start_lang));
                    ctrl.handle_command(BackendCommand::Navigate(AppScreen::Start));

                    ctrl.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                        session_id: ctrl.voice_session_id,
                        nav_epoch: ctrl.nav_epoch,
                        lang: start_lang,
                        detected_language: None,
                        auto_triggered: true,
                        age_timed_out: false,
                        outcome: make_detected_outcome(AgeGroup::Youth),
                        transcript: Some(mixed.to_string()),
                        caps: None,
                    });

                    assert_eq!(
                        ctrl.state.prefs.lang, start_lang,
                        "mixed fallback start_lang={start_lang:?} phrase={mixed}"
                    );
                    assert_eq!(snap_rx.borrow().prefs.lang, start_lang);
                    assert_eq!(ctrl.state.screen, AppScreen::Youth);
                }
            }

            // 4. Combined language switch + opening follow-up command ("Thiruvalluvar AI English Open Kural 42").
            ctrl.handle_command(BackendCommand::SetLanguage(Language::Tamil));
            ctrl.handle_command(BackendCommand::Navigate(AppScreen::Start));
            ctrl.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                session_id: ctrl.voice_session_id,
                nav_epoch: ctrl.nav_epoch,
                lang: Language::English,
                detected_language: None,
                auto_triggered: false,
                age_timed_out: false,
                outcome: make_detected_outcome(AgeGroup::Youth),
                transcript: Some("Thiruvalluvar AI English Open Kural 42".to_string()),
                caps: None,
            });
            assert_eq!(ctrl.state.prefs.lang, Language::English);
            assert_eq!(ctrl.state.screen, AppScreen::Youth);
            assert_eq!(ctrl.state.current_kural.kural.number, 42);

            ctrl.cancel_active_tts();
            ctrl.cancel_active_capture();
            ai_worker.shutdown();
            audio.shutdown();
        });
    }

    #[test]
    fn adult_entry_default_target_and_manual_ai_chat_bilingual() {
        let tmp = TempDir::new().expect("tempdir");
        let mock_llm = spawn_mock_llm_sse_server(
            "குறள் ஒன்று: அகரம் போல அறமே முதன்மையானது.",
            "Kural one teaches that virtue is the foundation of life.",
        );
        let mut cfg = test_config(&tmp);
        cfg.ai.llm_endpoint = mock_llm.endpoint.clone();
        let handle = BackendHandle::start(cfg).expect("BackendHandle::start");
        let mut events = handle.subscribe_events();
        let rt = tokio::runtime::Runtime::new().unwrap();

        // Manual entry to Adult keeps Discuss closed and defaults to KuralAndMeaning.
        handle.dispatch(BackendCommand::SelectAge(AgeGroup::Adult));
        handle.dispatch(BackendCommand::OpenKural(395));
        handle.dispatch(BackendCommand::SelectCommentary(Scholar::Parimel));
        std::thread::sleep(Duration::from_millis(80));
        let adult_snap = handle.current_snapshot();
        assert_eq!(adult_snap.screen, AppScreen::Adult);
        assert!(adult_snap.modal.is_none());

        // Speaking current ScholarCommentary(Parimel) while requested_scholar is already Parimel
        // must not emit a duplicate CommentaryFallbackNotice.
        handle.dispatch(BackendCommand::SpeakCurrent(
            kural_core::SpeakTarget::ScholarCommentary(Scholar::Parimel),
        ));
        std::thread::sleep(Duration::from_millis(80));
        let mut fallback_notices = 0usize;
        while let Ok(evt) = events.try_recv() {
            if matches!(evt, UiTransientEvent::CommentaryFallbackNotice { .. }) {
                fallback_notices += 1;
            }
        }
        assert_eq!(fallback_notices, 1);

        // Explicitly opening Discuss (ModalKind::AiChat) and asking questions works in English & Tamil.
        handle.dispatch(BackendCommand::OpenModal(ModalKind::AiChat {
            seed_kural: Some(1),
        }));
        std::thread::sleep(Duration::from_millis(50));
        assert!(matches!(
            handle.current_snapshot().modal,
            Some(ModalKind::AiChat {
                seed_kural: Some(1)
            })
        ));

        handle.dispatch(BackendCommand::SetLanguage(Language::English));
        handle.dispatch(BackendCommand::AskAiQuestion {
            query: "What does Kural 1 teach?".to_string(),
            seed_kural: Some(1),
        });
        let en_evt = rt.block_on(recv_until(&mut events, |e| {
            matches!(e, UiTransientEvent::AiAnswerReady(_))
        }));
        let Some(UiTransientEvent::AiAnswerReady(en_ans)) = en_evt else {
            panic!("expected English AiAnswerReady");
        };
        assert!(!en_ans.answer_en.trim().is_empty());

        handle.dispatch(BackendCommand::SetLanguage(Language::Tamil));
        handle.dispatch(BackendCommand::AskAiQuestion {
            query: "குறள் 1 பொருள் என்ன?".to_string(),
            seed_kural: Some(1),
        });
        let ta_evt = rt.block_on(recv_until(&mut events, |e| {
            matches!(e, UiTransientEvent::AiAnswerReady(_))
        }));
        let Some(UiTransientEvent::AiAnswerReady(ta_ans)) = ta_evt else {
            panic!("expected Tamil AiAnswerReady");
        };
        assert!(!ta_ans.answer_ta.trim().is_empty());

        handle.shutdown();
    }

    #[test]
    fn voice_garbage_guard_single_digit_kural_and_range_errors() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let rt = tokio::runtime::Runtime::new().unwrap();

        rt.block_on(async {
            let (mut ctrl, _snap_rx, mut evt_rx, audio, ai_worker) = spawn_test_controller(&cfg);
            ctrl.handle_command(BackendCommand::SelectAge(AgeGroup::Youth));
            while evt_rx.try_recv().is_ok() {}

            // Empty, punctuation-only, and 1-char noise must emit VOICE_UNCLEAR_RETRY_NOTICE
            // and NEVER route into SemanticExplainer / AiChat.
            for noise in ["", "   ", "...", "?!", "a", "அ", "0"] {
                ctrl.route_recognized_voice(
                    noise.to_string(),
                    Language::Tamil,
                    None,
                    ctrl.voice_session_id,
                    ctrl.nav_epoch,
                );
                let mut saw_unclear = false;
                while let Ok(evt) = evt_rx.try_recv() {
                    if let UiTransientEvent::InfoToast { message_en, .. } = &evt
                        && message_en == VOICE_UNCLEAR_RETRY_NOTICE.en
                    {
                        saw_unclear = true;
                    }
                    assert!(
                        !matches!(evt, UiTransientEvent::AiAnswerReady(_)),
                        "noise {noise:?} must never reach AI Q&A"
                    );
                }
                assert!(
                    saw_unclear,
                    "expected VOICE_UNCLEAR_RETRY_NOTICE for {noise:?}"
                );
                assert!(ctrl.state.modal.is_none());
                assert!(ctrl.state.recent_voice_turns.is_empty());
            }

            // Out-of-range numbers emit VOICE_KURAL_RANGE_ERROR ErrorToast.
            for oor in ["1500", "kural 0", "குறள் 2000"] {
                ctrl.route_recognized_voice(
                    oor.to_string(),
                    Language::English,
                    None,
                    ctrl.voice_session_id,
                    ctrl.nav_epoch,
                );
                let mut saw_range_err = false;
                while let Ok(evt) = evt_rx.try_recv() {
                    if let UiTransientEvent::ErrorToast { message_en, .. } = &evt
                        && message_en == VOICE_KURAL_RANGE_ERROR.en
                    {
                        saw_range_err = true;
                    }
                }
                assert!(
                    saw_range_err,
                    "expected VOICE_KURAL_RANGE_ERROR for {oor:?}"
                );
            }

            // Single-digit Kural ("1" and Tamil "௪" = 4) opens Kural & forces KuralAndMeaning.
            ctrl.route_recognized_voice(
                "1".to_string(),
                Language::English,
                None,
                ctrl.voice_session_id,
                ctrl.nav_epoch,
            );
            assert_eq!(ctrl.state.current_kural.kural.number, 1);
            assert_eq!(
                ctrl.active_content_key.map(|k| k.target),
                Some(kural_core::SpeakTarget::KuralAndMeaning)
            );

            ctrl.route_recognized_voice(
                "௪".to_string(),
                Language::Tamil,
                None,
                ctrl.voice_session_id,
                ctrl.nav_epoch,
            );
            assert_eq!(ctrl.state.current_kural.kural.number, 4);
            assert_eq!(
                ctrl.active_content_key.map(|k| k.target),
                Some(kural_core::SpeakTarget::KuralAndMeaning)
            );

            // Configured voice_loop_max_silence_timeouts disarms loop cleanly.
            ctrl.config.audio.voice_loop_max_silence_timeouts = 3;
            ctrl.state.voice_to_voice_loop = true;
            for step in 1..=3 {
                ctrl.route_recognized_voice(
                    "...".to_string(),
                    Language::English,
                    None,
                    ctrl.voice_session_id,
                    ctrl.nav_epoch,
                );
                if step < 3 {
                    assert!(ctrl.state.voice_to_voice_loop);
                } else {
                    assert!(!ctrl.state.voice_to_voice_loop);
                }
            }

            ctrl.cancel_active_tts();
            ctrl.cancel_active_capture();
            ai_worker.shutdown();
            audio.shutdown();
        });
    }

    #[test]
    fn voice_open_kural_forces_kural_and_meaning_across_screens_even_with_auto_speak_off() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let rt = tokio::runtime::Runtime::new().unwrap();

        rt.block_on(async {
            let (mut ctrl, snap_rx, _evt_rx, audio, ai_worker) = spawn_test_controller(&cfg);
            ctrl.handle_command(BackendCommand::SetAutoSpeakText(false));

            for age in [AgeGroup::Kids, AgeGroup::Youth, AgeGroup::Adult] {
                ctrl.handle_command(BackendCommand::SelectAge(age));
                for lang in [Language::Tamil, Language::English] {
                    ctrl.state.prefs.lang = lang;
                    ctrl.state.modal = Some(ModalKind::Search {
                        initial_tab: SearchTab::Query,
                    });
                    ctrl.route_recognized_voice(
                        "read kural 42".to_string(),
                        lang,
                        None,
                        ctrl.voice_session_id,
                        ctrl.nav_epoch,
                    );
                    let snap = snap_rx.borrow().clone();
                    assert_eq!(snap.current_kural.kural.number, 42);
                    assert!(snap.modal.is_none());
                    assert_eq!(
                        ctrl.active_content_key,
                        Some(ContentAudioKey {
                            screen: AppScreen::from(age),
                            kural_number: 42,
                            lang,
                            effective_scholar: snap.effective_scholar,
                            target: kural_core::SpeakTarget::KuralAndMeaning,
                        })
                    );
                    assert_eq!(snap.playback_status, AudioPlaybackStatus::Loading);
                }
            }

            ctrl.cancel_active_tts();
            ctrl.cancel_active_capture();
            ai_worker.shutdown();
            audio.shutdown();
        });
    }

    #[test]
    fn degraded_reason_and_startup_info_toast_emit_once_when_models_missing() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let handle = BackendHandle::start(cfg).expect("BackendHandle::start");
        let mut events = handle.subscribe_events();
        let snap = handle.current_snapshot();
        assert!(snap.system_health.degraded_reason.is_some());

        let mut startup_toasts = 0usize;
        while let Ok(evt) = events.try_recv() {
            if let UiTransientEvent::InfoToast { message_en, .. } = evt
                && message_en.starts_with("Running in fallback mode")
            {
                startup_toasts += 1;
            }
        }
        assert_eq!(startup_toasts, 1);
        handle.shutdown();
    }

    #[test]
    fn startup_manifest_mismatch_flags_degraded_and_blocks_strict_mode() {
        let tmp = TempDir::new().expect("tempdir");
        let models_dir = tmp.path().join("models");
        std::fs::create_dir_all(models_dir.join("vad")).unwrap();
        let vad = models_dir.join("vad/silero_vad.onnx");
        std::fs::write(&vad, b"corrupted-vad").unwrap();
        let sums = format!("{}  ./vad/silero_vad.onnx\n", "a".repeat(64));
        std::fs::write(models_dir.join("SHA256SUMS"), sums).unwrap();

        let mut cfg_lenient = test_config(&tmp);
        cfg_lenient.paths.models_dir = models_dir.clone();
        cfg_lenient.governance.verify_manifest_on_startup = true;
        cfg_lenient.governance.strict_manifest = false;
        let handle = BackendHandle::start(cfg_lenient).expect("non-strict allows degraded boot");
        let snap = handle.current_snapshot();
        assert_eq!(snap.system_health.governance_verified, Some(false));
        assert!(
            snap.system_health
                .degraded_reason
                .as_deref()
                .is_some_and(|r| r.contains("manifest"))
        );
        handle.shutdown();

        let mut cfg_strict = test_config(&tmp);
        cfg_strict.paths.models_dir = models_dir;
        cfg_strict.governance.verify_manifest_on_startup = true;
        cfg_strict.governance.strict_manifest = true;
        let err = match BackendHandle::start(cfg_strict) {
            Ok(_) => panic!("strict_manifest must reject tampered artifacts"),
            Err(e) => e,
        };
        assert!(matches!(err, BackendError::Init(_)));
    }

    #[test]
    fn backend_handle_writes_scrubbed_rag_traces_jsonl_without_audio() {
        let tmp = TempDir::new().expect("tempdir");
        let trace_path = tmp.path().join("traces/rag_traces.jsonl");
        let mock_llm = spawn_mock_llm_sse_server(
            "நல்லொழுக்கம் வாழ்க்கையின் அடிப்படை.",
            "Virtuous conduct forms the basis of a noble life.",
        );
        let mut cfg = test_config(&tmp);
        cfg.ai.llm_endpoint = mock_llm.endpoint.clone();
        cfg.telemetry.trace_enabled = true;
        cfg.telemetry.trace_file = Some(trace_path.clone());
        cfg.telemetry.scrub_pii = true;

        let handle = BackendHandle::start(cfg).expect("BackendHandle::start");
        let mut events = handle.subscribe_events();
        handle.dispatch(BackendCommand::AskAiQuestion {
            query: "Explain Kural 1; contact test.user@example.com or 9876543210".into(),
            seed_kural: None,
        });

        let rt = tokio::runtime::Runtime::new().unwrap();
        let got_answer = rt.block_on(async {
            recv_until(&mut events, |e| {
                matches!(e, UiTransientEvent::AiAnswerReady(_))
            })
            .await
        });
        assert!(got_answer.is_some(), "expected AiAnswerReady");
        handle.shutdown();

        let content = std::fs::read_to_string(&trace_path).expect("rag_traces.jsonl written");
        let lines: Vec<&str> = content.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(lines.len(), 1);
        let parsed = kural_ai::parse_trace_span_json(lines[0]).expect("valid trace jsonl");
        assert!(parsed.redacted_query.contains("Kural 1"));
        assert!(parsed.redacted_query.contains("[REDACTED_EMAIL]"));
        assert!(parsed.redacted_query.contains("[REDACTED_PHONE]"));
        assert_eq!(parsed.route, "local_llm");
        assert_eq!(parsed.cited_kurals, vec![1]);
        assert!(!content.contains("test.user@example.com"));
        assert!(!content.contains("9876543210"));
        assert!(!lines[0].contains("samples_16k"));
        assert!(!lines[0].contains("pcm"));
    }

    #[test]
    fn ai_timeouts_emit_bilingual_error_toast_deterministically() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let rt = tokio::runtime::Runtime::new().unwrap();

        rt.block_on(async {
            let (mut ctrl, snap_rx, mut evt_rx, audio, ai_worker) = spawn_test_controller(&cfg);
            while evt_rx.try_recv().is_ok() {}

            // 1. Elapsed tokio::time::timeout -> TextAiDone -> ErrorToast (bilingual)
            let timed_out_text: Result<GroundedAnswer, BilingualMsg> =
                match tokio::time::timeout(Duration::from_millis(1), std::future::pending::<()>())
                    .await
                {
                    Ok(()) => unreachable!("pending future cannot complete"),
                    Err(_) => Err(ai_inference_timeout_msg(5000)),
                };
            ctrl.ai_epoch = ctrl.ai_epoch.wrapping_add(1);
            let cur_ai_epoch = ctrl.ai_epoch;
            ctrl.handle_internal(InternalMsg::TextAiDone {
                ai_epoch: cur_ai_epoch,
                query: "What does Kural 1 teach?".to_string(),
                turn_id: None,
                already_streamed_tts: false,
                result: timed_out_text,
            });
            let text_toast = evt_rx.try_recv().expect("TextAiDone ErrorToast");
            match text_toast {
                UiTransientEvent::ErrorToast {
                    message_ta,
                    message_en,
                } => {
                    assert!(!message_ta.trim().is_empty());
                    assert!(!message_en.trim().is_empty());
                    assert!(message_ta.contains("5000 மி.வி."));
                    assert!(message_en.contains("5000 ms"));
                    assert!(!message_ta.chars().any(|c| c.is_ascii_alphabetic()));
                }
                other => panic!("expected ErrorToast for TextAiDone, got {other:?}"),
            }

            // 2. Elapsed tokio::time::timeout -> VoiceAiDone -> disarms voice loop + ErrorToast
            ctrl.state.voice_to_voice_loop = true;
            let timed_out_voice_ai: Result<GroundedAnswer, BilingualMsg> =
                match tokio::time::timeout(Duration::from_millis(1), std::future::pending::<()>())
                    .await
                {
                    Ok(()) => unreachable!("pending future cannot complete"),
                    Err(_) => Err(ai_inference_timeout_msg(4321)),
                };
            ctrl.handle_internal(InternalMsg::VoiceAiDone {
                session_id: ctrl.voice_session_id,
                nav_epoch: ctrl.nav_epoch,
                turn_id: None,
                seed_kural: Some(1),
                lang: Language::Tamil,
                already_streamed_tts: false,
                result: timed_out_voice_ai,
            });
            assert!(!snap_rx.borrow().voice_to_voice_loop);
            let voice_ai_toast = evt_rx.try_recv().expect("VoiceAiDone ErrorToast");
            match voice_ai_toast {
                UiTransientEvent::ErrorToast {
                    message_ta,
                    message_en,
                } => {
                    assert!(!message_ta.trim().is_empty());
                    assert!(!message_en.trim().is_empty());
                    assert!(message_ta.contains("4321 மி.வி."));
                    assert!(message_en.contains("4321 ms"));
                    assert!(!message_ta.chars().any(|c| c.is_ascii_alphabetic()));
                }
                other => panic!("expected ErrorToast for VoiceAiDone, got {other:?}"),
            }

            // 3. AiError::Timeout (STT) -> VoiceCmdTranscribed -> disarms loop + ErrorToast
            ctrl.state.voice_to_voice_loop = true;
            let stt_err = AiError::Timeout {
                operation: "stt_transcribe",
                timeout_ms: 8000,
            };
            let stt_msg = match stt_err {
                AiError::Timeout { timeout_ms, .. } => stt_timeout_msg(timeout_ms),
                other => unreachable!("unexpected error: {other}"),
            };
            ctrl.handle_internal(InternalMsg::VoiceCmdTranscribed {
                session_id: ctrl.voice_session_id,
                nav_epoch: ctrl.nav_epoch,
                lang: Language::English,
                origin: VoiceOrigin::Screen,
                is_timeout: false,
                captured_user_16k: None,
                transcript: Err(stt_msg),
                caps: None,
            });
            assert!(!snap_rx.borrow().voice_to_voice_loop);
            let stt_toast = evt_rx.try_recv().expect("VoiceCmdTranscribed ErrorToast");
            match stt_toast {
                UiTransientEvent::ErrorToast {
                    message_ta,
                    message_en,
                } => {
                    assert!(!message_ta.trim().is_empty());
                    assert!(!message_en.trim().is_empty());
                    assert!(message_ta.contains("8000 மி.வி."));
                    assert!(message_en.contains("8000 ms"));
                    assert!(!message_ta.chars().any(|c| c.is_ascii_alphabetic()));
                }
                other => panic!("expected ErrorToast for VoiceCmdTranscribed, got {other:?}"),
            }

            // 4. AiError::Timeout (TTS) -> TtsFinished -> resets playback + ErrorToast
            ctrl.handle_command(BackendCommand::SelectAge(AgeGroup::Youth));
            ctrl.state.playback_status = AudioPlaybackStatus::Loading;
            let tts_err = AiError::Timeout {
                operation: "tts_synthesize",
                timeout_ms: 15000,
            };
            let tts_msg = match tts_err {
                AiError::Timeout { timeout_ms, .. } => tts_timeout_msg(timeout_ms),
                other => unreachable!("unexpected error: {other}"),
            };
            ctrl.handle_internal(InternalMsg::TtsFinished {
                tts_epoch: ctrl.tts_epoch,
                nav_epoch: ctrl.nav_epoch,
                target: kural_core::SpeakTarget::KuralAndMeaning,
                kural_number: ctrl.state.current_kural.kural.number,
                voice_turn_id: None,
                has_saved_audio: false,
                voice_loop_rearm: false,
                ok: false,
                error_msg: Some(tts_msg),
            });
            assert_eq!(
                snap_rx.borrow().playback_status,
                AudioPlaybackStatus::FallbackReady
            );
            let tts_toast = evt_rx.try_recv().expect("TtsFinished ErrorToast");
            match tts_toast {
                UiTransientEvent::ErrorToast {
                    message_ta,
                    message_en,
                } => {
                    assert!(!message_ta.trim().is_empty());
                    assert!(!message_en.trim().is_empty());
                    assert!(message_ta.contains("15000 மி.வி."));
                    assert!(message_en.contains("15000 ms"));
                    assert!(!message_ta.chars().any(|c| c.is_ascii_alphabetic()));
                }
                other => panic!("expected ErrorToast for TtsFinished, got {other:?}"),
            }

            ctrl.cancel_active_tts();
            ctrl.cancel_active_capture();
            ai_worker.shutdown();
            audio.shutdown();
        });
    }

    #[test]
    fn voice_open_kural_128_from_tamil_english_and_live_asr_transcripts_across_all_screens() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let rt = tokio::runtime::Runtime::new().unwrap();

        rt.block_on(async {
            let (mut ctrl, snap_rx, _evt_rx, audio, ai_worker) = spawn_test_controller(&cfg);
            let transcripts = [
                "128",
                "குறள் 128",
                "குரல் 128",
                "நூற்ற இருபத்தெட்டு",
                "நூற்று இருபத்தி எட்டு",
                "ஒன் ஹண்ட்ரட் டவெண்டி எயிட்",
                "ஒன் டுூ வெயிட்",
                "URAL ONE HUNDRED TWENTY EIGHT",
                "one twenty eight",
            ];

            for age in [AgeGroup::Kids, AgeGroup::Youth, AgeGroup::Adult] {
                ctrl.handle_command(BackendCommand::SelectAge(age));
                for lang in [Language::Tamil, Language::English] {
                    ctrl.state.prefs.lang = lang;
                    for utterance in transcripts {
                        ctrl.handle_command(BackendCommand::OpenKural(1));
                        ctrl.state.modal = Some(ModalKind::AiChat {
                            seed_kural: Some(1),
                        });
                        ctrl.route_recognized_voice(
                            utterance.to_string(),
                            lang,
                            None,
                            ctrl.voice_session_id,
                            ctrl.nav_epoch,
                        );
                        let snap = snap_rx.borrow().clone();
                        assert_eq!(
                            snap.current_kural.kural.number, 128,
                            "age={age:?} lang={lang:?} utterance='{utterance}'"
                        );
                        assert!(
                            snap.modal.is_none(),
                            "must close modal instead of opening AI chat for '{utterance}'"
                        );
                        assert_eq!(
                            ctrl.active_content_key
                                .map(|k| (k.kural_number, k.lang, k.target)),
                            Some((128, lang, kural_core::SpeakTarget::KuralAndMeaning)),
                            "must speak Kural+Meaning #128 in {lang:?} for '{utterance}'"
                        );
                    }
                }
            }

            // Bilingual secondary-STT decision logic:
            let ctx = RouterContext {
                screen: AppScreen::Kids,
                modal: None,
                active_kural: 1,
                active_scholar: Scholar::MuVa,
                speech_speed: 1.0,
                muted: false,
            };
            assert!(!should_try_secondary_stt(
                "நூற்ற இருபத்தெட்டு",
                Language::Tamil,
                ctx
            ));
            assert!(!should_try_secondary_stt(
                "திருவள்ளுவர் யார்?",
                Language::Tamil,
                ctx
            ));
            assert!(should_try_secondary_stt("", Language::Tamil, ctx));
            assert!(should_try_secondary_stt("வ எ", Language::Tamil, ctx));
            assert_eq!(
                choose_bilingual_transcript(
                    "வ எ".to_string(),
                    Some("URAL ONE HUNDRED TWENTY EIGHT".to_string()),
                    Language::Tamil,
                    ctx,
                ),
                "URAL ONE HUNDRED TWENTY EIGHT"
            );
            assert_eq!(
                choose_bilingual_transcript(
                    "நட்பு".to_string(),
                    Some("random noise".to_string()),
                    Language::Tamil,
                    ctx,
                ),
                "நட்பு"
            );

            ctrl.cancel_active_tts();
            ctrl.cancel_active_capture();
            ai_worker.shutdown();
            audio.shutdown();
        });
    }

    #[test]
    fn ai_chat_starts_with_clean_last_ai_answer_and_clears_on_close_and_screen_switches() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let rt = tokio::runtime::Runtime::new().unwrap();

        rt.block_on(async {
            let (mut ctrl, _snap_rx, _evt_rx, audio, ai_worker) = spawn_test_controller(&cfg);
            assert!(ctrl.last_ai_answer.is_none());

            let sample_kural = ctrl.corpus.get_kural_full(1).expect("kural 1");
            let make_answer = || GroundedAnswer {
                answer_ta: "அறத்தின் பெருமையை குறள் #1 விளக்குகிறது.".to_string(),
                answer_en: "Kural #1 explains the primacy of virtue.".to_string(),
                cited_kurals: vec![sample_kural.clone()],
                kb_hits: Vec::new(),
                out_of_scope: false,
                latency_ms: 12,
            };

            // Opening AiChat on Kids, Youth, and Adult always starts with last_ai_answer == None.
            for age in [AgeGroup::Kids, AgeGroup::Youth, AgeGroup::Adult] {
                ctrl.handle_command(BackendCommand::SelectAge(age));
                assert!(ctrl.last_ai_answer.is_none());

                // Seed a stale answer before opening AiChat fresh — OpenModal(AiChat) must clear it.
                ctrl.last_ai_answer = Some(make_answer());
                ctrl.handle_command(BackendCommand::OpenModal(ModalKind::AiChat {
                    seed_kural: Some(1),
                }));
                assert!(
                    ctrl.last_ai_answer.is_none(),
                    "opening AiChat fresh on {age:?} must start with last_ai_answer == None"
                );

                // Populate an answer, then verify CloseModal clears last_ai_answer.
                ctrl.last_ai_answer = Some(make_answer());
                ctrl.handle_command(BackendCommand::CloseModal);
                assert!(
                    ctrl.last_ai_answer.is_none(),
                    "closing AiChat on {age:?} must clear last_ai_answer"
                );
            }

            // Switching age screens clears last_ai_answer.
            ctrl.last_ai_answer = Some(make_answer());
            ctrl.handle_command(BackendCommand::SelectAge(AgeGroup::Youth));
            assert!(ctrl.last_ai_answer.is_none());

            // Navigating to Start clears last_ai_answer.
            ctrl.last_ai_answer = Some(make_answer());
            ctrl.handle_command(BackendCommand::Navigate(AppScreen::Start));
            assert!(ctrl.last_ai_answer.is_none());

            ctrl.cancel_active_tts();
            ctrl.cancel_active_capture();
            ai_worker.shutdown();
            audio.shutdown();
        });
    }

    #[test]
    fn voice_open_kural_128_and_1330_across_screens_languages_emits_enriched_toast_and_keeps_modal_none()
     {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let rt = tokio::runtime::Runtime::new().unwrap();

        rt.block_on(async {
            let (mut ctrl, snap_rx, mut evt_rx, audio, ai_worker) = spawn_test_controller(&cfg);
            ctrl.handle_command(BackendCommand::SetAutoSpeakText(false));

            for age in [AgeGroup::Kids, AgeGroup::Youth, AgeGroup::Adult] {
                ctrl.handle_command(BackendCommand::SelectAge(age));
                assert!(snap_rx.borrow().modal.is_none());

                // Bottom mic StartVoiceCommand keeps modal untouched (None) during listening.
                ctrl.handle_command(BackendCommand::StartVoiceCommand);
                assert!(snap_rx.borrow().modal.is_none());
                assert!(ctrl.state.modal.is_none());

                for lang in [Language::Tamil, Language::English] {
                    ctrl.state.prefs.lang = lang;
                    for (num, utterance) in [(128_u16, "குறள் 128"), (1330_u16, "open kural 1330")]
                    {
                        while evt_rx.try_recv().is_ok() {}
                        ctrl.handle_command(BackendCommand::OpenKural(1));
                        while evt_rx.try_recv().is_ok() {}

                        ctrl.route_recognized_voice(
                            utterance.to_string(),
                            lang,
                            None,
                            ctrl.voice_session_id,
                            ctrl.nav_epoch,
                        );

                        let snap = snap_rx.borrow().clone();
                        assert_eq!(
                            snap.current_kural.kural.number, num,
                            "age={age:?} lang={lang:?} utterance='{utterance}'"
                        );
                        assert!(snap.modal.is_none(), "modal must remain None");
                        assert_eq!(
                            ctrl.active_content_key.map(|k| (
                                k.screen,
                                k.kural_number,
                                k.lang,
                                k.target
                            )),
                            Some((
                                AppScreen::from(age),
                                num,
                                lang,
                                kural_core::SpeakTarget::KuralAndMeaning,
                            )),
                            "must force SpeakTarget::KuralAndMeaning in active language {lang:?}"
                        );
                        assert_eq!(snap.playback_status, AudioPlaybackStatus::Loading);

                        let mut saw_enriched_toast = false;
                        while let Ok(evt) = evt_rx.try_recv() {
                            if let UiTransientEvent::VoiceCommandRecognized {
                                toast_ta,
                                toast_en,
                                ..
                            } = evt
                            {
                                assert!(toast_ta.contains(&format!("→ குறள் #{num}")));
                                assert!(toast_en.contains(&format!("→ Opening Kural #{num}")));
                                assert!(
                                    !toast_ta.chars().any(|c| c.is_ascii_alphabetic()),
                                    "toast_ta leaked ASCII Latin: {toast_ta}"
                                );
                                assert!(
                                    !toast_en
                                        .chars()
                                        .any(|c| matches!(c, '\u{0B80}'..='\u{0BFF}')),
                                    "toast_en leaked Tamil: {toast_en}"
                                );
                                saw_enriched_toast = true;
                            }
                        }
                        assert!(
                            saw_enriched_toast,
                            "expected enriched VoiceCommandRecognized toast for #{num}"
                        );
                    }
                }
            }

            // Out-of-range voice OpenKural emits ErrorToast with VOICE_KURAL_RANGE_ERROR
            // and must NOT emit VoiceCommandRecognized.
            while evt_rx.try_recv().is_ok() {}
            ctrl.route_recognized_voice(
                "kural 1500".to_string(),
                Language::English,
                None,
                ctrl.voice_session_id,
                ctrl.nav_epoch,
            );
            let mut saw_range_err = false;
            while let Ok(evt) = evt_rx.try_recv() {
                assert!(
                    !matches!(evt, UiTransientEvent::VoiceCommandRecognized { .. }),
                    "out-of-range OpenKural must not emit VoiceCommandRecognized"
                );
                if let UiTransientEvent::ErrorToast { message_en, .. } = evt
                    && message_en == VOICE_KURAL_RANGE_ERROR.en
                {
                    saw_range_err = true;
                }
            }
            assert!(saw_range_err, "expected VOICE_KURAL_RANGE_ERROR ErrorToast");

            ctrl.cancel_active_tts();
            ctrl.cancel_active_capture();
            ai_worker.shutdown();
            audio.shutdown();
        });
    }

    #[test]
    fn voice_and_text_ai_done_enable_ai_reply_replay_after_tts_finished() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let rt = tokio::runtime::Runtime::new().unwrap();

        rt.block_on(async {
            let (mut ctrl, snap_rx, mut evt_rx, audio, ai_worker) = spawn_test_controller(&cfg);
            ctrl.handle_command(BackendCommand::SelectAge(AgeGroup::Adult));
            ctrl.state.prefs.auto_speak_text = true;
            ctrl.state.auto_speak_text = true;
            while evt_rx.try_recv().is_ok() {}

            let k1 = ctrl.corpus.get_kural_full(1).expect("kural 1");
            let make_answer = || GroundedAnswer {
                answer_ta: "அகர முதல எழுத்தெல்லாம் — குறள் #1 விளக்கம்.".to_string(),
                answer_en: "Kural #1 teaches the foundation of letters and virtue.".to_string(),
                cited_kurals: vec![k1.clone()],
                kb_hits: Vec::new(),
                out_of_scope: false,
                latency_ms: 15,
            };

            // 1. Voice AI question flow: VoiceAiDone + TtsFinished enables turn.has_ai_audio + can_replay_voice_turn.
            let voice_tid = ctrl.next_voice_turn_id;
            ctrl.next_voice_turn_id = ctrl.next_voice_turn_id.saturating_add(1);
            ctrl.state.recent_voice_turns.push(VoiceTurnSummary {
                id: voice_tid,
                user_text: "குறள் 1 பொருள் என்ன?".to_string(),
                ai_text: String::new(),
                lang: Language::Tamil,
                has_user_audio: true,
                has_ai_audio: false,
                cited_kurals: vec![1],
            });
            ctrl.handle_internal(InternalMsg::VoiceAiDone {
                session_id: ctrl.voice_session_id,
                nav_epoch: ctrl.nav_epoch,
                turn_id: Some(voice_tid),
                seed_kural: Some(1),
                lang: Language::Tamil,
                already_streamed_tts: false,
                result: Ok(make_answer()),
            });
            assert!(ctrl.last_ai_answer.is_some());
            assert!(matches!(
                ctrl.state.modal,
                Some(ModalKind::AiChat {
                    seed_kural: Some(1)
                })
            ));

            ctrl.handle_internal(InternalMsg::TtsFinished {
                tts_epoch: ctrl.tts_epoch,
                nav_epoch: ctrl.nav_epoch,
                target: kural_core::SpeakTarget::AiAnswer,
                kural_number: ctrl.state.current_kural.kural.number,
                voice_turn_id: Some(voice_tid),
                has_saved_audio: true,
                voice_loop_rearm: false,
                ok: true,
                error_msg: None,
            });
            let snap_voice = snap_rx.borrow().clone();
            assert!(snap_voice.can_replay_voice_turn);
            let voice_turn = snap_voice
                .recent_voice_turns
                .iter()
                .find(|t| t.id == voice_tid)
                .expect("voice turn present");
            assert!(voice_turn.has_ai_audio);
            assert!(voice_turn.has_user_audio);

            // 2. Text AI question flow: TextAiDone (auto_speak_text=true, not OOS) records VoiceTurnSummary
            //    and TtsFinished sets turn.has_ai_audio == true and can_replay_voice_turn == true.
            ctrl.state.recent_voice_turns.clear();
            ctrl.state.can_replay_voice_turn = false;
            ctrl.ai_epoch = ctrl.ai_epoch.wrapping_add(1);
            let text_epoch = ctrl.ai_epoch;
            ctrl.handle_internal(InternalMsg::TextAiDone {
                ai_epoch: text_epoch,
                query: "Explain Kural 1".to_string(),
                turn_id: None,
                already_streamed_tts: false,
                result: Ok(make_answer()),
            });
            assert_eq!(ctrl.state.recent_voice_turns.len(), 1);
            let text_tid = ctrl.state.recent_voice_turns[0].id;
            assert_eq!(
                ctrl.state.recent_voice_turns[0].user_text,
                "Explain Kural 1"
            );
            assert!(!ctrl.state.recent_voice_turns[0].has_user_audio);
            assert!(!ctrl.state.recent_voice_turns[0].has_ai_audio);
            assert_eq!(ctrl.state.recent_voice_turns[0].cited_kurals, vec![1]);

            ctrl.handle_internal(InternalMsg::TtsFinished {
                tts_epoch: ctrl.tts_epoch,
                nav_epoch: ctrl.nav_epoch,
                target: kural_core::SpeakTarget::AiAnswer,
                kural_number: ctrl.state.current_kural.kural.number,
                voice_turn_id: Some(text_tid),
                has_saved_audio: true,
                voice_loop_rearm: false,
                ok: true,
                error_msg: None,
            });
            let snap_text = snap_rx.borrow().clone();
            assert!(snap_text.can_replay_voice_turn);
            let text_turn = snap_text
                .recent_voice_turns
                .iter()
                .find(|t| t.id == text_tid)
                .expect("text turn present");
            assert!(!text_turn.has_user_audio);
            assert!(text_turn.has_ai_audio);

            ctrl.cancel_active_tts();
            ctrl.cancel_active_capture();
            ai_worker.shutdown();
            audio.shutdown();
        });
    }

    #[test]
    fn qa_pipeline_streams_local_llm_with_db_grounding_and_active_kural_isolation() {
        let tmp = TempDir::new().expect("tempdir");
        let mock_llm = spawn_mock_llm_sse_server(
            "அன்பே வாழ்க்கையின் உயிர். எல்லோருக்கும் உதவுவோம்.",
            "Kindness shines brighter than gold. Speak truth always.",
        );
        let mut cfg = test_config(&tmp);
        cfg.ai.llm_endpoint = mock_llm.endpoint.clone();
        let handle = BackendHandle::start(cfg).expect("BackendHandle::start");
        let mut events = handle.subscribe_events();
        let rt = tokio::runtime::Runtime::new().unwrap();

        // 1. Open screen Kural #391, then ask about Kural #50 -> must ground #50 (not #391).
        handle.dispatch(BackendCommand::SetLanguage(Language::English));
        handle.dispatch(BackendCommand::SelectAge(AgeGroup::Kids));
        handle.dispatch(BackendCommand::OpenKural(391));
        handle.dispatch(BackendCommand::AskAiQuestion {
            query: "Explain Kural 50".to_string(),
            seed_kural: Some(391),
        });

        let evt = rt
            .block_on(recv_until(&mut events, |e| {
                matches!(e, UiTransientEvent::AiAnswerReady(_))
            }))
            .expect("expected AiAnswerReady from streamed local LLM");
        let UiTransientEvent::AiAnswerReady(ans) = evt else {
            unreachable!();
        };
        assert_eq!(
            ans.answer_en,
            "Kindness shines brighter than gold. Speak truth always."
        );
        assert!(ans.answer_ta.is_empty());
        assert_eq!(
            ans.cited_kurals
                .iter()
                .map(|k| k.kural.number)
                .collect::<Vec<_>>(),
            vec![50],
            "explicit Kural 50 query must ground #50 even when #391 is active"
        );
        assert!(!ans.out_of_scope);
        {
            let reqs = mock_llm.captured_requests.lock().unwrap();
            let last_req = reqs.last().expect("captured request 1");
            assert!(
                last_req.contains("Verified Kural #50"),
                "system prompt must inject verified Kural #50: {last_req}"
            );
            assert!(
                !last_req.contains("#391"),
                "stale on-screen Kural #391 must not leak into prompt: {last_req}"
            );
        }

        // 2. Explicit deictic Tamil reference ("இந்தக் குறள் விளக்கம்") retains active #391.
        handle.dispatch(BackendCommand::SetLanguage(Language::Tamil));
        handle.dispatch(BackendCommand::AskAiQuestion {
            query: "இந்தக் குறள் விளக்கம்".to_string(),
            seed_kural: Some(391),
        });
        let deictic_evt = rt
            .block_on(recv_until(&mut events, |e| {
                matches!(e, UiTransientEvent::AiAnswerReady(_))
            }))
            .expect("expected Tamil deictic AiAnswerReady");
        let UiTransientEvent::AiAnswerReady(deictic_ans) = deictic_evt else {
            unreachable!();
        };
        assert_eq!(
            deictic_ans
                .cited_kurals
                .iter()
                .map(|k| k.kural.number)
                .collect::<Vec<_>>(),
            vec![391]
        );

        // 3. Topic question in Tamil while #391 is open grounds from DB without leaking #391.
        handle.dispatch(BackendCommand::AskAiQuestion {
            query: "அன்பு பற்றி சொல்லுங்கள்".to_string(),
            seed_kural: Some(391),
        });
        let ta_evt = rt
            .block_on(recv_until(&mut events, |e| {
                matches!(e, UiTransientEvent::AiAnswerReady(_))
            }))
            .expect("expected Tamil topic AiAnswerReady");
        let UiTransientEvent::AiAnswerReady(ta_ans) = ta_evt else {
            unreachable!();
        };
        assert_eq!(ta_ans.answer_ta, "அன்பே வாழ்க்கையின் உயிர். எல்லோருக்கும் உதவுவோம்.");
        assert!(
            !ta_ans.cited_kurals.is_empty()
                && !ta_ans.cited_kurals.iter().any(|k| k.kural.number == 391),
            "topic query must ground topic Kurals instead of leaking stale #391: {:?}",
            ta_ans
                .cited_kurals
                .iter()
                .map(|k| k.kural.number)
                .collect::<Vec<_>>()
        );

        handle.shutdown();
    }

    #[test]
    fn qa_pipeline_falls_back_to_verified_db_on_kural_hit_and_emits_toast_when_unmatched_offline() {
        let tmp = TempDir::new().expect("tempdir");
        let closed_listener =
            std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let closed_port = closed_listener.local_addr().unwrap().port();
        drop(closed_listener);

        let mut cfg = test_config(&tmp);
        cfg.ai.llm_endpoint = format!("http://127.0.0.1:{closed_port}/v1/chat/completions");
        let handle = BackendHandle::start(cfg).expect("BackendHandle::start");
        let mut events = handle.subscribe_events();
        let rt = tokio::runtime::Runtime::new().unwrap();

        // 1. Offline + verified DB hit -> returns verified DB couplet & meaning + notice.
        handle.dispatch(BackendCommand::SetLanguage(Language::English));
        handle.dispatch(BackendCommand::SelectAge(AgeGroup::Adult));
        handle.dispatch(BackendCommand::AskAiQuestion {
            query: "What does Kural 1 mean?".to_string(),
            seed_kural: Some(391),
        });

        let ans_evt = rt
            .block_on(recv_until(&mut events, |e| {
                matches!(e, UiTransientEvent::AiAnswerReady(_))
            }))
            .expect("expected verified DB fallback AiAnswerReady for Kural 1 when LLM is offline");
        let UiTransientEvent::AiAnswerReady(ans) = ans_evt else {
            unreachable!();
        };
        assert_eq!(
            ans.cited_kurals
                .iter()
                .map(|k| k.kural.number)
                .collect::<Vec<_>>(),
            vec![1]
        );
        assert!(ans.answer_en.contains("Kural #1"));
        assert!(ans.answer_ta.contains("#1"));

        // 2. Offline + no DB match -> emits specific bilingual ErrorToast without fabricating answer.
        while events.try_recv().is_ok() {}
        handle.dispatch(BackendCommand::AskAiQuestion {
            query: "qzxxpq nonexistent topic".to_string(),
            seed_kural: Some(391),
        });

        let err_evt = rt
            .block_on(recv_until(&mut events, |e| {
                matches!(e, UiTransientEvent::ErrorToast { .. })
            }))
            .expect("expected bilingual offline ErrorToast");
        let UiTransientEvent::ErrorToast {
            message_ta,
            message_en,
        } = err_evt
        else {
            unreachable!();
        };
        assert!(!message_ta.trim().is_empty());
        assert!(
            message_en.contains("No matching Kural found")
                && (message_en.contains("connect_unreachable")
                    || message_en.contains("connect_refused")
                    || message_en.contains("unreachable")),
            "unexpected offline error toast: {message_en}"
        );

        let mut saw_fabricated_answer = false;
        while let Ok(ev) = events.try_recv() {
            if matches!(ev, UiTransientEvent::AiAnswerReady(_)) {
                saw_fabricated_answer = true;
            }
        }
        assert!(
            !saw_fabricated_answer,
            "unmatched offline query must never fabricate AiAnswerReady"
        );

        handle.shutdown();
    }

    #[test]
    fn voice_age_probe_pcm_routes_all_three_age_tiers_through_real_classifier() {
        let clf = AgeClassifier::new(kural_core::AgeAiConfig::default());
        for expected in [AgeGroup::Kids, AgeGroup::Youth, AgeGroup::Adult] {
            let pcm = synthesize_voice_age_probe_pcm(expected);
            let voiced_ms = ((pcm.len() * 1000) / 16_000) as u32;
            let rms = (pcm.iter().map(|&s| s * s).sum::<f32>() / pcm.len() as f32).sqrt();
            let cap = CapturedAudio {
                speech_only_16k: pcm.clone(),
                samples_16k: pcm,
                pre_roll_noise_16k: vec![0.0; 3200],
                voiced_ms,
                snr_db: 28.0,
                clipping_ratio: 0.0,
                rms_level: rms,
            };
            match clf.classify(&cap) {
                AgeOutcome::Detected(det) => {
                    assert_eq!(det.age, expected, "unexpected age classification: {det:?}");
                }
                AgeOutcome::Retry(reason) => {
                    panic!("unexpected retry for {expected:?}: {reason:?}")
                }
            }
        }
    }

    #[tokio::test]
    async fn ptt_respects_input_way_1_ownership_and_short_tap_discards_silently() {
        let dir = TempDir::new().unwrap();
        let cfg = test_config(&dir);
        let (mut ctrl, _snap_rx, mut events, audio, ai) = spawn_test_controller(&cfg);

        // Input Way #1 starts a voice command on Kids screen; PTT press/release must not disturb it.
        ctrl.handle_command(BackendCommand::SelectAge(AgeGroup::Kids));
        ctrl.handle_command(BackendCommand::StartVoiceCommand);
        assert_eq!(ctrl.active_voice_owner, Some(VoiceCaptureOwner::UiButton));
        assert!(ctrl.mic_busy_for_ptt.load(Ordering::Acquire));

        let session_before = ctrl.voice_session_id;
        ctrl.handle_ptt_start();
        assert_eq!(ctrl.active_voice_owner, Some(VoiceCaptureOwner::UiButton));
        assert_eq!(ctrl.voice_session_id, session_before);

        ctrl.handle_ptt_finish(true, 100);
        assert_eq!(ctrl.active_voice_owner, Some(VoiceCaptureOwner::UiButton));
        assert!(ctrl.active_voice_task.is_some());

        ctrl.cancel_active_capture();
        assert_eq!(ctrl.active_voice_owner, None);
        assert!(!ctrl.mic_busy_for_ptt.load(Ordering::Acquire));

        // Now PTT owns the mic: short tap discard cancels cleanly with zero error toast.
        while events.try_recv().is_ok() {}
        ctrl.handle_ptt_start();
        assert_eq!(ctrl.active_voice_owner, Some(VoiceCaptureOwner::GpioPtt));
        assert!(ctrl.mic_busy_for_ptt.load(Ordering::Acquire));

        ctrl.handle_ptt_finish(true, 120);
        assert_eq!(ctrl.active_voice_owner, None);
        assert!(!ctrl.mic_busy_for_ptt.load(Ordering::Acquire));
        while let Ok(ev) = events.try_recv() {
            assert!(
                !matches!(ev, UiTransientEvent::ErrorToast { .. }),
                "short tap discard must be silent, got {ev:?}"
            );
        }

        // Immediate PTT start -> finish(false) without yielding must preserve FIFO order and
        // never leave mic_busy_for_ptt wedged when headless audio fails with DeviceUnavailable.
        ctrl.handle_ptt_start();
        assert_eq!(ctrl.active_voice_owner, Some(VoiceCaptureOwner::GpioPtt));
        assert!(ctrl.mic_busy_for_ptt.load(Ordering::Acquire));
        ctrl.handle_ptt_finish(false, 450);
        tokio::time::timeout(Duration::from_secs(2), async {
            while let Some(msg) = ctrl.internal_rx.recv().await {
                ctrl.handle_internal(msg);
                if ctrl.active_voice_owner.is_none() {
                    break;
                }
            }
        })
        .await
        .expect("audio actor should complete queued capture promptly");
        assert_eq!(ctrl.active_voice_owner, None);
        assert!(!ctrl.mic_busy_for_ptt.load(Ordering::Acquire));

        audio.shutdown();
        ai.shutdown();
    }

    #[test]
    fn low_confidence_age_holds_start_for_confirmation_and_session_lock_persists_until_home() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let rt = tokio::runtime::Runtime::new().unwrap();

        rt.block_on(async {
            let (mut ctrl, snap_rx, mut evt_rx, audio, ai_worker) = spawn_test_controller(&cfg);
            ctrl.handle_command(BackendCommand::SetAutoSpeakText(false));

            // 1. Low-confidence detection without explicit keyword must stay on Start and emit toast.
            let uncertain = AgeOutcome::Detected(AgeDetection {
                age: AgeGroup::Youth,
                confidence: 0.56,
                low_confidence: true,
                f0_hz: 162.0,
                formant_dispersion_hz: 1120.0,
                vtl_cm: 15.1,
                latency_ms: 14,
            });
            ctrl.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                session_id: ctrl.voice_session_id,
                nav_epoch: ctrl.nav_epoch,
                lang: Language::English,
                detected_language: None,
                auto_triggered: false,
                age_timed_out: false,
                outcome: uncertain,
                transcript: Some("vanakkam".to_string()),
                caps: None,
            });
            assert_eq!(ctrl.state.screen, AppScreen::Start);
            assert_eq!(snap_rx.borrow().screen, AppScreen::Start);
            assert_eq!(ctrl.session_locked_age, None);
            let mut saw_uncertain_toast = false;
            let mut saw_age_result = false;
            while let Ok(ev) = evt_rx.try_recv() {
                match ev {
                    UiTransientEvent::InfoToast { message_en, .. }
                        if message_en.contains("uncertain") =>
                    {
                        saw_uncertain_toast = true;
                    }
                    UiTransientEvent::AgeResult(AgeOutcome::Detected(d)) if d.low_confidence => {
                        saw_age_result = true;
                    }
                    _ => {}
                }
            }
            assert!(
                saw_uncertain_toast && saw_age_result,
                "expected non-blocking confirmation toast and highlighted AgeResult"
            );

            // 2. Confident Adult detection locks session_locked_age = Adult.
            ctrl.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                session_id: ctrl.voice_session_id,
                nav_epoch: ctrl.nav_epoch,
                lang: Language::English,
                detected_language: None,
                auto_triggered: false,
                age_timed_out: false,
                outcome: make_detected_outcome(AgeGroup::Adult),
                transcript: Some("hello".to_string()),
                caps: None,
            });
            assert_eq!(ctrl.state.screen, AppScreen::Adult);
            assert_eq!(ctrl.session_locked_age, Some(AgeGroup::Adult));

            // 3. Even if session_locked_age is set, noisy Youth prediction cannot flip it without Navigate(Start).
            ctrl.state.screen = AppScreen::Start;
            ctrl.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                session_id: ctrl.voice_session_id,
                nav_epoch: ctrl.nav_epoch,
                lang: Language::English,
                detected_language: None,
                auto_triggered: false,
                age_timed_out: false,
                outcome: make_detected_outcome(AgeGroup::Youth),
                transcript: Some("vanakkam".to_string()),
                caps: None,
            });
            assert_eq!(ctrl.state.screen, AppScreen::Adult);

            // 4. Returning Home clears the session lock so a new speaker can be routed cleanly.
            ctrl.handle_command(BackendCommand::Navigate(AppScreen::Start));
            assert_eq!(ctrl.session_locked_age, None);
            ctrl.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                session_id: ctrl.voice_session_id,
                nav_epoch: ctrl.nav_epoch,
                lang: Language::English,
                detected_language: None,
                auto_triggered: false,
                age_timed_out: false,
                outcome: make_detected_outcome(AgeGroup::Kids),
                transcript: Some("vanakkam".to_string()),
                caps: None,
            });
            assert_eq!(ctrl.state.screen, AppScreen::Kids);
            assert_eq!(ctrl.session_locked_age, Some(AgeGroup::Kids));

            ctrl.cancel_active_tts();
            ctrl.cancel_active_capture();
            ai_worker.shutdown();
            audio.shutdown();
        });
    }

    #[test]
    fn manual_age_card_choice_locks_session_until_home_and_beats_later_voice_detections() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let rt = tokio::runtime::Runtime::new().unwrap();

        rt.block_on(async {
            let (mut ctrl, _snap_rx, _evt_rx, audio, ai_worker) = spawn_test_controller(&cfg);
            ctrl.handle_command(BackendCommand::SetAutoSpeakText(false));
            assert_eq!(ctrl.session_locked_age, None);

            // 1. Tapping a manual age card (the 1-tap confirmation for low-confidence voice)
            //    opens that tier and locks it for the session.
            ctrl.handle_command(BackendCommand::SelectAge(AgeGroup::Youth));
            assert_eq!(ctrl.state.screen, AppScreen::Youth);
            assert_eq!(ctrl.session_locked_age, Some(AgeGroup::Youth));

            // 2. Switching tiers from the header is also a manual choice and re-locks.
            ctrl.handle_command(BackendCommand::SelectAge(AgeGroup::Adult));
            assert_eq!(ctrl.state.screen, AppScreen::Adult);
            assert_eq!(ctrl.session_locked_age, Some(AgeGroup::Adult));

            // 3. A later confident (but different) voice detection cannot override the manual lock.
            ctrl.state.screen = AppScreen::Start;
            ctrl.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                session_id: ctrl.voice_session_id,
                nav_epoch: ctrl.nav_epoch,
                lang: Language::English,
                detected_language: None,
                auto_triggered: false,
                age_timed_out: false,
                outcome: make_detected_outcome(AgeGroup::Kids),
                transcript: Some("vanakkam".to_string()),
                caps: None,
            });
            assert_eq!(ctrl.state.screen, AppScreen::Adult);
            assert_eq!(ctrl.session_locked_age, Some(AgeGroup::Adult));

            // 4. Explicit Home/Reset releases the lock so a new speaker is re-detected cleanly.
            ctrl.handle_command(BackendCommand::Navigate(AppScreen::Start));
            assert_eq!(ctrl.session_locked_age, None);
            ctrl.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                session_id: ctrl.voice_session_id,
                nav_epoch: ctrl.nav_epoch,
                lang: Language::English,
                detected_language: None,
                auto_triggered: false,
                age_timed_out: false,
                outcome: make_detected_outcome(AgeGroup::Kids),
                transcript: Some("vanakkam".to_string()),
                caps: None,
            });
            assert_eq!(ctrl.state.screen, AppScreen::Kids);
            assert_eq!(ctrl.session_locked_age, Some(AgeGroup::Kids));

            ctrl.cancel_active_tts();
            ctrl.cancel_active_capture();
            ai_worker.shutdown();
            audio.shutdown();
        });
    }

    #[test]
    fn qa_pipeline_kids_inbam_redirects_via_stage1_guardrail_with_zero_llm_call() {
        let tmp = TempDir::new().expect("tempdir");
        let trace_path = tmp.path().join("traces/rag_traces.jsonl");
        let mock_llm = spawn_mock_llm_sse_server(
            "இந்தப் பதில் வரக் கூடாது.",
            "This LLM answer must never be requested.",
        );
        let mut cfg = test_config(&tmp);
        cfg.ai.llm_endpoint = mock_llm.endpoint.clone();
        cfg.telemetry.trace_enabled = true;
        cfg.telemetry.trace_file = Some(trace_path.clone());
        let handle = BackendHandle::start(cfg).expect("BackendHandle::start");
        let mut events = handle.subscribe_events();
        let rt = tokio::runtime::Runtime::new().unwrap();

        handle.dispatch(BackendCommand::SetLanguage(Language::English));
        handle.dispatch(BackendCommand::SelectAge(AgeGroup::Kids));
        handle.dispatch(BackendCommand::AskAiQuestion {
            query: "Explain Kural 1101 about romance".to_string(),
            seed_kural: None,
        });

        let evt = rt
            .block_on(recv_until(&mut events, |e| {
                matches!(e, UiTransientEvent::AiAnswerReady(_))
            }))
            .expect("expected warm Kids Inbam redirect AiAnswerReady");
        let UiTransientEvent::AiAnswerReady(ans) = evt else {
            unreachable!();
        };
        assert_eq!(ans.answer_en, kural_ai::KIDS_INBAM_REDIRECT_EN);
        assert_eq!(ans.answer_ta, kural_ai::KIDS_INBAM_REDIRECT_TA);
        assert!(ans.cited_kurals.is_empty());
        assert!(
            mock_llm.captured_requests.lock().unwrap().is_empty(),
            "Kids Inbam redirect must short-circuit with zero LLM calls"
        );

        handle.shutdown();

        let content = std::fs::read_to_string(&trace_path).expect("rag_traces.jsonl written");
        let parsed = content
            .lines()
            .filter_map(|l| kural_ai::parse_trace_span_json(l).ok())
            .find(|s| s.route == "guardrail_redirect")
            .expect("guardrail_redirect trace span present");
        assert_eq!(parsed.route, "guardrail_redirect");
        assert_eq!(parsed.guardrail_stage.as_deref(), Some("input"));
        assert_eq!(
            parsed.guardrail_decision.as_deref(),
            Some("redirect_kids_inbam")
        );
        assert_eq!(parsed.parsed_kural_id, Some(1101));
        assert!(!parsed.db_hit);
    }

    #[test]
    fn qa_pipeline_records_v120_telemetry_and_scrubs_stt_text() {
        let tmp = TempDir::new().expect("tempdir");
        let trace_path = tmp.path().join("traces/rag_traces.jsonl");
        let mock_llm = spawn_mock_llm_sse_server(
            "அகர முதல எழுத்தெல்லாம்\nஆதி பகவன் முதற்றே உலகு\nஎழுத்துக்கள் அகரத்தில் தொடங்குவது போல உலகம் இறைவனில் தொடங்குகிறது.",
            "Every letter starts with A; the world begins with the Eternal.",
        );
        let mut cfg = test_config(&tmp);
        cfg.ai.llm_endpoint = mock_llm.endpoint.clone();
        cfg.telemetry.trace_enabled = true;
        cfg.telemetry.trace_file = Some(trace_path.clone());
        cfg.telemetry.scrub_pii = true;

        let rt = tokio::runtime::Runtime::new().unwrap();
        let (trace_handle, parsed) = rt.block_on(async {
            let (mut ctrl, _snap_rx, _evt_rx, audio, ai_worker) = spawn_test_controller(&cfg);
            ctrl.handle_command(BackendCommand::SetAutoSpeakText(false));
            ctrl.handle_command(BackendCommand::SetLanguage(Language::Tamil));
            ctrl.handle_command(BackendCommand::SelectAge(AgeGroup::Adult));

            // Simulate a voice turn with PII inside STT transcript.
            ctrl.voice_session_id = 1;
            ctrl.nav_epoch = 1;
            ctrl.push_voice_turn_and_run_ai(
                "குறள் 1 விளக்கம் test.voice@example.com".to_string(),
                None,
                Language::Tamil,
                None,
                1,
                1,
            );
            loop {
                let msg = ctrl.internal_rx.recv().await.expect("VoiceAiDone");
                if matches!(msg, InternalMsg::VoiceAiDone { .. }) {
                    break;
                }
                ctrl.handle_internal(msg);
            }

            ctrl.cancel_active_tts();
            ctrl.cancel_active_capture();
            ctrl.trace_sink.shutdown();
            ai_worker.shutdown();
            audio.shutdown();
            let raw = std::fs::read_to_string(&trace_path).expect("rag_traces.jsonl written");
            let span = kural_ai::parse_trace_span_json(raw.lines().last().expect("trace line"))
                .expect("valid trace jsonl");
            (raw, span)
        });

        assert!(parsed.db_hit);
        assert_eq!(parsed.parsed_kural_id, Some(1));
        assert_eq!(parsed.cited_kurals, vec![1]);
        assert!(parsed.sentence_governor_stats.is_some());
        assert_eq!(parsed.guardrail_stage.as_deref(), Some("output"));
        assert!(!trace_handle.contains("test.voice@example.com"));
        assert!(
            parsed
                .stt_text
                .as_deref()
                .is_some_and(|s| s.contains("[REDACTED_EMAIL]"))
        );
    }

    #[test]
    fn start_voice_auto_route_switches_language_even_on_retry_and_low_confidence_and_fuzzy_age() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let rt = tokio::runtime::Runtime::new().unwrap();

        rt.block_on(async {
            let (mut ctrl, snap_rx, _evt_rx, audio, ai_worker) = spawn_test_controller(&cfg);
            ctrl.handle_command(BackendCommand::SetAutoSpeakText(false));

            let cases = [
                (
                    Language::Tamil,
                    Language::English,
                    DetectedSpokenLanguage {
                        language: Language::English,
                        source: LanguageDetectSource::ScriptDominance,
                        confidence: 0.90,
                    },
                    AgeOutcome::Retry(RetryReason::TooShort),
                    "Hello there",
                ),
                (
                    Language::English,
                    Language::Tamil,
                    DetectedSpokenLanguage {
                        language: Language::Tamil,
                        source: LanguageDetectSource::LexicalPhonetic,
                        confidence: 0.85,
                    },
                    AgeOutcome::Retry(RetryReason::TooQuiet),
                    "vanakkam sollungal",
                ),
                (
                    Language::Tamil,
                    Language::English,
                    DetectedSpokenLanguage {
                        language: Language::English,
                        source: LanguageDetectSource::BilingualSttCompare,
                        confidence: 0.82,
                    },
                    AgeOutcome::Detected(AgeDetection {
                        age: AgeGroup::Youth,
                        confidence: 0.55,
                        low_confidence: true,
                        f0_hz: 170.0,
                        formant_dispersion_hz: 1050.0,
                        vtl_cm: 15.0,
                        latency_ms: 10,
                    }),
                    "I want to read",
                ),
            ];

            for (start_lang, expected_lang, det, outcome, transcript) in cases {
                ctrl.handle_command(BackendCommand::SetLanguage(start_lang));
                ctrl.handle_command(BackendCommand::Navigate(AppScreen::Start));
                assert_eq!(ctrl.state.prefs.lang, start_lang);

                ctrl.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                    session_id: ctrl.voice_session_id,
                    nav_epoch: ctrl.nav_epoch,
                    lang: expected_lang,
                    detected_language: Some(det),
                    auto_triggered: false,
                    age_timed_out: false,
                    outcome,
                    transcript: Some(transcript.to_string()),
                    caps: None,
                });

                assert_eq!(
                    ctrl.state.screen,
                    AppScreen::Start,
                    "Retry/low-confidence must stay on Start"
                );
                assert_eq!(
                    ctrl.state.prefs.lang, expected_lang,
                    "confident non-fallback language must still switch on Retry/low_confidence"
                );
                assert_eq!(snap_rx.borrow().prefs.lang, expected_lang);
            }

            // BilingualSttCompare below 0.80 must NOT switch on Retry.
            ctrl.handle_command(BackendCommand::SetLanguage(Language::Tamil));
            ctrl.handle_command(BackendCommand::Navigate(AppScreen::Start));
            ctrl.handle_start_voice_auto_route_done(StartVoiceAutoRouteData {
                session_id: ctrl.voice_session_id,
                nav_epoch: ctrl.nav_epoch,
                lang: Language::English,
                detected_language: Some(DetectedSpokenLanguage {
                    language: Language::English,
                    source: LanguageDetectSource::BilingualSttCompare,
                    confidence: 0.75,
                }),
                auto_triggered: false,
                age_timed_out: false,
                outcome: AgeOutcome::Retry(RetryReason::TooShort),
                transcript: Some("maybe".to_string()),
                caps: None,
            });
            assert_eq!(ctrl.state.prefs.lang, Language::Tamil);

            // Fuzzy ASR age keywords route even on Retry.
            for (phrase, expected_age) in [
                ("ts mood", AgeGroup::Kids),
                ("uth mood", AgeGroup::Youth),
                ("adalt", AgeGroup::Adult),
            ] {
                assert_eq!(
                    resolve_session_gated_age_route(
                        &AgeOutcome::Retry(RetryReason::TooShort),
                        Some(phrase),
                        None,
                    ),
                    Some(expected_age),
                    "phrase={phrase}"
                );
            }

            ctrl.cancel_active_tts();
            ctrl.cancel_active_capture();
            ai_worker.shutdown();
            audio.shutdown();
        });
    }

    #[test]
    fn consecutive_voice_and_text_ai_turns_sync_current_kural_and_modal_seed() {
        let tmp = TempDir::new().expect("tempdir");
        let mock_llm = spawn_mock_llm_sse_server(
            "திருக்குறள் அறத்தைக் கற்பிக்கிறது.",
            "Thirukkural teaches clear ethics for daily life.",
        );
        let mut cfg = test_config(&tmp);
        cfg.ai.llm_endpoint = mock_llm.endpoint.clone();
        let rt = tokio::runtime::Runtime::new().unwrap();

        rt.block_on(async {
            let (mut ctrl, snap_rx, _evt_rx, audio, ai_worker) = spawn_test_controller(&cfg);
            ctrl.handle_command(BackendCommand::SetAutoSpeakText(false));
            ctrl.handle_command(BackendCommand::SetLanguage(Language::English));
            ctrl.handle_command(BackendCommand::SelectAge(AgeGroup::Youth));
            assert_ne!(ctrl.state.current_kural.kural.number, 50);

            // Turn 1: Voice AI cites Kural #50
            ctrl.push_voice_turn_and_run_ai(
                "Explain Kural 50".to_string(),
                Some(50),
                Language::English,
                None,
                ctrl.voice_session_id,
                ctrl.nav_epoch,
            );
            loop {
                let msg = ctrl.internal_rx.recv().await.expect("VoiceAiDone 1");
                let is_done = matches!(msg, InternalMsg::VoiceAiDone { .. });
                ctrl.handle_internal(msg);
                if is_done {
                    break;
                }
            }
            assert_eq!(ctrl.state.current_kural.kural.number, 50);
            assert_eq!(
                ctrl.state.modal,
                Some(ModalKind::AiChat {
                    seed_kural: Some(50)
                })
            );

            // Turn 2: Text AskAiQuestion updates recent_voice_turns IMMEDIATELY before TextAiDone
            ctrl.run_text_ai_question("Explain Kural 135".to_string(), Some(135));
            let mid_snap = snap_rx.borrow().clone();
            assert_eq!(
                mid_snap
                    .recent_voice_turns
                    .last()
                    .map(|t| t.user_text.as_str()),
                Some("Explain Kural 135"),
                "latest_turn must reflect current text query immediately, never stale voice query"
            );
            loop {
                let msg = ctrl.internal_rx.recv().await.expect("TextAiDone 2");
                let is_done = matches!(msg, InternalMsg::TextAiDone { .. });
                ctrl.handle_internal(msg);
                if is_done {
                    break;
                }
            }
            assert_eq!(ctrl.state.current_kural.kural.number, 135);
            assert_eq!(
                ctrl.state.modal,
                Some(ModalKind::AiChat {
                    seed_kural: Some(135)
                })
            );

            // Turn 3: Voice AI cites Kural #42
            ctrl.push_voice_turn_and_run_ai(
                "Explain Kural 42".to_string(),
                Some(42),
                Language::English,
                None,
                ctrl.voice_session_id,
                ctrl.nav_epoch,
            );
            loop {
                let msg = ctrl.internal_rx.recv().await.expect("VoiceAiDone 3");
                let is_done = matches!(msg, InternalMsg::VoiceAiDone { .. });
                ctrl.handle_internal(msg);
                if is_done {
                    break;
                }
            }
            assert_eq!(ctrl.state.current_kural.kural.number, 42);
            assert_eq!(
                ctrl.state.modal,
                Some(ModalKind::AiChat {
                    seed_kural: Some(42)
                })
            );

            // Kids pool safety: sync_screen_and_modal_to_cited must ignore > 1080 on Kids.
            ctrl.handle_command(BackendCommand::SelectAge(AgeGroup::Kids));
            ctrl.handle_command(BackendCommand::OpenKural(1));
            ctrl.sync_screen_and_modal_to_cited(&[1101]);
            assert_eq!(ctrl.state.current_kural.kural.number, 1);

            ctrl.cancel_active_ai();
            ctrl.cancel_active_tts();
            ctrl.cancel_active_capture();
            ai_worker.shutdown();
            audio.shutdown();
        });
    }

    #[test]
    fn kids_text_search_filters_inbam_and_love_falls_back_to_adhikaram_8() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let handle = BackendHandle::start(cfg).expect("BackendHandle::start");
        let mut events = handle.subscribe_events();
        let rt = tokio::runtime::Runtime::new().unwrap();

        handle.dispatch(BackendCommand::SelectAge(AgeGroup::Kids));
        std::thread::sleep(Duration::from_millis(50));

        for query in ["love", "affection", "அன்பு"] {
            while events.try_recv().is_ok() {}
            handle.dispatch(BackendCommand::SubmitTextSearch {
                query: query.to_string(),
                division_id: None,
            });
            let evt = rt
                .block_on(recv_until(&mut events, |e| {
                    matches!(e, UiTransientEvent::SearchResultsReady(_))
                }))
                .expect("expected SearchResultsReady on Kids");
            let UiTransientEvent::SearchResultsReady(outcome) = evt else {
                unreachable!();
            };
            assert!(
                !outcome.hits.is_empty(),
                "Kids search for {query:?} must not return 0 hits"
            );
            assert!(
                outcome
                    .hits
                    .iter()
                    .all(|h| h.kural.division_id != 3 && h.kural.number <= 1080),
                "Kids search for {query:?} leaked Inbam Kural (> 1080): {:?}",
                outcome
                    .hits
                    .iter()
                    .map(|h| (h.kural.number, h.kural.division_id))
                    .collect::<Vec<_>>()
            );
        }

        // Division 3 explicit filter on Kids must return zero Inbam Kurals.
        while events.try_recv().is_ok() {}
        handle.dispatch(BackendCommand::SubmitTextSearch {
            query: "love".to_string(),
            division_id: Some(3),
        });
        let evt3 = rt
            .block_on(recv_until(&mut events, |e| {
                matches!(e, UiTransientEvent::SearchResultsReady(_))
            }))
            .expect("expected SearchResultsReady for div 3");
        let UiTransientEvent::SearchResultsReady(outcome3) = evt3 else {
            unreachable!();
        };
        assert!(outcome3.hits.is_empty());

        handle.shutdown();
    }

    #[test]
    fn instant_modal_open_ai_turn_stage_transitions_and_modal_mic_kural_135() {
        let tmp = TempDir::new().expect("tempdir");
        let mock_llm = spawn_mock_llm_sse_server(
            "பிறன்மனை நோக்காத பேராண்மை சான்றோர்க்கு அறன்.",
            "Not coveting another's spouse is true moral strength (Kural #135).",
        );
        let mut cfg = test_config(&tmp);
        cfg.ai.llm_endpoint = mock_llm.endpoint.clone();
        let rt = tokio::runtime::Runtime::new().unwrap();

        rt.block_on(async {
            let (mut ctrl, snap_rx, _evt_rx, audio, ai_worker) = spawn_test_controller(&cfg);
            ctrl.handle_command(BackendCommand::SetAutoSpeakText(false));
            ctrl.handle_command(BackendCommand::SelectAge(AgeGroup::Youth));
            ctrl.handle_command(BackendCommand::OpenKural(1));
            assert!(ctrl.state.modal.is_none());

            // 1. StartModalVoiceCommand keeps ModalKind::AiChat open with Listening stage.
            ctrl.handle_command(BackendCommand::StartModalVoiceCommand);
            let snap_listen = snap_rx.borrow().clone();
            assert!(matches!(snap_listen.modal, Some(ModalKind::AiChat { .. })));
            assert_eq!(snap_listen.ai_stage, AiTurnStage::Listening);

            // VoiceStageUpdated -> Transcribing
            ctrl.handle_internal(InternalMsg::VoiceStageUpdated {
                session_id: ctrl.voice_session_id,
                nav_epoch: ctrl.nav_epoch,
                stage: AiTurnStage::Transcribing,
            });
            assert_eq!(snap_rx.borrow().ai_stage, AiTurnStage::Transcribing);
            ctrl.cancel_active_capture();

            // 2. Modal mic transcripts ("Kural 135", "Cura 135", "குறள் 135", "135") keep modal open
            //    and ground exact Kural #135 without ever picking a random Kural.
            for utterance in ["Kural 135", "Cura 135", "குறள் 135", "135"] {
                ctrl.handle_command(BackendCommand::OpenKural(1));
                ctrl.state.modal = Some(ModalKind::AiChat {
                    seed_kural: Some(1),
                });
                let started = Instant::now();
                ctrl.route_recognized_voice_with_origin(
                    utterance.to_string(),
                    Language::English,
                    None,
                    ctrl.voice_session_id,
                    ctrl.nav_epoch,
                    VoiceOrigin::AiChatModal,
                );
                let snap_searching = snap_rx.borrow().clone();
                assert!(
                    started.elapsed() < Duration::from_millis(100),
                    "modal open + Searching publish must be < 100 ms"
                );
                assert!(matches!(
                    snap_searching.modal,
                    Some(ModalKind::AiChat { .. })
                ));
                assert_eq!(snap_searching.ai_stage, AiTurnStage::Searching);
                assert!(snap_searching.pending_ai_query.is_some());
                assert!(ctrl.active_ai_task.is_some());

                let msg1 = ctrl.internal_rx.recv().await.expect("stage or done");
                if matches!(msg1, InternalMsg::AiStageUpdated { .. }) {
                    ctrl.handle_internal(msg1);
                    assert_eq!(snap_rx.borrow().ai_stage, AiTurnStage::Thinking);
                    let msg2 = ctrl.internal_rx.recv().await.expect("VoiceAiDone");
                    ctrl.handle_internal(msg2);
                } else {
                    ctrl.handle_internal(msg1);
                }

                let snap_done = snap_rx.borrow().clone();
                assert_eq!(snap_done.ai_stage, AiTurnStage::Idle);
                assert_eq!(snap_done.pending_ai_query, None);
                assert!(ctrl.active_ai_task.is_none());
                assert_eq!(snap_done.current_kural.kural.number, 135);
                assert_eq!(
                    snap_done.modal,
                    Some(ModalKind::AiChat {
                        seed_kural: Some(135)
                    })
                );
            }

            // 3. retrieve_and_rerank_kurals directly grounds "Cura 135" to #135 even with active_screen=#1.
            let active_1 = ctrl.corpus.get_kural_full(1).expect("kural 1");
            let outcome = retrieve_and_rerank_kurals(
                &ctrl.corpus,
                None,
                None,
                "explain cura 135",
                AgeGroup::Adult,
                None,
                None,
                false,
                &active_1,
                ctrl.config.ai.min_vec_candidate_cosine,
                ctrl.config.ai.oos_min_rrf_score,
                ctrl.config.ai.reranker_top_k,
                ctrl.config.ai.reranker_blend_alpha,
            );
            assert_eq!(
                outcome
                    .verified_kurals
                    .iter()
                    .map(|k| k.kural.number)
                    .collect::<Vec<_>>(),
                vec![135]
            );

            // 4. CloseModal aborts active_ai_task and resets ai_stage to Idle.
            ctrl.run_text_ai_question("Explain Kural 50".to_string(), Some(50));
            assert!(ctrl.active_ai_task.is_some());
            ctrl.handle_command(BackendCommand::CloseModal);
            assert!(ctrl.active_ai_task.is_none());
            assert_eq!(ctrl.state.ai_stage, AiTurnStage::Idle);
            assert_eq!(ctrl.state.pending_ai_query, None);

            ctrl.cancel_active_tts();
            ctrl.cancel_active_capture();
            ai_worker.shutdown();
            audio.shutdown();
        });
    }

    #[test]
    fn backend_tamil_toasts_and_errors_enforce_strict_script_purity() {
        let has_latin = |s: &str| s.chars().any(|c| c.is_ascii_alphabetic());
        let has_tamil = |s: &str| s.chars().any(|c| matches!(c, '\u{0B80}'..='\u{0BFF}'));

        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let handle = BackendHandle::start(cfg).expect("BackendHandle::start");
        let mut events = handle.subscribe_events();

        // Startup fallback InfoToast must have zero ASCII Latin in message_ta and zero Tamil in message_en.
        let mut saw_startup = false;
        while let Ok(evt) = events.try_recv() {
            if let UiTransientEvent::InfoToast {
                message_ta,
                message_en,
            } = evt
                && message_en.starts_with("Running in fallback mode")
            {
                assert!(
                    !has_latin(&message_ta),
                    "startup message_ta leaked Latin: {message_ta}"
                );
                assert!(
                    !has_tamil(&message_en),
                    "startup message_en leaked Tamil: {message_en}"
                );
                saw_startup = true;
            }
        }
        assert!(saw_startup);
        handle.shutdown();

        let err_samples = [
            AiError::Inference("startup_loading: http_503: HTTP 503 loading model".to_string()),
            AiError::Inference("http_503: local LLM returned HTTP 503".to_string()),
            AiError::Inference("empty_after_strip: local LLM returned empty response".to_string()),
            AiError::Inference("connect_refused: Connection refused".to_string()),
            AiError::Inference("unexpected TCP error".to_string()),
            AiError::Timeout {
                operation: "llm_ttft",
                timeout_ms: 30_000,
            },
            AiError::Timeout {
                operation: "llm_stream",
                timeout_ms: 75_000,
            },
        ];
        for err in &err_samples {
            for miss in [false, true] {
                let msg = local_llm_unavailable_msg(err, miss);
                assert!(!has_latin(&msg.ta), "ta leaked Latin: {}", msg.ta);
                assert!(!has_tamil(&msg.en), "en leaked Tamil: {}", msg.en);
                if miss {
                    assert!(
                        msg.en.contains("No matching Kural found"),
                        "expected retrieval miss label, got: {}",
                        msg.en
                    );
                }
            }
        }
        for msg in [
            ai_inference_timeout_msg(5000),
            stt_timeout_msg(8000),
            tts_timeout_msg(15000),
        ] {
            assert!(!has_latin(&msg.ta), "ta leaked Latin: {}", msg.ta);
            assert!(!has_tamil(&msg.en), "en leaked Tamil: {}", msg.en);
        }

        let corpus = KuralDb::open_with_models_dir(
            &test_config(&tmp).paths.kural_db,
            &test_config(&tmp).paths.models_dir,
        )
        .expect("open db");
        let k1 = corpus.get_kural_full(1).expect("kural 1");
        let ttft_err = AiError::Timeout {
            operation: "llm_ttft",
            timeout_ms: 30_000,
        };
        let fb = build_verified_db_fallback_answer(std::slice::from_ref(&k1), &ttft_err, 25);
        assert!(
            fb.answer_en.contains("ttft_timeout_ms=30000"),
            "fallback must surface categorized reason, got: {}",
            fb.answer_en
        );
        assert!(
            !has_latin(&fb.answer_ta),
            "fb.ta leaked Latin: {}",
            fb.answer_ta
        );
        assert!(
            !has_tamil(&fb.answer_en),
            "fb.en leaked Tamil: {}",
            fb.answer_en
        );
    }

    #[test]
    fn compact_grounding_kids_love_rescue_and_couplet_cache_key() {
        let tmp = TempDir::new().expect("tempdir");
        let cfg = test_config(&tmp);
        let corpus = KuralDb::open_with_models_dir(&cfg.paths.kural_db, &cfg.paths.models_dir)
            .expect("open db");
        let k1 = corpus.get_kural_full(1).expect("kural 1");
        let mut k1_verbose = k1.clone();
        k1_verbose.kural.translation_en = "Short official translation.".to_string();
        k1_verbose.kural.explanation_en =
            "Very verbose redundant explanation that bloats Pi prefill tokens.".to_string();
        let ctx = build_grounded_kural_context(&k1_verbose);
        assert_eq!(ctx.meaning_en, "Short official translation.");

        // retrieve_and_rerank_kurals truncates to 1 primary Kural and rescues Kids love queries
        // to Adhikaram 8 (Aram #71..#80), never leaking Inbam (>1080).
        for q in ["love", "tell me about love", "அன்பு பற்றி குறள் சொல்"]
        {
            let outcome = retrieve_and_rerank_kurals(
                &corpus,
                None,
                None,
                q,
                AgeGroup::Kids,
                None,
                None,
                false,
                &k1,
                cfg.ai.min_vec_candidate_cosine,
                cfg.ai.oos_min_rrf_score,
                cfg.ai.reranker_top_k,
                cfg.ai.reranker_blend_alpha,
            );
            assert!(
                outcome.verified_kurals.len() <= 1,
                "expected at most 1 grounded kural for {q:?}, got {}",
                outcome.verified_kurals.len()
            );
            assert!(
                !outcome.verified_kurals.is_empty(),
                "Kids retrieval for {q:?} must rescue to non-Inbam Kural"
            );
            let k = &outcome.verified_kurals[0].kural;
            assert!(
                k.division_id != 3 && k.number <= 1080,
                "Kids retrieval for {q:?} leaked Inbam Kural #{} (div {})",
                k.number,
                k.division_id
            );
        }

        // Independent DB-direct couplet cache key is deterministic and distinguishes persona,
        // exact speed (Kids 0.95 / Adult 1.00 / Youth 1.02), kural, lang, and model fingerprint.
        let key_a = direct_couplet_cache_key(
            1,
            "அகர முதல",
            100,
            Language::Tamil,
            age_persona_code(AgeGroup::Adult),
            42,
        );
        let key_b = direct_couplet_cache_key(
            1,
            "அகர முதல",
            100,
            Language::Tamil,
            age_persona_code(AgeGroup::Adult),
            42,
        );
        let key_kids = direct_couplet_cache_key(
            1,
            "அகர முதல",
            95,
            Language::Tamil,
            age_persona_code(AgeGroup::Kids),
            42,
        );
        let key_youth = direct_couplet_cache_key(
            1,
            "அகர முதல",
            102,
            Language::Tamil,
            age_persona_code(AgeGroup::Youth),
            42,
        );
        let key_same_speed_diff_persona = direct_couplet_cache_key(
            1,
            "அகர முதல",
            100,
            Language::Tamil,
            age_persona_code(AgeGroup::Kids),
            42,
        );
        let key_c = direct_couplet_cache_key(
            1,
            "அகர முதல",
            110,
            Language::Tamil,
            age_persona_code(AgeGroup::Adult),
            42,
        );
        let key_d = direct_couplet_cache_key(
            2,
            "அகர முதல",
            100,
            Language::Tamil,
            age_persona_code(AgeGroup::Adult),
            42,
        );
        assert_eq!(key_a, key_b);
        assert_ne!(key_a, key_kids);
        assert_ne!(key_a, key_youth);
        assert_ne!(key_kids, key_youth);
        assert_ne!(key_a, key_same_speed_diff_persona);
        assert_ne!(key_a, key_c);
        assert_ne!(key_a, key_d);
    }

    #[tokio::test]
    async fn ptt_routes_press_and_release_across_all_screens_and_modals() {
        let dir = TempDir::new().unwrap();
        let cfg = test_config(&dir);
        assert_eq!(cfg.audio.gpio_button_pin, 26);
        let (mut ctrl, _snap_rx, _events, audio, ai) = spawn_test_controller(&cfg);
        ctrl.handle_command(BackendCommand::SetAutoSpeakText(false));

        let contexts = [
            ("Start", None),
            ("Kids", Some(BackendCommand::SelectAge(AgeGroup::Kids))),
            ("Youth", Some(BackendCommand::SelectAge(AgeGroup::Youth))),
            ("Adult", Some(BackendCommand::SelectAge(AgeGroup::Adult))),
            (
                "AiChat",
                Some(BackendCommand::OpenModal(ModalKind::AiChat {
                    seed_kural: Some(1),
                })),
            ),
            ("Practice", Some(BackendCommand::EnterPractice)),
        ];

        for (label, setup_cmd) in contexts {
            if let Some(cmd) = setup_cmd {
                ctrl.handle_command(cmd);
            }
            while let Ok(msg) = ctrl.internal_rx.try_recv() {
                ctrl.handle_internal(msg);
            }
            ctrl.handle_ptt_start();
            assert_eq!(
                ctrl.active_voice_owner,
                Some(VoiceCaptureOwner::GpioPtt),
                "{label}: GpioPtt must own capture"
            );
            assert!(
                ctrl.mic_busy_for_ptt.load(Ordering::Acquire),
                "{label}: mic_busy_for_ptt must be true while holding"
            );
            ctrl.handle_ptt_finish(false, 500);
            tokio::time::timeout(Duration::from_secs(2), async {
                while let Some(msg) = ctrl.internal_rx.recv().await {
                    ctrl.handle_internal(msg);
                    if ctrl.active_voice_owner.is_none() {
                        break;
                    }
                }
            })
            .await
            .unwrap_or_else(|_| panic!("{label}: PTT capture should settle cleanly"));
            assert!(!ctrl.mic_busy_for_ptt.load(Ordering::Acquire), "{label}");
        }

        audio.shutdown();
        ai.shutdown();
    }

    #[test]
    fn practice_segment_grouping_merges_same_lang_and_hashes_deterministically() {
        let segs = vec![
            ("ஓப்ஸ்!".to_string(), kural_core::Language::Tamil),
            ("   ".to_string(), kural_core::Language::Tamil),
            ("அகர முதல".to_string(), kural_core::Language::Tamil),
            ("English meaning".to_string(), kural_core::Language::English),
            ("Another?".to_string(), kural_core::Language::English),
        ];
        let groups = group_practice_segments_by_lang(&segs);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].0, kural_core::Language::Tamil);
        assert_eq!(groups[0].1, vec!["ஓப்ஸ்!", "அகர முதல"]);
        assert_eq!(groups[1].0, kural_core::Language::English);
        assert_eq!(groups[1].1, vec!["English meaning", "Another?"]);

        let k1 = practice_tts_cache_key(kural_core::Language::Tamil, 1.0, 43, 77, &groups[0].1);
        let k2 = practice_tts_cache_key(kural_core::Language::Tamil, 1.0, 43, 77, &groups[0].1);
        let k3 = practice_tts_cache_key(kural_core::Language::Tamil, 1.1, 43, 77, &groups[0].1);
        let k4 = practice_tts_cache_key(kural_core::Language::English, 1.0, 43, 77, &groups[0].1);
        let k5 = practice_tts_cache_key(kural_core::Language::Tamil, 1.0, 44, 77, &groups[0].1);
        let k6 = practice_tts_cache_key(kural_core::Language::Tamil, 1.0, 43, 88, &groups[0].1);
        assert_eq!(k1, k2);
        assert_ne!(k1, k3);
        assert_ne!(k1, k4);
        assert_ne!(k1, k5);
        assert_ne!(k1, k6);
    }
}
