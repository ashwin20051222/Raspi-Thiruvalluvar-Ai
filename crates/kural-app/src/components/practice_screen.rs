//! Isolated `Practice` / `பயிற்சி` recitation screen.
//!
//! Everything here is scoped under `#app-shell.screen-practice.theme-{dark,light}` so no CSS leaks
//! into the Kids (`.screen-kids`) or Youth/Adult (`.royal-shell`) pages. The screen renders its own
//! compact top bar (`#main-header`), 4-step progress strip, hero + recitation grid and bottom
//! control dock (`#practice-dock`), and never scrolls the page at 1280x720, 1024x600, 800x480 or
//! 480x320.

use crate::components::icons::{MicIcon, MoonIcon, SunIcon};
use crate::copy::tr;
use crate::state::{AppContext, is_voice_active, is_voice_cancellable};
use dioxus::prelude::*;
use kural_core::{
    AgeGroup, AppScreen, BackendCommand, Language, PracticeSessionSnapshot, PracticeStage, Theme,
    WordDiffKind,
};

/// Session used before the backend publishes a `PracticeSessionSnapshot` (first paint / audits).
fn fallback_session(lang: Language) -> PracticeSessionSnapshot {
    PracticeSessionSnapshot {
        caller_screen: AppScreen::Adult,
        age_tier: AgeGroup::Adult,
        stage: PracticeStage::AskWhichKural,
        recite_lang: lang,
        target_kural_number: None,
        target_couplet_line1: String::new(),
        target_couplet_line2: String::new(),
        target_meaning: String::new(),
        last_transcript: String::new(),
        diff: None,
        prompt_text_ta: String::new(),
        prompt_text_en: String::new(),
        feedback_summary_ta: String::new(),
        feedback_summary_en: String::new(),
        story_title: None,
        story_body: None,
        story_moral: None,
        showing_story: false,
        clarify_attempts: 0,
        turn_count: 0,
    }
}

/// Zero-based index into the 4-step progress strip for a given stage.
#[must_use]
pub(crate) fn progress_step_index(stage: PracticeStage) -> usize {
    match stage {
        PracticeStage::AskWhichKural => 0,
        PracticeStage::ListenRecitation | PracticeStage::Evaluating => 1,
        PracticeStage::DeliverFeedback | PracticeStage::PlayingStory => 2,
        PracticeStage::AskAnother => 3,
    }
}

/// Kids-only story control is available once feedback has been delivered.
#[must_use]
pub(crate) fn story_button_visible(age_tier: AgeGroup, stage: PracticeStage) -> bool {
    age_tier == AgeGroup::Kids
        && matches!(
            stage,
            PracticeStage::DeliverFeedback
                | PracticeStage::AskAnother
                | PracticeStage::PlayingStory
        )
}

fn lang_code(lang: Language) -> &'static str {
    match lang {
        Language::Tamil => "ta",
        Language::English => "en",
    }
}

#[component]
pub fn PracticeScreen() -> Element {
    let ctx = use_context::<AppContext>();
    let snap = ctx.snapshot.read().clone();
    let lang = snap.prefs.lang;
    let theme = snap.prefs.theme;
    let healthy = snap.system_health.db_ok && snap.system_health.user_state_ok;
    let voice_active = is_voice_active(snap.audio_state);
    let voice_cancellable = is_voice_cancellable(snap.audio_state);

    let session = snap
        .practice
        .clone()
        .unwrap_or_else(|| fallback_session(lang));
    let stage = session.stage;
    let age_tier = session.age_tier;
    let recite_lang = session.recite_lang;
    let step_idx = progress_step_index(stage);

    let theme_cls = match theme {
        Theme::Dark => "theme-dark",
        Theme::Light => "theme-light",
    };
    let (hero_video_src, hero_poster_src) = match theme {
        Theme::Dark => (
            "/kural/practice/video/valluvar_dark.webm",
            "/kural/practice/images/practice_hero_dark.webp",
        ),
        Theme::Light => (
            "/kural/practice/video/valluvar_light.webm",
            "/kural/practice/images/practice_hero_light.webp",
        ),
    };
    let offline_cls = if healthy {
        "offline-dot"
    } else {
        "offline-dot offline-warn"
    };

    let tier_label = match (age_tier, lang) {
        (AgeGroup::Kids, Language::Tamil) => "சிறுவர்",
        (AgeGroup::Kids, Language::English) => "Kids",
        (AgeGroup::Youth, Language::Tamil) => "இளைஞர்",
        (AgeGroup::Youth, Language::English) => "Youth",
        (AgeGroup::Adult, Language::Tamil) => "பெரியோர்",
        (AgeGroup::Adult, Language::English) => "Adult",
    };

    let steps: [&str; 4] = match lang {
        Language::Tamil => ["1. குறள் தேர்வு", "2. ஒப்புவிப்பு", "3. மதிப்பீடு", "4. மீண்டும்?"],
        Language::English => ["1. Choose Kural", "2. Recite", "3. Feedback", "4. Another?"],
    };

    // Prompt: backend copy first, otherwise a stage-appropriate default in the active UI language.
    let backend_prompt = tr(lang, &session.prompt_text_ta, &session.prompt_text_en).trim();
    let default_prompt = match stage {
        PracticeStage::AskWhichKural => tr(
            lang,
            "எந்தக் குறளை ஒப்புவிக்க விரும்புகிறீர்கள்? குறள் எண்ணைச் சொல்லுங்கள்.",
            "Which Kural would you like to recite? Say its number.",
        ),
        PracticeStage::ListenRecitation => tr(
            lang,
            "கேட்கிறேன்… குறளைச் சொல்லுங்கள்.",
            "Listening… please recite the Kural.",
        ),
        PracticeStage::Evaluating => tr(
            lang,
            "உங்கள் ஒப்புவிப்பைச் சரிபார்க்கிறேன்…",
            "Checking your recitation…",
        ),
        PracticeStage::DeliverFeedback => tr(lang, "இதோ உங்கள் மதிப்பீடு.", "Here is your feedback."),
        PracticeStage::PlayingStory => tr(lang, "கதை கேளுங்கள்…", "Listen to the story…"),
        PracticeStage::AskAnother => tr(
            lang,
            "இன்னொரு குறள் சொல்ல விரும்புகிறீர்களா?",
            "Would you like to recite another Kural?",
        ),
    };
    let prompt_text: String = if backend_prompt.is_empty() {
        default_prompt.to_string()
    } else {
        backend_prompt.to_string()
    };

    let has_target = session.target_kural_number.is_some()
        || !session.target_couplet_line1.trim().is_empty()
        || !session.target_couplet_line2.trim().is_empty();
    let transcript = session.last_transcript.trim().to_string();
    let showing_story =
        session.showing_story && (session.story_title.is_some() || session.story_body.is_some());
    let show_story_btn = story_button_visible(age_tier, stage);
    let in_feedback = matches!(
        stage,
        PracticeStage::DeliverFeedback | PracticeStage::AskAnother | PracticeStage::PlayingStory
    );

    // Verse / transcript / diff text follows the *recitation* language. If it differs from the UI
    // language the strict script-purity audits exempt exactly those user-chosen nodes.
    let script_exempt = if recite_lang == lang { "false" } else { "true" };
    let recite_code = lang_code(recite_lang);

    let feedback_summary = tr(
        lang,
        &session.feedback_summary_ta,
        &session.feedback_summary_en,
    )
    .trim()
    .to_string();
    let accuracy_pct = session.diff.as_ref().map(|d| d.accuracy_pct);

    let chips: Vec<(&'static str, String, &'static str)> = session
        .diff
        .as_ref()
        .map(|d| {
            d.word_diffs
                .iter()
                .map(|w| {
                    let expected = w.expected.clone().unwrap_or_default();
                    let spoken = w.spoken.clone().unwrap_or_default();
                    match w.kind {
                        WordDiffKind::Matched => {
                            let word = if expected.is_empty() {
                                spoken
                            } else {
                                expected
                            };
                            (
                                "practice-chip chip-matched",
                                format!("✓ {word}"),
                                tr(lang, "சரி", "Correct"),
                            )
                        }
                        WordDiffKind::Wrong => (
                            "practice-chip chip-wrong",
                            format!("✗ {spoken} → {expected}"),
                            tr(lang, "தவறு", "Wrong"),
                        ),
                        WordDiffKind::Missing => (
                            "practice-chip chip-missing",
                            format!("○ {expected}"),
                            tr(lang, "விடுபட்டது", "Missing"),
                        ),
                        WordDiffKind::Extra => (
                            "practice-chip chip-extra",
                            format!("＋ {spoken}"),
                            tr(lang, "கூடுதல்", "Extra"),
                        ),
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let mic_label = if voice_cancellable {
        tr(lang, "கேட்கிறது…", "Listening…")
    } else if voice_active {
        tr(lang, "மதிப்பிடுகிறது…", "Working…")
    } else {
        tr(lang, "பேசு", "Speak")
    };

    let toggle_theme = move |_| {
        let next = match theme {
            Theme::Dark => Theme::Light,
            Theme::Light => Theme::Dark,
        };
        ctx.dispatch(BackendCommand::SetTheme(next));
    };
    let toggle_lang = move |_| {
        let next = match lang {
            Language::Tamil => Language::English,
            Language::English => Language::Tamil,
        };
        ctx.dispatch(BackendCommand::SetLanguage(next));
    };

    rsx! {
        div { id: "app-shell", class: "screen-practice {theme_cls}",
            // ---------- Top bar ----------
            header { id: "main-header", class: "practice-header",
                div { class: "header-cluster",
                    button {
                        id: "practice-back-btn",
                        r#type: "button",
                        class: "practice-top-btn",
                        aria_label: tr(lang, "பின்செல்", "Back"),
                        onclick: move |_| ctx.dispatch(BackendCommand::ExitPractice),
                        span { aria_hidden: "true", "←" }
                        span { "{tr(lang, \"பின்செல்\", \"Back\")}" }
                    }
                    div { class: "practice-title-pill",
                        span {
                            class: "{offline_cls}",
                            role: "status",
                            title: tr(lang, "இணையம் இன்றி இயங்குகிறது", "Offline Ready"),
                        }
                        span { class: "truncate", "{tr(lang, \"பயிற்சி\", \"Practice\")}" }
                    }
                    span { class: "practice-tier-badge", "{tier_label}" }
                }
                div { class: "header-cluster",
                    button {
                        id: "theme-toggle",
                        r#type: "button",
                        class: "icon-circle-btn",
                        aria_label: tr(lang, "தோற்றத்தை மாற்று", "Toggle theme"),
                        onclick: toggle_theme,
                        if theme == Theme::Dark { SunIcon {} } else { MoonIcon {} }
                    }
                    if lang == Language::English {
                        button {
                            id: "practice-recite-lang-btn",
                            r#type: "button",
                            class: "practice-top-btn practice-recite-chip",
                            aria_label: "Toggle recitation language",
                            onclick: move |_| ctx.dispatch(BackendCommand::PracticeToggleReciteLang),
                            if recite_lang == Language::English {
                                "Recite: English"
                            } else {
                                "Recite: Tamil Verse"
                            }
                        }
                    }
                    button {
                        id: "lang-toggle",
                        r#type: "button",
                        class: "lang-pill-btn",
                        aria_label: tr(lang, "மொழியை மாற்று", "Switch language"),
                        onclick: toggle_lang,
                        span {
                            id: "lang-ta",
                            class: if lang == Language::Tamil { "lang-chip active" } else { "lang-chip" },
                            "தமிழ்"
                        }
                        span { style: "opacity: 0.45", "|" }
                        span {
                            id: "lang-en",
                            class: if lang == Language::English { "lang-chip active" } else { "lang-chip" },
                            "EN"
                        }
                    }
                }
            }

            // ---------- 4-step progress strip ----------
            nav { id: "practice-progress", class: "practice-progress",
                for (i, label) in steps.iter().enumerate() {
                    span {
                        key: "{i}",
                        class: if i == step_idx { "practice-step active" } else if i < step_idx { "practice-step done" } else { "practice-step" },
                        "{label}"
                    }
                }
            }

            // ---------- Hero + recitation grid ----------
            main { id: "main-stage", class: "practice-stage",
                section { class: "practice-hero-card",
                    span { class: "practice-hero-corner tl", aria_hidden: "true" }
                    span { class: "practice-hero-corner tr", aria_hidden: "true" }
                    span { class: "practice-hero-corner bl", aria_hidden: "true" }
                    span { class: "practice-hero-corner br", aria_hidden: "true" }
                    div { class: "practice-hero-stage",
                        div { class: "practice-hero-halo", aria_hidden: "true" }
                        div { class: "practice-hero-float",
                            video {
                                class: "practice-hero-media",
                                autoplay: true,
                                r#loop: true,
                                muted: true,
                                playsinline: true,
                                poster: hero_poster_src,
                                src: hero_video_src,
                                aria_label: tr(lang, "வள்ளுவர் அசைவூட்டம்", "Valluvar animation"),
                            }
                        }
                    }
                    p { class: "practice-hero-subtitle",
                        "{tr(lang, \"அறிவுத்துணை • குரல் பயிற்சி\", \"AI Voice Practice Guide\")}"
                    }
                    div { class: "practice-prompt-banner",
                        span { class: "practice-prompt-corner tl", aria_hidden: "true" }
                        span { class: "practice-prompt-corner tr", aria_hidden: "true" }
                        span { class: "practice-prompt-corner bl", aria_hidden: "true" }
                        span { class: "practice-prompt-corner br", aria_hidden: "true" }
                        p { id: "practice-prompt", "{prompt_text}" }
                    }
                }

                section { class: "practice-recite-card",
                    p { class: "practice-prompt-compact", "{prompt_text}" }

                    if showing_story {
                        article { id: "practice-story-card", class: "practice-story-card",
                            if let Some(title) = session.story_title.as_ref() {
                                h2 { class: "practice-story-title", "{title}" }
                            }
                            if let Some(body) = session.story_body.as_ref() {
                                p { class: "practice-story-body", "{body}" }
                            }
                            if let Some(moral) = session.story_moral.as_ref() {
                                p { class: "practice-story-moral", "{moral}" }
                            }
                        }
                    } else {
                        div { class: "practice-card-head",
                            if let Some(n) = session.target_kural_number {
                                span { id: "practice-kural-badge", class: "practice-kural-badge",
                                    "{tr(lang, \"குறள் #\", \"Kural #\")}{n}"
                                }
                            }
                            if let Some(pct) = accuracy_pct {
                                span { id: "practice-accuracy", class: "practice-accuracy", "{pct}%" }
                            }
                        }
                        if has_target {
                            div {
                                id: "practice-target",
                                class: "practice-target",
                                lang: "{recite_code}",
                                "data-script-exempt": "{script_exempt}",
                                p { class: "practice-couplet-line", "{session.target_couplet_line1}" }
                                p { class: "practice-couplet-line", "{session.target_couplet_line2}" }
                                if in_feedback && !session.target_meaning.trim().is_empty() {
                                    p { class: "practice-meaning", "{session.target_meaning}" }
                                }
                            }
                        }
                        if !transcript.is_empty() {
                            {
                                let said_label = tr(lang, "நீங்கள் சொன்னது:", "You said:");
                                rsx! {
                                    p {
                                        id: "practice-transcript",
                                        class: "practice-transcript",
                                        lang: "{recite_code}",
                                        "data-script-exempt": "{script_exempt}",
                                        span { class: "practice-transcript-label", "{said_label} " }
                                        "{transcript}"
                                    }
                                }
                            }
                        }
                        if !feedback_summary.is_empty() {
                            p { id: "practice-feedback", class: "practice-feedback", "{feedback_summary}" }
                        }
                        if !chips.is_empty() {
                            div {
                                id: "practice-diff",
                                class: "practice-diff",
                                lang: "{recite_code}",
                                "data-script-exempt": "{script_exempt}",
                                for (i, (cls, text, hint)) in chips.iter().enumerate() {
                                    span { key: "{i}", class: "{cls}", title: "{hint}", "{text}" }
                                }
                            }
                        }
                    }

                    if show_story_btn {
                        div { class: "practice-card-actions",
                            button {
                                id: "practice-story-btn",
                                r#type: "button",
                                class: "practice-action-btn practice-story-btn",
                                disabled: stage == PracticeStage::PlayingStory,
                                onclick: move |_| ctx.dispatch(BackendCommand::PracticeTellStory),
                                span { aria_hidden: "true", "📖" }
                                span { "{tr(lang, \"கதை சொல்\", \"Tell Story\")}" }
                            }
                        }
                    }
                }
            }

            // ---------- Bottom control dock ----------
            footer { id: "practice-dock", class: "practice-dock",
                button {
                    id: "practice-exit-btn",
                    r#type: "button",
                    class: "practice-dock-btn",
                    onclick: move |_| ctx.dispatch(BackendCommand::ExitPractice),
                    span { aria_hidden: "true", "←" }
                    span { "{tr(lang, \"பின்செல்\", \"Back\")}" }
                }
                button {
                    id: "practice-mic-btn",
                    r#type: "button",
                    class: if voice_active { "practice-mic-btn is-listening" } else { "practice-mic-btn" },
                    aria_label: "{mic_label}",
                    onclick: move |_| {
                        if voice_cancellable {
                            ctx.dispatch(BackendCommand::PracticeStopMic);
                        } else if voice_active {
                            ctx.dispatch(BackendCommand::CancelVoice);
                        } else {
                            ctx.dispatch(BackendCommand::PracticeStartMic);
                        }
                    },
                    MicIcon { size: 24 }
                    span { class: "practice-mic-label", "{mic_label}" }
                }
                button {
                    id: "practice-another-btn",
                    r#type: "button",
                    class: "practice-dock-btn practice-dock-primary",
                    onclick: move |_| ctx.dispatch(BackendCommand::PracticeResetAnother),
                    span { aria_hidden: "true", "↻" }
                    span { "{tr(lang, \"இன்னொரு குறள் சொல்\", \"Tell Another Kural\")}" }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_steps_map_all_stages_into_four_buckets() {
        assert_eq!(progress_step_index(PracticeStage::AskWhichKural), 0);
        assert_eq!(progress_step_index(PracticeStage::ListenRecitation), 1);
        assert_eq!(progress_step_index(PracticeStage::Evaluating), 1);
        assert_eq!(progress_step_index(PracticeStage::DeliverFeedback), 2);
        assert_eq!(progress_step_index(PracticeStage::PlayingStory), 2);
        assert_eq!(progress_step_index(PracticeStage::AskAnother), 3);
    }

    #[test]
    fn story_button_is_kids_only_and_post_feedback_only() {
        for stage in [
            PracticeStage::DeliverFeedback,
            PracticeStage::AskAnother,
            PracticeStage::PlayingStory,
        ] {
            assert!(story_button_visible(AgeGroup::Kids, stage));
            assert!(!story_button_visible(AgeGroup::Youth, stage));
            assert!(!story_button_visible(AgeGroup::Adult, stage));
        }
        for stage in [
            PracticeStage::AskWhichKural,
            PracticeStage::ListenRecitation,
            PracticeStage::Evaluating,
        ] {
            assert!(!story_button_visible(AgeGroup::Kids, stage));
        }
    }

    #[test]
    fn fallback_session_starts_at_choose_kural_in_ui_language() {
        let s = fallback_session(Language::English);
        assert_eq!(s.stage, PracticeStage::AskWhichKural);
        assert_eq!(s.recite_lang, Language::English);
        assert!(s.target_kural_number.is_none());
    }

    #[test]
    fn practice_hero_float_css_is_gpu_composited_and_strictly_scoped() {
        let css = include_str!("../../assets/app.css");
        assert!(css.contains(".screen-practice .practice-hero-float"));
        assert!(css.contains("translate3d(0, 0, 0)"));
        assert!(css.contains("translate3d(0, -6px, 0)"));
        assert!(css.contains("backface-visibility: hidden;"));
        assert!(css.contains("@media (prefers-reduced-motion: reduce)"));
        // Every `.practice-hero-*` selector must stay strictly scoped under `.screen-practice`.
        for line in css.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with(".practice-hero-") {
                panic!("unscoped practice hero CSS selector leaked: {trimmed}");
            }
        }
    }
}
