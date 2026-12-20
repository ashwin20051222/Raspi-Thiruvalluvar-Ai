//! Deep 50-turn inter-pipeline & cancellation stress tests for the isolated `Practice` / `பயிற்சி`
//! recitation loop, `previous_state` preservation, R13-507 GPIO routing, and RSS memory bounds.

use kural_audio::{FallbackCueKind, load_practice_audio_clip, resolve_practice_assets_dir};
use kural_backend::BackendHandle;
use kural_backend::practice_engine::select_feedback_cue;
use kural_core::{
    ActiveFilter, AgeGroup, AppConfig, AppScreen, BackendCommand, Language, PracticeStage, Scholar,
    WordDiffKind,
};
use std::path::Path;
use std::time::{Duration, Instant};
use tempfile::TempDir;

fn stress_config(tmp: &TempDir) -> AppConfig {
    let mut cfg = AppConfig::default();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    cfg.paths.kural_db = root.join("data/thirukkural.db");
    cfg.paths.user_state_db = tmp.path().join("user_state.db");
    cfg.paths.models_dir = tmp.path().join("empty_models");
    cfg.telemetry.trace_enabled = false;
    cfg.audio.gpio_button_enabled = false;
    cfg.governance.verify_manifest_on_startup = false;
    cfg.ai.llm_auto_spawn = false;
    cfg.ai.reranker_enabled = false;
    cfg.ai.tts_cache_max_entries = 16;
    cfg
}

fn read_rss_bytes() -> u64 {
    let Ok(statm) = std::fs::read_to_string("/proc/self/statm") else {
        return 0;
    };
    let resident_pages: u64 = statm
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    resident_pages.saturating_mul(4096)
}

fn wait_until(
    handle: &BackendHandle,
    timeout: Duration,
    mut pred: impl FnMut(&kural_core::UiSnapshot) -> bool,
) -> kural_core::UiSnapshot {
    let deadline = Instant::now() + timeout;
    loop {
        let snap = handle.current_snapshot();
        if pred(&snap) {
            return snap.as_ref().clone();
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for backend condition; screen={:?} practice={:?}",
            snap.screen,
            snap.practice
                .as_ref()
                .map(|p| (p.stage, p.target_kural_number, p.showing_story))
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn practice_entry_exit_diff_story_and_gpio_routing_work_across_all_six_pages() {
    let tmp = TempDir::new().expect("tempdir");
    let handle = BackendHandle::start(stress_config(&tmp)).expect("start backend");
    handle.dispatch(BackendCommand::SetAutoSpeakText(false));

    // Verify all 6 screens (Kids/Youth/Adult x TA/EN) preserve exact caller state on ExitPractice.
    for (age, screen, kural_num, scholar) in [
        (AgeGroup::Kids, AppScreen::Kids, 34u16, Scholar::MuVa),
        (AgeGroup::Youth, AppScreen::Youth, 135u16, Scholar::Solomon),
        (AgeGroup::Adult, AppScreen::Adult, 423u16, Scholar::Parimel),
    ] {
        for lang in [Language::Tamil, Language::English] {
            handle.dispatch(BackendCommand::SetLanguage(lang));
            handle.dispatch(BackendCommand::SelectAge(age));
            let expected_div = if kural_num <= 380 { 1 } else { 2 };
            handle.dispatch(BackendCommand::FilterByDivision(Some(expected_div)));
            handle.dispatch(BackendCommand::OpenKural(kural_num));
            if screen == AppScreen::Adult {
                handle.dispatch(BackendCommand::SelectCommentary(scholar));
            }
            wait_until(&handle, Duration::from_secs(3), |s| {
                s.screen == screen
                    && s.prefs.lang == lang
                    && s.current_kural.kural.number == kural_num
            });

            handle.dispatch(BackendCommand::EnterPractice);
            let p_snap = wait_until(&handle, Duration::from_secs(3), |s| {
                s.screen == AppScreen::Practice && s.practice.is_some()
            });
            let p = p_snap.practice.as_ref().expect("practice snapshot");
            assert_eq!(p.caller_screen, screen);
            assert_eq!(p.age_tier, age);
            assert_eq!(p.recite_lang, lang);
            assert_eq!(p.stage, PracticeStage::AskWhichKural);

            // Exit restores exact previous_state (including lang, kural, division filter, and scholar).
            handle.dispatch(BackendCommand::ExitPractice);
            let restored = wait_until(&handle, Duration::from_secs(3), |s| {
                s.screen == screen && s.practice.is_none()
            });
            assert_eq!(restored.prefs.lang, lang);
            assert_eq!(restored.current_kural.kural.number, kural_num);
            assert_eq!(
                restored.active_filter,
                Some(ActiveFilter::Division(expected_div))
            );
            if screen == AppScreen::Adult {
                assert_eq!(restored.requested_scholar, scholar);
            }
        }
    }

    // Exercise exact 7-word Tamil match, 1 skipped word (#3), 1 wrong word, single-breath,
    // Kids-only TellStory, Youth/Adult story ignore, Voice Yes/No loop, and R13-507 GPIO events.
    handle.dispatch(BackendCommand::SetLanguage(Language::Tamil));
    handle.dispatch(BackendCommand::SelectAge(AgeGroup::Kids));
    handle.dispatch(BackendCommand::OpenKural(45));
    wait_until(&handle, Duration::from_secs(3), |s| {
        s.screen == AppScreen::Kids && s.current_kural.kural.number == 45
    });

    handle.dispatch(BackendCommand::EnterPractice);
    wait_until(&handle, Duration::from_secs(3), |s| {
        s.screen == AppScreen::Practice
    });

    // 1. Single-breath exact Kural #1 -> is_correct == true -> reaches AskAnother.
    handle.dispatch(BackendCommand::PracticeSubmitTranscript {
        transcript: "குறள் 1 அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு".to_string(),
    });
    let s1 = wait_until(&handle, Duration::from_secs(3), |s| {
        s.practice
            .as_ref()
            .is_some_and(|p| p.stage == PracticeStage::AskAnother && p.diff.is_some())
    });
    let p1 = s1.practice.as_ref().unwrap();
    let d1 = p1.diff.as_ref().unwrap();
    assert!(d1.is_correct, "expected single-breath exact match: {d1:?}");
    assert_eq!(d1.accuracy_pct, 100);
    assert_eq!(p1.target_kural_number, Some(1));

    // 2. Kids-only Tell Story transitions PlayingStory -> AskAnother with story fields populated.
    handle.dispatch(BackendCommand::PracticeTellStory);
    let s_story = wait_until(&handle, Duration::from_secs(3), |s| {
        s.practice
            .as_ref()
            .is_some_and(|p| p.stage == PracticeStage::AskAnother && p.showing_story)
    });
    let ps = s_story.practice.as_ref().unwrap();
    assert!(ps.story_title.as_deref().is_some_and(|t| !t.is_empty()));
    assert!(ps.story_body.as_deref().is_some_and(|b| !b.is_empty()));

    // 3. Voice "ஆம்" loops to AskWhichKural (turn_count increments) without losing session.
    handle.dispatch(BackendCommand::PracticeSubmitTranscript {
        transcript: "ஆம்".to_string(),
    });
    let s_loop = wait_until(&handle, Duration::from_secs(3), |s| {
        s.practice
            .as_ref()
            .is_some_and(|p| p.stage == PracticeStage::AskWhichKural && p.turn_count == 1)
    });
    assert!(s_loop.practice.as_ref().unwrap().diff.is_none());

    // 4. Two-step selection + 1 skipped word (#3 skipped: only word #3 missing, #4..#7 matched!).
    handle.dispatch(BackendCommand::PracticeSubmitTranscript {
        transcript: "குறள் 1".to_string(),
    });
    wait_until(&handle, Duration::from_secs(3), |s| {
        s.practice
            .as_ref()
            .is_some_and(|p| p.stage == PracticeStage::ListenRecitation)
    });
    // Synthesize GPIO PTT press/finish while on Practice (verifies R13-507 handler never panics/locks).
    handle.simulate_ptt_start();
    handle.simulate_ptt_finish(true);

    handle.dispatch(BackendCommand::PracticeSubmitTranscript {
        transcript: "அகர முதல ஆதி பகவன் முதற்றே உலகு".to_string(),
    });
    let s_miss = wait_until(&handle, Duration::from_secs(3), |s| {
        s.practice
            .as_ref()
            .is_some_and(|p| p.stage == PracticeStage::AskAnother && p.diff.is_some())
    });
    let d_miss = s_miss.practice.as_ref().unwrap().diff.as_ref().unwrap();
    assert!(!d_miss.is_correct);
    assert_eq!(d_miss.missing_words, vec!["எழுத்தெல்லாம்".to_string()]);
    assert!(d_miss.wrong_words.is_empty());
    assert_eq!(d_miss.matched_words.len(), 6);
    assert_eq!(
        d_miss
            .word_diffs
            .iter()
            .filter(|w| w.kind == WordDiffKind::Missing)
            .count(),
        1
    );

    // 5. Voice "இல்லை" exits Practice cleanly back to Kids Kural #45.
    handle.dispatch(BackendCommand::PracticeSubmitTranscript {
        transcript: "இல்லை".to_string(),
    });
    let s_exit = wait_until(&handle, Duration::from_secs(3), |s| {
        s.screen == AppScreen::Kids && s.practice.is_none()
    });
    assert_eq!(s_exit.current_kural.kural.number, 45);

    // 6. Youth tier ignores PracticeTellStory and loads real clap/wrong WAV assets cleanly.
    handle.dispatch(BackendCommand::SelectAge(AgeGroup::Youth));
    wait_until(&handle, Duration::from_secs(3), |s| {
        s.screen == AppScreen::Youth
    });
    handle.dispatch(BackendCommand::EnterPractice);
    wait_until(&handle, Duration::from_secs(3), |s| {
        s.screen == AppScreen::Practice
    });
    handle.dispatch(BackendCommand::PracticeSubmitTranscript {
        transcript: "குறள் 1 அகர தமிழ் எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு".to_string(),
    });
    let s_wrong = wait_until(&handle, Duration::from_secs(3), |s| {
        s.practice
            .as_ref()
            .is_some_and(|p| p.stage == PracticeStage::AskAnother && p.diff.is_some())
    });
    let d_wrong = s_wrong.practice.as_ref().unwrap().diff.as_ref().unwrap();
    assert_eq!(
        d_wrong.wrong_words,
        vec![("முதல".to_string(), "தமிழ்".to_string())]
    );
    handle.dispatch(BackendCommand::PracticeTellStory);
    std::thread::sleep(Duration::from_millis(60));
    let still_no_story = handle.current_snapshot();
    assert!(
        !still_no_story
            .practice
            .as_ref()
            .is_some_and(|p| p.showing_story),
        "Youth tier must not show Kids-only story"
    );

    // Verify bundled Practice WAV assets load for all 6 tier/lang feedback combinations.
    assert!(
        resolve_practice_assets_dir().is_some(),
        "resolve_practice_assets_dir should locate bundled or workspace assets"
    );
    let assets_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/practice");
    assert!(
        assets_dir.is_dir(),
        "missing workspace assets/practice dir at {assets_dir:?}"
    );
    let audio_root = assets_dir.join("audio");
    for tier in [AgeGroup::Kids, AgeGroup::Youth, AgeGroup::Adult] {
        for lang in [Language::Tamil, Language::English] {
            for is_correct in [true, false] {
                let cue = select_feedback_cue(tier, lang, is_correct);
                let cands = cue.rel_candidates_for_lang(lang);
                let refs: Vec<&str> = cands.iter().map(String::as_str).collect();
                assert!(
                    audio_root.join(refs[0]).is_file(),
                    "missing bundled WAV {:?}",
                    audio_root.join(refs[0])
                );
                let (pcm, sr) =
                    load_practice_audio_clip(Some(&audio_root), &refs, 0, FallbackCueKind::Clap);
                assert!(!pcm.is_empty());
                assert_eq!(sr, 22_050);
            }
        }
    }

    handle.shutdown();
}

#[test]
fn fifty_turn_practice_cancellation_and_inter_pipeline_stress_stays_bounded() {
    let tmp = TempDir::new().expect("tempdir");
    let handle = BackendHandle::start(stress_config(&tmp)).expect("start backend");
    handle.dispatch(BackendCommand::SetAutoSpeakText(false));
    handle.dispatch(BackendCommand::SelectAge(AgeGroup::Kids));
    handle.dispatch(BackendCommand::OpenKural(1));
    wait_until(&handle, Duration::from_secs(3), |s| {
        s.screen == AppScreen::Kids
    });

    let rss_before = read_rss_bytes();
    let tiers = [AgeGroup::Kids, AgeGroup::Youth, AgeGroup::Adult];
    let langs = [Language::Tamil, Language::English];

    for turn in 0u16..50 {
        let tier = tiers[usize::from(turn) % tiers.len()];
        let lang = langs[usize::from(turn) % langs.len()];
        let target = (turn % 50) + 1;

        handle.dispatch(BackendCommand::SetLanguage(lang));
        handle.dispatch(BackendCommand::SelectAge(tier));
        handle.dispatch(BackendCommand::OpenKural(target));
        handle.dispatch(BackendCommand::EnterPractice);
        wait_until(&handle, Duration::from_secs(3), |s| {
            s.screen == AppScreen::Practice
                && s.practice
                    .as_ref()
                    .is_some_and(|p| p.age_tier == tier && p.caller_screen == AppScreen::from(tier))
        });

        // Interleave EN recitation language toggle, GPIO PTT, single-breath/partial transcript,
        // rapid ResetAnother, Kids Story cancel, DB text search, and abrupt mid-turn ExitPractice.
        if lang == Language::English && turn % 2 == 1 {
            handle.dispatch(BackendCommand::PracticeToggleReciteLang);
        }
        handle.simulate_ptt_start();
        handle.simulate_ptt_finish(true);

        if turn % 3 == 0 {
            // Abrupt mid-turn cancellation before transcript finishes.
            handle.dispatch(BackendCommand::PracticeResetAnother);
            handle.dispatch(BackendCommand::ExitPractice);
        } else {
            let transcript = if lang == Language::Tamil {
                "குறள் 1 அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு".to_string()
            } else {
                format!("Kural {target}")
            };
            handle.dispatch(BackendCommand::PracticeSubmitTranscript { transcript });
            if tier == AgeGroup::Kids {
                handle.dispatch(BackendCommand::PracticeTellStory);
            }
            if turn % 5 == 0 {
                handle.dispatch(BackendCommand::PracticeSubmitTranscript {
                    transcript: if lang == Language::Tamil {
                        "ஆம்"
                    } else {
                        "yes"
                    }
                    .to_string(),
                });
            }
            handle.dispatch(BackendCommand::ExitPractice);
        }

        if turn % 4 == 0 {
            handle.dispatch(BackendCommand::SubmitTextSearch {
                query: if lang == Language::Tamil {
                    "அன்பு பற்றி குறள் சொல்".to_string()
                } else {
                    "give Kura about family life".to_string()
                },
                division_id: None,
            });
        }

        let snap = wait_until(&handle, Duration::from_secs(3), |s| {
            s.screen == AppScreen::from(tier) && s.practice.is_none()
        });
        assert_eq!(snap.screen, AppScreen::from(tier));
        assert!(snap.system_health.db_ok);
        assert!(snap.system_health.user_state_ok);
    }

    let rss_after = read_rss_bytes();
    let delta_mib = rss_after.saturating_sub(rss_before) as f64 / (1024.0 * 1024.0);
    assert!(
        delta_mib < 64.0,
        "RSS grew too much across 50 stress turns: before={rss_before} after={rss_after} delta={delta_mib:.2} MiB"
    );

    handle.shutdown();
}
