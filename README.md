# Thiruvalluvar AI (`thiruvalluvar-ai-rs`)

**100% Pure-Rust Offline Bilingual Thirukkural Companion** built for Linux Desktop (`1280×720+`), 7-inch Raspberry Pi LCDs (`800×480` DSI / `1024×600` HDMI), and 3.5-inch Raspberry Pi LCDs (`480×320`) in Wayland `cage` kiosk mode.

- **Zero Python**, **Zero Node.js / Chromium**, **Zero cloud API calls**, **Zero external web URLs**
- **`#![forbid(unsafe_code)]`** enforced across all 8 workspace crates (with `tikv-jemallocator` on Linux)
- **Complete 1,330 Kurals** with Tamil couplets, transliteration, English translation, 3 classical Tamil commentaries (`MuVa`, `Solomon Paapaiah`, `Parimelazhagar`), kids stories/quizzes, youth quizzes/modern meanings, 45 curated knowledge-base passages, and INT8 semantic embeddings in `data/thirukkural.db`

---

## Application Screenshots

Explore **110** desktop (`1280×720`) screenshots spanning Tamil (`ta`) & English (`en`) and Dark & Light themes across every screen, age mode, scholar tab, modal, Practice stage, and Voice HUD state. See the full catalog in [docs/screenshots/INDEX.md](docs/screenshots/INDEX.md).

### Featured Highlights

| | |
| :---: | :---: |
| ![Start / Home Screen (Tamil, Dark)](docs/screenshots/01_start_home/01_start_ta_dark_home.png)<br><sub>Start / Home Screen (Tamil, Dark)</sub> | ![Start / Home Screen (English, Light)](docs/screenshots/01_start_home/04_start_en_light_home.png)<br><sub>Start / Home Screen (English, Light)</sub> |
| ![Kids Mode — Kural #1 (Tamil, Dark)](docs/screenshots/02_kids_page/01_kids_ta_dark_kural_1.png)<br><sub>Kids Mode — Kural #1 (Tamil, Dark)</sub> | ![Kids Story Modal (English, Light)](docs/screenshots/02_kids_page/08_kids_en_light_story_modal.png)<br><sub>Kids Story Modal (English, Light)</sub> |
| ![Youth Hub — Kural #391 (Tamil, Dark)](docs/screenshots/03_youth_page/01_youth_ta_dark_kural_391.png)<br><sub>Youth Hub — Kural #391 (Tamil, Dark)</sub> | ![Youth Hub — Kural #391 (English, Light)](docs/screenshots/03_youth_page/04_youth_en_light_kural_391.png)<br><sub>Youth Hub — Kural #391 (English, Light)</sub> |
| ![Adult Scholarly Mode — Kural #50 (Tamil, Dark)](docs/screenshots/04_adult_page/01_adult_ta_dark_default.png)<br><sub>Adult Scholarly Mode — Kural #50 (Tamil, Dark)</sub> | ![Adult Saved Kurals Populated (English, Light)](docs/screenshots/04_adult_page/16_adult_en_light_bookmarks_populated.png)<br><sub>Adult Saved Kurals Populated (English, Light)</sub> |
| ![Search Results: 'அன்பு' (Tamil, Dark)](docs/screenshots/05_modals_and_browsers/05_search_ta_dark_query_anbu.png)<br><sub>Search Results: 'அன்பு' (Tamil, Dark)</sub> | ![Paals / Divisions Overview (English, Light)](docs/screenshots/05_modals_and_browsers/12_browser_en_light_divisions.png)<br><sub>Paals / Divisions Overview (English, Light)</sub> |
| ![Ask Valluvar AI Reply #46 (English, Dark)](docs/screenshots/06_ask_ai_chat/05_aichat_en_dark_answer_kural_46.png)<br><sub>Ask Valluvar AI Reply #46 (English, Dark)</sub> | ![Ask Valluvar AI Reply #46 (Tamil, Dark)](docs/screenshots/06_ask_ai_chat/07_aichat_ta_dark_answer_kural_46.png)<br><sub>Ask Valluvar AI Reply #46 (Tamil, Dark)</sub> |
| ![Practice Stage 1 Choose Kural (Tamil, Dark)](docs/screenshots/07_practice_page/01_practice_ta_dark_stage1_choose.png)<br><sub>Practice Stage 1 Choose Kural (Tamil, Dark)</sub> | ![Practice Stage 3 Kids Correct Feedback (Tamil, Light)](docs/screenshots/07_practice_page/11_practice_ta_light_kids_correct.png)<br><sub>Practice Stage 3 Kids Correct Feedback (Tamil, Light)</sub> |
| ![Voice HUD — Listening (Tamil, Dark)](docs/screenshots/08_hud_toasts_and_states/01_hud_ta_dark_listening.png)<br><sub>Voice HUD — Listening (Tamil, Dark)</sub> | ![Toast Banner — Bookmark Saved (English, Light)](docs/screenshots/08_hud_toasts_and_states/07_toast_en_light_bookmark_saved.png)<br><sub>Toast Banner — Bookmark Saved (English, Light)</sub> |

### Full Screenshot Gallery (All 110 Screens)

<details>
<summary><strong>Start / Home</strong> — <code>01_start_home/</code> (6 screenshots)</summary>

| | |
| :---: | :---: |
| ![Start / Home Screen (Tamil, Dark)](docs/screenshots/01_start_home/01_start_ta_dark_home.png)<br><sub>Start / Home Screen (Tamil, Dark)</sub> | ![Start / Home Screen (Tamil, Light)](docs/screenshots/01_start_home/02_start_ta_light_home.png)<br><sub>Start / Home Screen (Tamil, Light)</sub> |
| ![Start / Home Screen (English, Dark)](docs/screenshots/01_start_home/03_start_en_dark_home.png)<br><sub>Start / Home Screen (English, Dark)</sub> | ![Start / Home Screen (English, Light)](docs/screenshots/01_start_home/04_start_en_light_home.png)<br><sub>Start / Home Screen (English, Light)</sub> |
| ![Start Screen with Voice HUD Listening (Tamil, Dark)](docs/screenshots/01_start_home/05_start_ta_dark_voice_hud_listening.png)<br><sub>Start Screen with Voice HUD Listening (Tamil, Dark)</sub> | ![Start Screen Low-Confidence Age Retry Card (English, Light)](docs/screenshots/01_start_home/06_start_en_light_low_confidence_retry.png)<br><sub>Start Screen Low-Confidence Age Retry Card (English, Light)</sub> |

</details>

<details>
<summary><strong>Kids Mode</strong> — <code>02_kids_page/</code> (11 screenshots)</summary>

| | |
| :---: | :---: |
| ![Kids Default Kural #1 (Tamil, Dark)](docs/screenshots/02_kids_page/01_kids_ta_dark_kural_1.png)<br><sub>Kids Default Kural #1 (Tamil, Dark)</sub> | ![Kids Default Kural #1 (Tamil, Light)](docs/screenshots/02_kids_page/02_kids_ta_light_kural_1.png)<br><sub>Kids Default Kural #1 (Tamil, Light)</sub> |
| ![Kids Default Kural #1 (English, Dark)](docs/screenshots/02_kids_page/03_kids_en_dark_kural_1.png)<br><sub>Kids Default Kural #1 (English, Dark)</sub> | ![Kids Default Kural #1 (English, Light)](docs/screenshots/02_kids_page/04_kids_en_light_kural_1.png)<br><sub>Kids Default Kural #1 (English, Light)</sub> |
| ![Kids Kural #73 Navigation & 1.25x Speed](docs/screenshots/02_kids_page/05_kids_ta_dark_kural_73_speed_125.png)<br><sub>Kids Kural #73 Navigation & 1.25x Speed</sub> | ![Kids Meaning Card Page 2/2](docs/screenshots/02_kids_page/06_kids_ta_dark_meaning_page2.png)<br><sub>Kids Meaning Card Page 2/2</sub> |
| ![Kids Story Modal (Tamil, Dark)](docs/screenshots/02_kids_page/07_kids_ta_dark_story_modal.png)<br><sub>Kids Story Modal (Tamil, Dark)</sub> | ![Kids Story Modal (English, Light)](docs/screenshots/02_kids_page/08_kids_en_light_story_modal.png)<br><sub>Kids Story Modal (English, Light)</sub> |
| ![Kids Word Fill Game (Tamil, Dark)](docs/screenshots/02_kids_page/09_kids_ta_dark_word_game.png)<br><sub>Kids Word Fill Game (Tamil, Dark)</sub> | ![Kids Word Fill Game Answered (English, Light)](docs/screenshots/02_kids_page/10_kids_en_light_word_game_answered.png)<br><sub>Kids Word Fill Game Answered (English, Light)</sub> |
| ![Kids Audio Muted Dock State](docs/screenshots/02_kids_page/11_kids_en_dark_muted_dock.png)<br><sub>Kids Audio Muted Dock State</sub> | |

</details>

<details>
<summary><strong>Youth Hub</strong> — <code>03_youth_page/</code> (9 screenshots)</summary>

| | |
| :---: | :---: |
| ![Youth Hub Kural #391 (Tamil, Dark)](docs/screenshots/03_youth_page/01_youth_ta_dark_kural_391.png)<br><sub>Youth Hub Kural #391 (Tamil, Dark)</sub> | ![Youth Hub Kural #391 (Tamil, Light)](docs/screenshots/03_youth_page/02_youth_ta_light_kural_391.png)<br><sub>Youth Hub Kural #391 (Tamil, Light)</sub> |
| ![Youth Hub Kural #391 (English, Dark)](docs/screenshots/03_youth_page/03_youth_en_dark_kural_391.png)<br><sub>Youth Hub Kural #391 (English, Dark)</sub> | ![Youth Hub Kural #391 (English, Light)](docs/screenshots/03_youth_page/04_youth_en_light_kural_391.png)<br><sub>Youth Hub Kural #391 (English, Light)</sub> |
| ![Youth Kural #423 & 0.75x Speed](docs/screenshots/03_youth_page/05_youth_ta_dark_kural_423_speed_075.png)<br><sub>Youth Kural #423 & 0.75x Speed</sub> | ![Youth Daily Quiz Modal (Tamil, Dark)](docs/screenshots/03_youth_page/06_youth_ta_dark_quiz_modal.png)<br><sub>Youth Daily Quiz Modal (Tamil, Dark)</sub> |
| ![Youth Quiz Answered (English, Light)](docs/screenshots/03_youth_page/07_youth_en_light_quiz_answered.png)<br><sub>Youth Quiz Answered (English, Light)</sub> | ![Youth Deep Dive Modal (Tamil, Dark)](docs/screenshots/03_youth_page/08_youth_ta_dark_deep_dive.png)<br><sub>Youth Deep Dive Modal (Tamil, Dark)</sub> |
| ![Youth Deep Dive Modal (English, Light)](docs/screenshots/03_youth_page/09_youth_en_light_deep_dive.png)<br><sub>Youth Deep Dive Modal (English, Light)</sub> | |

</details>

<details>
<summary><strong>Adult Scholarly Mode</strong> — <code>04_adult_page/</code> (16 screenshots)</summary>

| | |
| :---: | :---: |
| ![Adult Scholarly Mode Kural #50 (Tamil, Dark)](docs/screenshots/04_adult_page/01_adult_ta_dark_default.png)<br><sub>Adult Scholarly Mode Kural #50 (Tamil, Dark)</sub> | ![Adult Scholarly Mode Kural #50 (Tamil, Light)](docs/screenshots/04_adult_page/02_adult_ta_light_default.png)<br><sub>Adult Scholarly Mode Kural #50 (Tamil, Light)</sub> |
| ![Adult Scholarly Mode Kural #50 (English, Dark)](docs/screenshots/04_adult_page/03_adult_en_dark_default.png)<br><sub>Adult Scholarly Mode Kural #50 (English, Dark)</sub> | ![Adult Scholarly Mode Kural #50 (English, Light)](docs/screenshots/04_adult_page/04_adult_en_light_default.png)<br><sub>Adult Scholarly Mode Kural #50 (English, Light)</sub> |
| ![Adult Scholar Tab: Mu.Va. (Tamil)](docs/screenshots/04_adult_page/05_adult_ta_dark_scholar_mu_va.png)<br><sub>Adult Scholar Tab: Mu.Va. (Tamil)</sub> | ![Adult Scholar Tab: Mu.Va. (English)](docs/screenshots/04_adult_page/06_adult_en_light_scholar_mu_va.png)<br><sub>Adult Scholar Tab: Mu.Va. (English)</sub> |
| ![Adult Scholar Tab: Solomon Pappaiya (Tamil)](docs/screenshots/04_adult_page/07_adult_ta_dark_scholar_solomon.png)<br><sub>Adult Scholar Tab: Solomon Pappaiya (Tamil)</sub> | ![Adult Scholar Tab: Solomon Pappaiya (English)](docs/screenshots/04_adult_page/08_adult_en_light_scholar_solomon.png)<br><sub>Adult Scholar Tab: Solomon Pappaiya (English)</sub> |
| ![Adult Scholar Tab: Kalaignar (Tamil)](docs/screenshots/04_adult_page/09_adult_ta_dark_scholar_kalaignar.png)<br><sub>Adult Scholar Tab: Kalaignar (Tamil)</sub> | ![Adult Scholar Tab: Kalaignar (English)](docs/screenshots/04_adult_page/10_adult_en_light_scholar_kalaignar.png)<br><sub>Adult Scholar Tab: Kalaignar (English)</sub> |
| ![Adult Scholar Tab: Parimelazhagar (Tamil)](docs/screenshots/04_adult_page/11_adult_ta_dark_scholar_parimel.png)<br><sub>Adult Scholar Tab: Parimelazhagar (Tamil)</sub> | ![Adult Scholar Tab: Parimelazhagar (English)](docs/screenshots/04_adult_page/12_adult_en_light_scholar_parimel.png)<br><sub>Adult Scholar Tab: Parimelazhagar (English)</sub> |
| ![Adult Scholar Tab: English Translation (Tamil)](docs/screenshots/04_adult_page/13_adult_ta_dark_scholar_english.png)<br><sub>Adult Scholar Tab: English Translation (Tamil)</sub> | ![Adult Scholar Tab: English Translation (English)](docs/screenshots/04_adult_page/14_adult_en_light_scholar_english.png)<br><sub>Adult Scholar Tab: English Translation (English)</sub> |
| ![Adult Saved Kurals Populated (3 Bookmarks, 1.25x)](docs/screenshots/04_adult_page/15_adult_ta_dark_bookmarks_populated.png)<br><sub>Adult Saved Kurals Populated (3 Bookmarks, 1.25x)</sub> | ![Adult Saved Kurals Populated (English, Light)](docs/screenshots/04_adult_page/16_adult_en_light_bookmarks_populated.png)<br><sub>Adult Saved Kurals Populated (English, Light)</sub> |

</details>

<details>
<summary><strong>Modals & Divisions Browser</strong> — <code>05_modals_and_browsers/</code> (16 screenshots)</summary>

| | |
| :---: | :---: |
| ![Search Modal Initial (Tamil, Dark)](docs/screenshots/05_modals_and_browsers/01_search_ta_dark_empty.png)<br><sub>Search Modal Initial (Tamil, Dark)</sub> | ![Search Modal Initial (Tamil, Light)](docs/screenshots/05_modals_and_browsers/02_search_ta_light_empty.png)<br><sub>Search Modal Initial (Tamil, Light)</sub> |
| ![Search Modal Initial (English, Dark)](docs/screenshots/05_modals_and_browsers/03_search_en_dark_empty.png)<br><sub>Search Modal Initial (English, Dark)</sub> | ![Search Modal Initial (English, Light)](docs/screenshots/05_modals_and_browsers/04_search_en_light_empty.png)<br><sub>Search Modal Initial (English, Light)</sub> |
| ![Search Results: 'அன்பு' (Tamil)](docs/screenshots/05_modals_and_browsers/05_search_ta_dark_query_anbu.png)<br><sub>Search Results: 'அன்பு' (Tamil)</sub> | ![Search Results: 'love' (English)](docs/screenshots/05_modals_and_browsers/06_search_en_light_query_love.png)<br><sub>Search Results: 'love' (English)</sub> |
| ![Search Exact Kural Number: 46](docs/screenshots/05_modals_and_browsers/07_search_en_dark_exact_46.png)<br><sub>Search Exact Kural Number: 46</sub> | ![Search Out-of-Range / No Results: 9999](docs/screenshots/05_modals_and_browsers/08_search_ta_dark_invalid_9999.png)<br><sub>Search Out-of-Range / No Results: 9999</sub> |
| ![Paals / Divisions Overview (Tamil, Dark)](docs/screenshots/05_modals_and_browsers/09_browser_ta_dark_divisions.png)<br><sub>Paals / Divisions Overview (Tamil, Dark)</sub> | ![Paals / Divisions Overview (Tamil, Light)](docs/screenshots/05_modals_and_browsers/10_browser_ta_light_divisions.png)<br><sub>Paals / Divisions Overview (Tamil, Light)</sub> |
| ![Paals / Divisions Overview (English, Dark)](docs/screenshots/05_modals_and_browsers/11_browser_en_dark_divisions.png)<br><sub>Paals / Divisions Overview (English, Dark)</sub> | ![Paals / Divisions Overview (English, Light)](docs/screenshots/05_modals_and_browsers/12_browser_en_light_divisions.png)<br><sub>Paals / Divisions Overview (English, Light)</sub> |
| ![Divisions Drill-Down: Aram Chapters (Tamil)](docs/screenshots/05_modals_and_browsers/13_browser_ta_dark_chapters.png)<br><sub>Divisions Drill-Down: Aram Chapters (Tamil)</sub> | ![Divisions Drill-Down: Chapter Kurals (Tamil)](docs/screenshots/05_modals_and_browsers/14_browser_ta_dark_kurals_list.png)<br><sub>Divisions Drill-Down: Chapter Kurals (Tamil)</sub> |
| ![Divisions Drill-Down: Chapter Kurals (English)](docs/screenshots/05_modals_and_browsers/15_browser_en_light_kurals_list.png)<br><sub>Divisions Drill-Down: Chapter Kurals (English)</sub> | ![Divisions Drill-Down: Virtue Chapters (English)](docs/screenshots/05_modals_and_browsers/16_browser_en_light_chapters.png)<br><sub>Divisions Drill-Down: Virtue Chapters (English)</sub> |

</details>

<details>
<summary><strong>Ask Valluvar AI Chat</strong> — <code>06_ask_ai_chat/</code> (13 screenshots)</summary>

| | |
| :---: | :---: |
| ![Ask Valluvar AI Initial Empty (Tamil, Dark)](docs/screenshots/06_ask_ai_chat/01_aichat_ta_dark_empty.png)<br><sub>Ask Valluvar AI Initial Empty (Tamil, Dark)</sub> | ![Ask Valluvar AI Initial Empty (Tamil, Light)](docs/screenshots/06_ask_ai_chat/02_aichat_ta_light_empty.png)<br><sub>Ask Valluvar AI Initial Empty (Tamil, Light)</sub> |
| ![Ask Valluvar AI Initial Empty (English, Dark)](docs/screenshots/06_ask_ai_chat/03_aichat_en_dark_empty.png)<br><sub>Ask Valluvar AI Initial Empty (English, Dark)</sub> | ![Ask Valluvar AI Initial Empty (English, Light)](docs/screenshots/06_ask_ai_chat/04_aichat_en_light_empty.png)<br><sub>Ask Valluvar AI Initial Empty (English, Light)</sub> |
| ![Ask Valluvar AI Live Reply #46 (English, Dark)](docs/screenshots/06_ask_ai_chat/05_aichat_en_dark_answer_kural_46.png)<br><sub>Ask Valluvar AI Live Reply #46 (English, Dark)</sub> | ![Ask Valluvar AI Live Reply #46 (English, Light)](docs/screenshots/06_ask_ai_chat/06_aichat_en_light_answer_kural_46.png)<br><sub>Ask Valluvar AI Live Reply #46 (English, Light)</sub> |
| ![Ask Valluvar AI Live Reply #46 (Tamil, Dark)](docs/screenshots/06_ask_ai_chat/07_aichat_ta_dark_answer_kural_46.png)<br><sub>Ask Valluvar AI Live Reply #46 (Tamil, Dark)</sub> | ![Ask Valluvar AI — Kids Mode Variant (Tamil)](docs/screenshots/06_ask_ai_chat/08_aichat_ta_dark_kids_variant.png)<br><sub>Ask Valluvar AI — Kids Mode Variant (Tamil)</sub> |
| ![Ask Valluvar AI — Youth Mode Variant (English)](docs/screenshots/06_ask_ai_chat/09_aichat_en_light_youth_variant.png)<br><sub>Ask Valluvar AI — Youth Mode Variant (English)</sub> | ![Ask Valluvar AI Error / Offline Fallback Notice (Tamil, Dark)](docs/screenshots/06_ask_ai_chat/10_aichat_ta_dark_error_fallback.png)<br><sub>Ask Valluvar AI Error / Offline Fallback Notice (Tamil, Dark)</sub> |
| ![Ask Valluvar AI Error / Offline Fallback Notice (English, Dark)](docs/screenshots/06_ask_ai_chat/11_aichat_en_dark_error_fallback.png)<br><sub>Ask Valluvar AI Error / Offline Fallback Notice (English, Dark)</sub> | ![Ask Valluvar AI Active Generation Stage (Tamil, Dark)](docs/screenshots/06_ask_ai_chat/12_aichat_ta_dark_streaming_stage.png)<br><sub>Ask Valluvar AI Active Generation Stage (Tamil, Dark)</sub> |
| ![Ask Valluvar AI Multi-Turn & Replay Exchange Bar (English, Light)](docs/screenshots/06_ask_ai_chat/13_aichat_en_light_multiturn_replay.png)<br><sub>Ask Valluvar AI Multi-Turn & Replay Exchange Bar (English, Light)</sub> | |

</details>

<details>
<summary><strong>Recitation Practice</strong> — <code>07_practice_page/</code> (29 screenshots)</summary>

| | |
| :---: | :---: |
| ![Practice Stage 1 Choose Kural — Gopuram Hero (Tamil, Dark)](docs/screenshots/07_practice_page/01_practice_ta_dark_stage1_choose.png)<br><sub>Practice Stage 1 Choose Kural — Gopuram Hero (Tamil, Dark)</sub> | ![Practice Stage 1 Choose Kural — Kalvettu Hero (Tamil, Light)](docs/screenshots/07_practice_page/02_practice_ta_light_stage1_choose.png)<br><sub>Practice Stage 1 Choose Kural — Kalvettu Hero (Tamil, Light)</sub> |
| ![Practice Stage 1 Choose Kural — Recite: English (Dark)](docs/screenshots/07_practice_page/03_practice_en_dark_stage1_choose_en_recite.png)<br><sub>Practice Stage 1 Choose Kural — Recite: English (Dark)</sub> | ![Practice Stage 1 Choose Kural — Recite: English (Light)](docs/screenshots/07_practice_page/04_practice_en_light_stage1_choose_en_recite.png)<br><sub>Practice Stage 1 Choose Kural — Recite: English (Light)</sub> |
| ![Practice EN Mode — Recite: Tamil Verse Toggle](docs/screenshots/07_practice_page/05_practice_en_light_stage1_recite_tamil_toggle.png)<br><sub>Practice EN Mode — Recite: Tamil Verse Toggle</sub> | ![Practice Stage 2 Recite — Listening (Tamil, Dark)](docs/screenshots/07_practice_page/06_practice_ta_dark_stage2_recite.png)<br><sub>Practice Stage 2 Recite — Listening (Tamil, Dark)</sub> |
| ![Practice Stage 2 Recite — Listening (Tamil, Light)](docs/screenshots/07_practice_page/07_practice_ta_light_stage2_recite.png)<br><sub>Practice Stage 2 Recite — Listening (Tamil, Light)</sub> | ![Practice Stage 2 Recite — EN Couplet (English, Dark)](docs/screenshots/07_practice_page/08_practice_en_dark_stage2_recite_en.png)<br><sub>Practice Stage 2 Recite — EN Couplet (English, Dark)</sub> |
| ![Practice Stage 2 Recite — TA Couplet Toggle (English, Light)](docs/screenshots/07_practice_page/09_practice_en_light_stage2_recite_ta_toggle.png)<br><sub>Practice Stage 2 Recite — TA Couplet Toggle (English, Light)</sub> | ![Practice Stage 3 Kids Correct Feedback + Tell Story (TA, dark)](docs/screenshots/07_practice_page/10_practice_ta_dark_kids_correct.png)<br><sub>Practice Stage 3 Kids Correct Feedback + Tell Story (TA, dark)</sub> |
| ![Practice Stage 3 Kids Correct Feedback + Tell Story (TA, light)](docs/screenshots/07_practice_page/11_practice_ta_light_kids_correct.png)<br><sub>Practice Stage 3 Kids Correct Feedback + Tell Story (TA, light)</sub> | ![Practice Stage 3 Kids Correct Feedback + Tell Story (EN, dark)](docs/screenshots/07_practice_page/12_practice_en_dark_kids_correct.png)<br><sub>Practice Stage 3 Kids Correct Feedback + Tell Story (EN, dark)</sub> |
| ![Practice Stage 3 Kids Correct Feedback + Tell Story (EN, light)](docs/screenshots/07_practice_page/13_practice_en_light_kids_correct.png)<br><sub>Practice Stage 3 Kids Correct Feedback + Tell Story (EN, light)</sub> | ![Practice Stage 3 Adult Correct — No Tell Story (Tamil, Dark)](docs/screenshots/07_practice_page/14_practice_ta_dark_adult_correct.png)<br><sub>Practice Stage 3 Adult Correct — No Tell Story (Tamil, Dark)</sub> |
| ![Practice Stage 3 Youth Correct — No Tell Story (English, Light)](docs/screenshots/07_practice_page/15_practice_en_light_youth_correct.png)<br><sub>Practice Stage 3 Youth Correct — No Tell Story (English, Light)</sub> | ![Practice Stage 3 Kids Wrong/Missing Diff + Tell Story (TA, dark)](docs/screenshots/07_practice_page/16_practice_ta_dark_kids_wrong_missing.png)<br><sub>Practice Stage 3 Kids Wrong/Missing Diff + Tell Story (TA, dark)</sub> |
| ![Practice Stage 3 Kids Wrong/Missing Diff + Tell Story (TA, light)](docs/screenshots/07_practice_page/17_practice_ta_light_kids_wrong_missing.png)<br><sub>Practice Stage 3 Kids Wrong/Missing Diff + Tell Story (TA, light)</sub> | ![Practice Stage 3 Kids Wrong/Missing Diff + Tell Story (EN, dark)](docs/screenshots/07_practice_page/18_practice_en_dark_kids_wrong_missing.png)<br><sub>Practice Stage 3 Kids Wrong/Missing Diff + Tell Story (EN, dark)</sub> |
| ![Practice Stage 3 Kids Wrong/Missing Diff + Tell Story (EN, light)](docs/screenshots/07_practice_page/19_practice_en_light_kids_wrong_missing.png)<br><sub>Practice Stage 3 Kids Wrong/Missing Diff + Tell Story (EN, light)</sub> | ![Practice Stage 3 Adult Wrong/Missing — No Tell Story (Tamil, Dark)](docs/screenshots/07_practice_page/20_practice_ta_dark_adult_wrong_missing.png)<br><sub>Practice Stage 3 Adult Wrong/Missing — No Tell Story (Tamil, Dark)</sub> |
| ![Practice Stage 3 Youth Wrong/Missing — No Tell Story (English, Light)](docs/screenshots/07_practice_page/21_practice_en_light_youth_wrong_missing.png)<br><sub>Practice Stage 3 Youth Wrong/Missing — No Tell Story (English, Light)</sub> | ![Practice Kids Kutty Story Opened (TA, dark)](docs/screenshots/07_practice_page/22_practice_ta_dark_kids_story_open.png)<br><sub>Practice Kids Kutty Story Opened (TA, dark)</sub> |
| ![Practice Kids Kutty Story Opened (TA, light)](docs/screenshots/07_practice_page/23_practice_ta_light_kids_story_open.png)<br><sub>Practice Kids Kutty Story Opened (TA, light)</sub> | ![Practice Kids Kutty Story Opened (EN, dark)](docs/screenshots/07_practice_page/24_practice_en_dark_kids_story_open.png)<br><sub>Practice Kids Kutty Story Opened (EN, dark)</sub> |
| ![Practice Kids Kutty Story Opened (EN, light)](docs/screenshots/07_practice_page/25_practice_en_light_kids_story_open.png)<br><sub>Practice Kids Kutty Story Opened (EN, light)</sub> | ![Practice Stage 4 Ask Another 2-Button End Bar (TA, dark)](docs/screenshots/07_practice_page/26_practice_ta_dark_stage4_another.png)<br><sub>Practice Stage 4 Ask Another 2-Button End Bar (TA, dark)</sub> |
| ![Practice Stage 4 Ask Another 2-Button End Bar (TA, light)](docs/screenshots/07_practice_page/27_practice_ta_light_stage4_another.png)<br><sub>Practice Stage 4 Ask Another 2-Button End Bar (TA, light)</sub> | ![Practice Stage 4 Ask Another 2-Button End Bar (EN, dark)](docs/screenshots/07_practice_page/28_practice_en_dark_stage4_another.png)<br><sub>Practice Stage 4 Ask Another 2-Button End Bar (EN, dark)</sub> |
| ![Practice Stage 4 Ask Another 2-Button End Bar (EN, light)](docs/screenshots/07_practice_page/29_practice_en_light_stage4_another.png)<br><sub>Practice Stage 4 Ask Another 2-Button End Bar (EN, light)</sub> | |

</details>

<details>
<summary><strong>Voice HUD, Toasts & States</strong> — <code>08_hud_toasts_and_states/</code> (10 screenshots)</summary>

| | |
| :---: | :---: |
| ![Voice HUD — Listening (Tamil, Dark)](docs/screenshots/08_hud_toasts_and_states/01_hud_ta_dark_listening.png)<br><sub>Voice HUD — Listening (Tamil, Dark)</sub> | ![Voice HUD — Capturing Speech (Tamil, Light)](docs/screenshots/08_hud_toasts_and_states/02_hud_ta_light_capturing.png)<br><sub>Voice HUD — Capturing Speech (Tamil, Light)</sub> |
| ![Voice HUD — Processing / Thinking (English, Dark)](docs/screenshots/08_hud_toasts_and_states/03_hud_en_dark_processing.png)<br><sub>Voice HUD — Processing / Thinking (English, Dark)</sub> | ![Voice HUD — Listening (English, Light)](docs/screenshots/08_hud_toasts_and_states/04_hud_en_light_listening.png)<br><sub>Voice HUD — Listening (English, Light)</sub> |
| ![Toast Banner — Success / Bookmark Saved (Tamil, Dark)](docs/screenshots/08_hud_toasts_and_states/05_toast_ta_dark_bookmark_saved.png)<br><sub>Toast Banner — Success / Bookmark Saved (Tamil, Dark)</sub> | ![Toast Banner — No Speech Heard Error (Tamil, Dark)](docs/screenshots/08_hud_toasts_and_states/06_toast_ta_dark_no_speech_warning.png)<br><sub>Toast Banner — No Speech Heard Error (Tamil, Dark)</sub> |
| ![Toast Banner — Success / Bookmark Saved (English, Light)](docs/screenshots/08_hud_toasts_and_states/07_toast_en_light_bookmark_saved.png)<br><sub>Toast Banner — Success / Bookmark Saved (English, Light)</sub> | ![Toast Banner — No Speech Heard Error (English, Dark)](docs/screenshots/08_hud_toasts_and_states/08_toast_en_dark_no_speech_warning.png)<br><sub>Toast Banner — No Speech Heard Error (English, Dark)</sub> |
| ![Audio Playing / Speaking Active Button State (Tamil, Dark)](docs/screenshots/08_hud_toasts_and_states/09_state_ta_dark_speaking_active.png)<br><sub>Audio Playing / Speaking Active Button State (Tamil, Dark)</sub> | ![Audio Muted Dock State (English, Light)](docs/screenshots/08_hud_toasts_and_states/10_state_en_light_audio_muted.png)<br><sub>Audio Muted Dock State (English, Light)</sub> |

</details>

---
## Workspace Architecture (8 Crates)

| Crate | Responsibility |
| :--- | :--- |
| `crates/kural-core` | Shared domain models, `AppConfig` loader, `BackendCommand` / `UiSnapshot` / `UiTransientEvent` contracts |
| `crates/kural-db` | Read-only SQLite Kural/KB/FTS5 + cosine vector store (`?mode=ro&immutable=1`) and `UserStateStore` (`data/user_state.db`) |
| `crates/kural-enricher` | Offline corpus validation, Tamil morphological search normalization, seed/export utilities |
| `crates/kural-audio` | Dedicated OS-thread `cpal` full-duplex audio actor, 16 kHz linear resampler, Silero VAD (`silero-vad-rs`), earcon mixer, TTS playback queue (`0.75x` / `1.0x` / `1.25x`), and USB/I2S hot-plug watchdog |
| `crates/kural-ai` | `sherpa-rs` English + Tamil STT, Piper VITS INT8 EN/TA TTS, `model2vec-rs` INT8 semantic explainer (`0.53 ms` mean) + OOS bilingual guardrails, and pure-Rust DSP + 5-class vocal-tract age classifier |
| `crates/kural-voice-cmd` | Offline bilingual (`en`/`ta`) touch-free voice command router & slot extractor |
| `crates/kural-backend` | Supervised `BackendController` & `BackendHandle` with `(voice_session_id, nav_epoch)` + `search_epoch` cancellation and unified touch/voice dispatch |
| `crates/kural-app` | 100% pure-Rust `dioxus-desktop` UI wiring all 16 screens (Start, Kids, Youth, Adult, modals, Voice HUD) and self-contained offline `.woff2` + SVG/PNG assets |

---

## Requirements

- **Rust**: `rustc >= 1.89.0` (Edition `2024`, configured via `rust-toolchain.toml`)
- **Linux system libraries**:
  - `build-essential`, `cmake`, `pkg-config`
  - `libasound2-dev` (ALSA)
  - `libwebkit2gtk-4.1-dev` (minimum **WebKitGTK 4.1**), `libgtk-3-dev` (Dioxus WebKitGTK desktop shell)
  - `libonig-dev` (required for `model2vec-rs` `onig` regex support)
  - `espeak-ng` (Piper TTS phonemization & offline TTS fallback), `fonts-noto-core`
  - Raspberry Pi kiosk only: `cage`, `alsa-utils`, `libinput-tools`

> **Important Build Path Note (`tikv-jemalloc-sys`)**  
> If your workspace directory path contains spaces (such as `.../Fun Project/Thiruvalluvar Ai/...`), always use a space-free `CARGO_TARGET_DIR` (configured automatically via `.cargo/config.toml` to `/tmp/kural-build`) so `tikv-jemalloc-sys` `./configure` succeeds cleanly.

---

## Quick Start (Linux Desktop)

```bash
git clone https://github.com/ashwin20051222/Thiruvaluvar-AI.git
cd Thiruvaluvar-AI

# 1. Download offline speech + embedding models (<= 350 MB total)
./scripts/download_fast_models.sh

# 2. Check workspace build & tests
export CARGO_TARGET_DIR=/tmp/kural-build
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# 3. Run in Desktop mode (1280x720)
cargo run --release --bin kural-app -- --config config.toml

# 4. Run exact Raspberry Pi LCD previews on your laptop:
cargo run --release --bin kural-app -- --config config.toml --pi7-preview     # 7" Standard (800x480)
cargo run --release --bin kural-app -- --config config.toml --pi7-hd-preview  # 7" HD (1024x600)
cargo run --release --bin kural-app -- --config config.toml --pi-preview      # 3.5" LCD (480x320)
```

---

### Graceful Offline Degradation

Optional model assets under `models/` are not required to launch or browse the 1,330 Kurals, commentaries, quizzes, and stories. When optional models are absent on disk, the backend automatically degrades to deterministic local fallbacks, emits a startup `InfoToast` notification, and records the active state in `SystemHealth.degraded_reason`:

| Missing Asset | Fallback Behavior |
| :--- | :--- |
| `models/embeddings` | Falls back to SQLite **FTS5-only** full-text search (disables INT8 semantic vector ranking) |
| `models/vad/silero_vad.onnx` | Falls back to pure-Rust **`EnergyZcrVad`** energy/zero-crossing-rate voice activity detection |
| Piper VITS ONNX TTS models (`models/tts/...`) | Falls back to **`espeak-ng`** offline speech synthesis |
| STT models (`models/stt/...`) | App continues in **touch/text-only** operation without speech recognition |

---

## CLI Utilities

- **GUI App (`thiruvalluvar-ai` / `kural-app`)**:
  ```text
  thiruvalluvar-ai [--config PATH] [--pi-preview | --pi7-preview | --pi7-hd-preview | --kiosk] [--verify-layout] [--version]
  ```
- **Seed Database Builder (`seed_db`, feature `cli` in `kural-db`)**:
  Build `data/thirukkural.db` from canonical/enriched sources:
  ```bash
  cargo run --release -p kural-db --features cli --bin seed_db -- --strict
  ```
- **Database & Vector CLI (`kural_cli`, feature `cli` in `kural-db`)**:
  ```bash
  cargo run --release -p kural-db --features cli --bin kural_cli -- --db data/thirukkural.db stats
  cargo run --release -p kural-db --features cli --bin kural_cli -- --db data/thirukkural.db get 1
  cargo run --release -p kural-db --features cli --bin kural_cli -- --db data/thirukkural.db search "friendship"
  ```
- **Embedding Indexer (`index_embeddings`, feature `cli` in `kural-db`)**:
  ```bash
  cargo run --release -p kural-db --features cli --bin index_embeddings -- --db data/thirukkural.db --models-dir models/embeddings
  ```
- **Audio Hardware Diagnostic (`audio_test`, feature `cli` in `kural-audio`)**:
  ```bash
  cargo run --release -p kural-audio --features cli --bin audio_test -- --list
  cargo run --release -p kural-audio --features cli --bin audio_test -- --config config.toml
  ```
- **Speech & AI Diagnostic (`ai_cli`, feature `cli` in `kural-ai`)**:
  ```bash
  cargo run --release -p kural-ai --features cli --bin ai_cli -- benchmark --config config.toml
  ```

---

## Native Linux Desktop & Raspberry Pi Packages

Build native `.deb` (Ubuntu/Debian/Raspberry Pi OS) and `.pkg.tar.zst` (Arch Linux) packages into `dist/packages/` (pure Rust + standard Linux tools, zero Python):

```bash
export CARGO_TARGET_DIR=/tmp/kural-build
export CARGO_INCREMENTAL=0
./scripts/build_all_packages.sh
```

Each package installs:
- Binaries: `/usr/bin/thiruvalluvar-ai` (symlinked at `/usr/bin/kural-app`), `/usr/bin/thiruvalluvar-ai-audio-test`, `/usr/bin/thiruvalluvar-ai-cli`, `/usr/bin/kural-cli`, `/usr/bin/thiruvalluvar-ai-index-embeddings`
- Read-only data & config: `/usr/share/thiruvalluvar-ai/{data/thirukkural.db,config.toml,scripts/download_fast_models.sh}` (user state is automatically stored in `$XDG_DATA_HOME/thiruvalluvar-ai/user_state.db`)
- Desktop launcher, hicolor medallion icons (`32×32`–`512×512`), and systemd kiosk service (`thiruvalluvar-ai-kiosk.service`)

### One-Command Installation

- **Ubuntu / Debian (`amd64`)**:
  ```bash
  sudo apt install ./dist/packages/thiruvalluvar-ai_0.1.0_amd64.deb
  ```
- **Raspberry Pi OS 64-bit (`arm64` / `aarch64`)**:
  ```bash
  ./packaging/linux/build_deb.sh --arch arm64 --build && sudo apt install ./dist/packages/thiruvalluvar-ai_0.1.0_arm64.deb
  ```
- **Arch Linux (`x86_64` / `aarch64`)**:
  ```bash
  sudo pacman -U ./dist/packages/thiruvalluvar-ai-0.1.0-1-$(uname -m).pkg.tar.zst
  ```

To fetch optional offline voice & semantic models (`< 350 MB`) system-wide after installing:

```bash
sudo MODELS_DIR=/usr/share/thiruvalluvar-ai/models /usr/share/thiruvalluvar-ai/scripts/download_fast_models.sh
```

### Updating an Installed Desktop / Raspberry Pi Package

Rebuild packages, upgrade the installed Arch (`.pkg.tar.zst`) or Debian / Ubuntu / Raspberry Pi OS (`.deb`) package, patch `/usr/share/thiruvalluvar-ai/models/tts/ta` metadata, re-index embeddings (`--models-dir /usr/share/thiruvalluvar-ai/models/embeddings`), and verify TTS (`--tts-check --models-dir /usr/share/thiruvalluvar-ai/models`) in one command:

```bash
./scripts/update_installed_app.sh
```

To install the latest prebuilt package in `dist/packages/` without recompiling first:

```bash
./scripts/update_installed_app.sh --skip-build
```

---

## Raspberry Pi 4B Kiosk Deployment

Full ARM64 setup, tri-display responsiveness (`3.5"` `480×320`, `7"` `800×480` & `1024×600`), DRM/KMS + `libinput` touch calibration, ALSA mic/speaker tuning, and `systemd` + `cage` deployment instructions are documented in [`docs/PI_DEPLOYMENT_GUIDE.md`](docs/PI_DEPLOYMENT_GUIDE.md).

