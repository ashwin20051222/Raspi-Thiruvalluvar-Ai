# Raspi Thiruvalluvar — Desktop Screenshot Index (`1280×720`)

Comprehensive screenshot catalog covering every desktop screen, age mode, scholar tab, modal, browser drill-down, Practice stage/branch, Voice HUD state, toast, theme (`dark` & `light`), and language (`ta` & `en`).

## Summary

- **Total screenshots:** `110` (`live-app`: `70`, `state-rendered`: `40`)
- **Resolution:** `1280×720` (native desktop layout, verified non-blank on all PNGs)
- **Languages:** Tamil (`ta`): `55` • English (`en`): `55`
- **Themes:** Dark (`dark`): `60` • Light (`light`): `50`
- **Live binary used:** `/var/tmp/kural-build/release/raspi-thiruvalluvar` (via `Xvfb :99` / `:98` and `--e2e-port`)
- **State-rendered source:** Playwright Chromium rendering the exact `crates/kural-app/assets/{app.css,fonts.css}`, exact real component DOM from `crates/kural-app/src/components/*.rs`, real `assets/practice/` media, and real rows from `data/thirukkural.db`

### Folder Breakdown

| Folder | Count |
| --- | ---: |
| `01_start_home/` | 6 |
| `02_kids_page/` | 11 |
| `03_youth_page/` | 9 |
| `04_adult_page/` | 16 |
| `05_modals_and_browsers/` | 16 |
| `06_ask_ai_chat/` | 13 |
| `07_practice_page/` | 29 |
| `08_hud_toasts_and_states/` | 10 |

### Inventory Notes & Live Observations

- **No separate Settings / About / Help / Shortcuts modal:** `ModalKind` in `crates/kural-core` contains 6 variants (`Search { Query }`, `Search { Divisions }`, `AiChat`, `KidsStory`, `KidsWordGame`, `YouthQuiz`, `YouthDeepDive`). Theme, language, speed, and mute live directly in the header/dock and are captured across folders.
- **Live AI Markdown Observation:** In `06_ask_ai_chat/07_aichat_ta_dark_answer_kural_46.png` (`live-app`), the live Tamil Qwen3.5-2B response rendered literal `**...**` markdown asterisks in the plain-text answer paragraph. Logged here for awareness only (no app code modified).

## Full Screenshot Table

| # | Folder / Filename | Language | Theme | Page / Feature | Capture Source | Resolution | Size |
| ---: | --- | :---: | :---: | --- | :---: | :---: | ---: |
| 1 | `01_start_home/01_start_ta_dark_home.png` | `ta` | `dark` | Start / Home Screen (Tamil, Dark) | `live-app` | `1280x720` | 153.6 KB |
| 2 | `01_start_home/02_start_ta_light_home.png` | `ta` | `light` | Start / Home Screen (Tamil, Light) | `live-app` | `1280x720` | 160.3 KB |
| 3 | `01_start_home/03_start_en_dark_home.png` | `en` | `dark` | Start / Home Screen (English, Dark) | `live-app` | `1280x720` | 118.6 KB |
| 4 | `01_start_home/04_start_en_light_home.png` | `en` | `light` | Start / Home Screen (English, Light) | `live-app` | `1280x720` | 124.7 KB |
| 5 | `01_start_home/05_start_ta_dark_voice_hud_listening.png` | `ta` | `dark` | Start Screen with Voice HUD Listening (Tamil, Dark) | `state-rendered` | `1280x720` | 167.9 KB |
| 6 | `01_start_home/06_start_en_light_low_confidence_retry.png` | `en` | `light` | Start Screen Low-Confidence Age Retry Card (English, Light) | `state-rendered` | `1280x720` | 138.8 KB |
| 7 | `02_kids_page/01_kids_ta_dark_kural_1.png` | `ta` | `dark` | Kids Default Kural #1 (Tamil, Dark) | `live-app` | `1280x720` | 152.2 KB |
| 8 | `02_kids_page/02_kids_ta_light_kural_1.png` | `ta` | `light` | Kids Default Kural #1 (Tamil, Light) | `live-app` | `1280x720` | 158.0 KB |
| 9 | `02_kids_page/03_kids_en_dark_kural_1.png` | `en` | `dark` | Kids Default Kural #1 (English, Dark) | `live-app` | `1280x720` | 119.1 KB |
| 10 | `02_kids_page/04_kids_en_light_kural_1.png` | `en` | `light` | Kids Default Kural #1 (English, Light) | `live-app` | `1280x720` | 123.6 KB |
| 11 | `02_kids_page/05_kids_ta_dark_kural_73_speed_125.png` | `ta` | `dark` | Kids Kural #73 Navigation & 1.25x Speed | `live-app` | `1280x720` | 161.8 KB |
| 12 | `02_kids_page/06_kids_ta_dark_meaning_page2.png` | `ta` | `dark` | Kids Meaning Card Page 2/2 | `live-app` | `1280x720` | 161.7 KB |
| 13 | `02_kids_page/07_kids_ta_dark_story_modal.png` | `ta` | `dark` | Kids Story Modal (Tamil, Dark) | `live-app` | `1280x720` | 125.5 KB |
| 14 | `02_kids_page/08_kids_en_light_story_modal.png` | `en` | `light` | Kids Story Modal (English, Light) | `live-app` | `1280x720` | 111.6 KB |
| 15 | `02_kids_page/09_kids_ta_dark_word_game.png` | `ta` | `dark` | Kids Word Fill Game (Tamil, Dark) | `live-app` | `1280x720` | 119.7 KB |
| 16 | `02_kids_page/10_kids_en_light_word_game_answered.png` | `en` | `light` | Kids Word Fill Game Answered (English, Light) | `live-app` | `1280x720` | 128.6 KB |
| 17 | `02_kids_page/11_kids_en_dark_muted_dock.png` | `en` | `dark` | Kids Audio Muted Dock State | `live-app` | `1280x720` | 119.0 KB |
| 18 | `03_youth_page/01_youth_ta_dark_kural_391.png` | `ta` | `dark` | Youth Hub Kural #391 (Tamil, Dark) | `live-app` | `1280x720` | 179.9 KB |
| 19 | `03_youth_page/02_youth_ta_light_kural_391.png` | `ta` | `light` | Youth Hub Kural #391 (Tamil, Light) | `live-app` | `1280x720` | 156.6 KB |
| 20 | `03_youth_page/03_youth_en_dark_kural_391.png` | `en` | `dark` | Youth Hub Kural #391 (English, Dark) | `live-app` | `1280x720` | 147.8 KB |
| 21 | `03_youth_page/04_youth_en_light_kural_391.png` | `en` | `light` | Youth Hub Kural #391 (English, Light) | `live-app` | `1280x720` | 122.8 KB |
| 22 | `03_youth_page/05_youth_ta_dark_kural_423_speed_075.png` | `ta` | `dark` | Youth Kural #423 & 0.75x Speed | `live-app` | `1280x720` | 184.8 KB |
| 23 | `03_youth_page/06_youth_ta_dark_quiz_modal.png` | `ta` | `dark` | Youth Daily Quiz Modal (Tamil, Dark) | `live-app` | `1280x720` | 185.1 KB |
| 24 | `03_youth_page/07_youth_en_light_quiz_answered.png` | `en` | `light` | Youth Quiz Answered (English, Light) | `live-app` | `1280x720` | 134.0 KB |
| 25 | `03_youth_page/08_youth_ta_dark_deep_dive.png` | `ta` | `dark` | Youth Deep Dive Modal (Tamil, Dark) | `live-app` | `1280x720` | 157.1 KB |
| 26 | `03_youth_page/09_youth_en_light_deep_dive.png` | `en` | `light` | Youth Deep Dive Modal (English, Light) | `live-app` | `1280x720` | 129.0 KB |
| 27 | `04_adult_page/01_adult_ta_dark_default.png` | `ta` | `dark` | Adult Scholarly Mode Kural #50 (Tamil, Dark) | `live-app` | `1280x720` | 179.8 KB |
| 28 | `04_adult_page/02_adult_ta_light_default.png` | `ta` | `light` | Adult Scholarly Mode Kural #50 (Tamil, Light) | `live-app` | `1280x720` | 166.5 KB |
| 29 | `04_adult_page/03_adult_en_dark_default.png` | `en` | `dark` | Adult Scholarly Mode Kural #50 (English, Dark) | `live-app` | `1280x720` | 148.6 KB |
| 30 | `04_adult_page/04_adult_en_light_default.png` | `en` | `light` | Adult Scholarly Mode Kural #50 (English, Light) | `live-app` | `1280x720` | 135.4 KB |
| 31 | `04_adult_page/05_adult_ta_dark_scholar_mu_va.png` | `ta` | `dark` | Adult Scholar Tab: Mu.Va. (Tamil) | `live-app` | `1280x720` | 179.8 KB |
| 32 | `04_adult_page/06_adult_en_light_scholar_mu_va.png` | `en` | `light` | Adult Scholar Tab: Mu.Va. (English) | `live-app` | `1280x720` | 135.4 KB |
| 33 | `04_adult_page/07_adult_ta_dark_scholar_solomon.png` | `ta` | `dark` | Adult Scholar Tab: Solomon Pappaiya (Tamil) | `live-app` | `1280x720` | 180.0 KB |
| 34 | `04_adult_page/08_adult_en_light_scholar_solomon.png` | `en` | `light` | Adult Scholar Tab: Solomon Pappaiya (English) | `live-app` | `1280x720` | 135.3 KB |
| 35 | `04_adult_page/09_adult_ta_dark_scholar_kalaignar.png` | `ta` | `dark` | Adult Scholar Tab: Kalaignar (Tamil) | `live-app` | `1280x720` | 188.8 KB |
| 36 | `04_adult_page/10_adult_en_light_scholar_kalaignar.png` | `en` | `light` | Adult Scholar Tab: Kalaignar (English) | `live-app` | `1280x720` | 135.5 KB |
| 37 | `04_adult_page/11_adult_ta_dark_scholar_parimel.png` | `ta` | `dark` | Adult Scholar Tab: Parimelazhagar (Tamil) | `live-app` | `1280x720` | 209.1 KB |
| 38 | `04_adult_page/12_adult_en_light_scholar_parimel.png` | `en` | `light` | Adult Scholar Tab: Parimelazhagar (English) | `live-app` | `1280x720` | 135.5 KB |
| 39 | `04_adult_page/13_adult_ta_dark_scholar_english.png` | `ta` | `dark` | Adult Scholar Tab: English Translation (Tamil) | `live-app` | `1280x720` | 180.7 KB |
| 40 | `04_adult_page/14_adult_en_light_scholar_english.png` | `en` | `light` | Adult Scholar Tab: English Translation (English) | `live-app` | `1280x720` | 135.4 KB |
| 41 | `04_adult_page/15_adult_ta_dark_bookmarks_populated.png` | `ta` | `dark` | Adult Saved Kurals Populated (3 Bookmarks, 1.25x) | `live-app` | `1280x720` | 187.7 KB |
| 42 | `04_adult_page/16_adult_en_light_bookmarks_populated.png` | `en` | `light` | Adult Saved Kurals Populated (English, Light) | `live-app` | `1280x720` | 153.2 KB |
| 43 | `05_modals_and_browsers/01_search_ta_dark_empty.png` | `ta` | `dark` | Search Modal Initial (Tamil, Dark) | `live-app` | `1280x720` | 154.7 KB |
| 44 | `05_modals_and_browsers/02_search_ta_light_empty.png` | `ta` | `light` | Search Modal Initial (Tamil, Light) | `live-app` | `1280x720` | 152.3 KB |
| 45 | `05_modals_and_browsers/03_search_en_dark_empty.png` | `en` | `dark` | Search Modal Initial (English, Dark) | `live-app` | `1280x720` | 141.4 KB |
| 46 | `05_modals_and_browsers/04_search_en_light_empty.png` | `en` | `light` | Search Modal Initial (English, Light) | `live-app` | `1280x720` | 138.6 KB |
| 47 | `05_modals_and_browsers/05_search_ta_dark_query_anbu.png` | `ta` | `dark` | Search Results: 'அன்பு' (Tamil) | `live-app` | `1280x720` | 171.3 KB |
| 48 | `05_modals_and_browsers/06_search_en_light_query_love.png` | `en` | `light` | Search Results: 'love' (English) | `live-app` | `1280x720` | 156.8 KB |
| 49 | `05_modals_and_browsers/07_search_en_dark_exact_46.png` | `en` | `dark` | Search Exact Kural Number: 46 | `live-app` | `1280x720` | 147.3 KB |
| 50 | `05_modals_and_browsers/08_search_ta_dark_invalid_9999.png` | `ta` | `dark` | Search Out-of-Range / No Results: 9999 | `live-app` | `1280x720` | 154.0 KB |
| 51 | `05_modals_and_browsers/09_browser_ta_dark_divisions.png` | `ta` | `dark` | Paals / Divisions Overview (Tamil, Dark) | `live-app` | `1280x720` | 152.7 KB |
| 52 | `05_modals_and_browsers/10_browser_ta_light_divisions.png` | `ta` | `light` | Paals / Divisions Overview (Tamil, Light) | `live-app` | `1280x720` | 150.4 KB |
| 53 | `05_modals_and_browsers/11_browser_en_dark_divisions.png` | `en` | `dark` | Paals / Divisions Overview (English, Dark) | `live-app` | `1280x720` | 141.0 KB |
| 54 | `05_modals_and_browsers/12_browser_en_light_divisions.png` | `en` | `light` | Paals / Divisions Overview (English, Light) | `live-app` | `1280x720` | 139.1 KB |
| 55 | `05_modals_and_browsers/13_browser_ta_dark_chapters.png` | `ta` | `dark` | Divisions Drill-Down: Aram Chapters (Tamil) | `live-app` | `1280x720` | 159.5 KB |
| 56 | `05_modals_and_browsers/14_browser_ta_dark_kurals_list.png` | `ta` | `dark` | Divisions Drill-Down: Chapter Kurals (Tamil) | `live-app` | `1280x720` | 168.0 KB |
| 57 | `05_modals_and_browsers/15_browser_en_light_kurals_list.png` | `en` | `light` | Divisions Drill-Down: Chapter Kurals (English) | `live-app` | `1280x720` | 148.3 KB |
| 58 | `05_modals_and_browsers/16_browser_en_light_chapters.png` | `en` | `light` | Divisions Drill-Down: Virtue Chapters (English) | `live-app` | `1280x720` | 139.5 KB |
| 59 | `06_ask_ai_chat/01_aichat_ta_dark_empty.png` | `ta` | `dark` | Ask Valluvar AI Initial Empty (Tamil, Dark) | `live-app` | `1280x720` | 180.1 KB |
| 60 | `06_ask_ai_chat/02_aichat_ta_light_empty.png` | `ta` | `light` | Ask Valluvar AI Initial Empty (Tamil, Light) | `live-app` | `1280x720` | 177.1 KB |
| 61 | `06_ask_ai_chat/03_aichat_en_dark_empty.png` | `en` | `dark` | Ask Valluvar AI Initial Empty (English, Dark) | `live-app` | `1280x720` | 152.1 KB |
| 62 | `06_ask_ai_chat/04_aichat_en_light_empty.png` | `en` | `light` | Ask Valluvar AI Initial Empty (English, Light) | `live-app` | `1280x720` | 148.8 KB |
| 63 | `06_ask_ai_chat/05_aichat_en_dark_answer_kural_46.png` | `en` | `dark` | Ask Valluvar AI Live Reply #46 (English, Dark) | `live-app` | `1280x720` | 166.6 KB |
| 64 | `06_ask_ai_chat/06_aichat_en_light_answer_kural_46.png` | `en` | `light` | Ask Valluvar AI Live Reply #46 (English, Light) | `live-app` | `1280x720` | 163.7 KB |
| 65 | `06_ask_ai_chat/07_aichat_ta_dark_answer_kural_46.png` | `ta` | `dark` | Ask Valluvar AI Live Reply #46 (Tamil, Dark) | `live-app` | `1280x720` | 189.2 KB |
| 66 | `06_ask_ai_chat/08_aichat_ta_dark_kids_variant.png` | `ta` | `dark` | Ask Valluvar AI — Kids Mode Variant (Tamil) | `live-app` | `1280x720` | 141.5 KB |
| 67 | `06_ask_ai_chat/09_aichat_en_light_youth_variant.png` | `en` | `light` | Ask Valluvar AI — Youth Mode Variant (English) | `live-app` | `1280x720` | 130.2 KB |
| 68 | `06_ask_ai_chat/10_aichat_ta_dark_error_fallback.png` | `ta` | `dark` | Ask Valluvar AI Error / Offline Fallback Notice (Tamil, Dark) | `state-rendered` | `1280x720` | 219.4 KB |
| 69 | `06_ask_ai_chat/11_aichat_en_dark_error_fallback.png` | `en` | `dark` | Ask Valluvar AI Error / Offline Fallback Notice (English, Dark) | `state-rendered` | `1280x720` | 189.6 KB |
| 70 | `06_ask_ai_chat/12_aichat_ta_dark_streaming_stage.png` | `ta` | `dark` | Ask Valluvar AI Active Generation Stage (Tamil, Dark) | `state-rendered` | `1280x720` | 217.7 KB |
| 71 | `06_ask_ai_chat/13_aichat_en_light_multiturn_replay.png` | `en` | `light` | Ask Valluvar AI Multi-Turn & Replay Exchange Bar (English, Light) | `state-rendered` | `1280x720` | 175.8 KB |
| 72 | `07_practice_page/01_practice_ta_dark_stage1_choose.png` | `ta` | `dark` | Practice Stage 1 Choose Kural — Gopuram Hero (Tamil, Dark) | `live-app` | `1280x720` | 207.4 KB |
| 73 | `07_practice_page/02_practice_ta_light_stage1_choose.png` | `ta` | `light` | Practice Stage 1 Choose Kural — Kalvettu Hero (Tamil, Light) | `live-app` | `1280x720` | 352.3 KB |
| 74 | `07_practice_page/03_practice_en_dark_stage1_choose_en_recite.png` | `en` | `dark` | Practice Stage 1 Choose Kural — Recite: English (Dark) | `live-app` | `1280x720` | 197.9 KB |
| 75 | `07_practice_page/04_practice_en_light_stage1_choose_en_recite.png` | `en` | `light` | Practice Stage 1 Choose Kural — Recite: English (Light) | `live-app` | `1280x720` | 345.2 KB |
| 76 | `07_practice_page/05_practice_en_light_stage1_recite_tamil_toggle.png` | `en` | `light` | Practice EN Mode — Recite: Tamil Verse Toggle | `live-app` | `1280x720` | 346.8 KB |
| 77 | `07_practice_page/06_practice_ta_dark_stage2_recite.png` | `ta` | `dark` | Practice Stage 2 Recite — Listening (Tamil, Dark) | `state-rendered` | `1280x720` | 290.1 KB |
| 78 | `07_practice_page/07_practice_ta_light_stage2_recite.png` | `ta` | `light` | Practice Stage 2 Recite — Listening (Tamil, Light) | `state-rendered` | `1280x720` | 428.3 KB |
| 79 | `07_practice_page/08_practice_en_dark_stage2_recite_en.png` | `en` | `dark` | Practice Stage 2 Recite — EN Couplet (English, Dark) | `state-rendered` | `1280x720` | 276.4 KB |
| 80 | `07_practice_page/09_practice_en_light_stage2_recite_ta_toggle.png` | `en` | `light` | Practice Stage 2 Recite — TA Couplet Toggle (English, Light) | `state-rendered` | `1280x720` | 415.8 KB |
| 81 | `07_practice_page/10_practice_ta_dark_kids_correct.png` | `ta` | `dark` | Practice Stage 3 Kids Correct Feedback + Tell Story (TA, dark) | `state-rendered` | `1280x720` | 328.5 KB |
| 82 | `07_practice_page/11_practice_ta_light_kids_correct.png` | `ta` | `light` | Practice Stage 3 Kids Correct Feedback + Tell Story (TA, light) | `state-rendered` | `1280x720` | 469.4 KB |
| 83 | `07_practice_page/12_practice_en_dark_kids_correct.png` | `en` | `dark` | Practice Stage 3 Kids Correct Feedback + Tell Story (EN, dark) | `state-rendered` | `1280x720` | 301.5 KB |
| 84 | `07_practice_page/13_practice_en_light_kids_correct.png` | `en` | `light` | Practice Stage 3 Kids Correct Feedback + Tell Story (EN, light) | `state-rendered` | `1280x720` | 437.0 KB |
| 85 | `07_practice_page/14_practice_ta_dark_adult_correct.png` | `ta` | `dark` | Practice Stage 3 Adult Correct — No Tell Story (Tamil, Dark) | `state-rendered` | `1280x720` | 325.3 KB |
| 86 | `07_practice_page/15_practice_en_light_youth_correct.png` | `en` | `light` | Practice Stage 3 Youth Correct — No Tell Story (English, Light) | `state-rendered` | `1280x720` | 433.0 KB |
| 87 | `07_practice_page/16_practice_ta_dark_kids_wrong_missing.png` | `ta` | `dark` | Practice Stage 3 Kids Wrong/Missing Diff + Tell Story (TA, dark) | `state-rendered` | `1280x720` | 334.0 KB |
| 88 | `07_practice_page/17_practice_ta_light_kids_wrong_missing.png` | `ta` | `light` | Practice Stage 3 Kids Wrong/Missing Diff + Tell Story (TA, light) | `state-rendered` | `1280x720` | 474.9 KB |
| 89 | `07_practice_page/18_practice_en_dark_kids_wrong_missing.png` | `en` | `dark` | Practice Stage 3 Kids Wrong/Missing Diff + Tell Story (EN, dark) | `state-rendered` | `1280x720` | 306.6 KB |
| 90 | `07_practice_page/19_practice_en_light_kids_wrong_missing.png` | `en` | `light` | Practice Stage 3 Kids Wrong/Missing Diff + Tell Story (EN, light) | `state-rendered` | `1280x720` | 441.8 KB |
| 91 | `07_practice_page/20_practice_ta_dark_adult_wrong_missing.png` | `ta` | `dark` | Practice Stage 3 Adult Wrong/Missing — No Tell Story (Tamil, Dark) | `state-rendered` | `1280x720` | 328.4 KB |
| 92 | `07_practice_page/21_practice_en_light_youth_wrong_missing.png` | `en` | `light` | Practice Stage 3 Youth Wrong/Missing — No Tell Story (English, Light) | `state-rendered` | `1280x720` | 437.2 KB |
| 93 | `07_practice_page/22_practice_ta_dark_kids_story_open.png` | `ta` | `dark` | Practice Kids Kutty Story Opened (TA, dark) | `state-rendered` | `1280x720` | 347.9 KB |
| 94 | `07_practice_page/23_practice_ta_light_kids_story_open.png` | `ta` | `light` | Practice Kids Kutty Story Opened (TA, light) | `state-rendered` | `1280x720` | 488.6 KB |
| 95 | `07_practice_page/24_practice_en_dark_kids_story_open.png` | `en` | `dark` | Practice Kids Kutty Story Opened (EN, dark) | `state-rendered` | `1280x720` | 315.6 KB |
| 96 | `07_practice_page/25_practice_en_light_kids_story_open.png` | `en` | `light` | Practice Kids Kutty Story Opened (EN, light) | `state-rendered` | `1280x720` | 453.0 KB |
| 97 | `07_practice_page/26_practice_ta_dark_stage4_another.png` | `ta` | `dark` | Practice Stage 4 Ask Another 2-Button End Bar (TA, dark) | `state-rendered` | `1280x720` | 318.2 KB |
| 98 | `07_practice_page/27_practice_ta_light_stage4_another.png` | `ta` | `light` | Practice Stage 4 Ask Another 2-Button End Bar (TA, light) | `state-rendered` | `1280x720` | 458.5 KB |
| 99 | `07_practice_page/28_practice_en_dark_stage4_another.png` | `en` | `dark` | Practice Stage 4 Ask Another 2-Button End Bar (EN, dark) | `state-rendered` | `1280x720` | 293.8 KB |
| 100 | `07_practice_page/29_practice_en_light_stage4_another.png` | `en` | `light` | Practice Stage 4 Ask Another 2-Button End Bar (EN, light) | `state-rendered` | `1280x720` | 428.3 KB |
| 101 | `08_hud_toasts_and_states/01_hud_ta_dark_listening.png` | `ta` | `dark` | Voice HUD — Listening (Tamil, Dark) | `state-rendered` | `1280x720` | 302.6 KB |
| 102 | `08_hud_toasts_and_states/02_hud_ta_light_capturing.png` | `ta` | `light` | Voice HUD — Capturing Speech (Tamil, Light) | `state-rendered` | `1280x720` | 230.3 KB |
| 103 | `08_hud_toasts_and_states/03_hud_en_dark_processing.png` | `en` | `dark` | Voice HUD — Processing / Thinking (English, Dark) | `state-rendered` | `1280x720` | 264.0 KB |
| 104 | `08_hud_toasts_and_states/04_hud_en_light_listening.png` | `en` | `light` | Voice HUD — Listening (English, Light) | `state-rendered` | `1280x720` | 194.2 KB |
| 105 | `08_hud_toasts_and_states/05_toast_ta_dark_bookmark_saved.png` | `ta` | `dark` | Toast Banner — Success / Bookmark Saved (Tamil, Dark) | `state-rendered` | `1280x720` | 301.0 KB |
| 106 | `08_hud_toasts_and_states/06_toast_ta_dark_no_speech_warning.png` | `ta` | `dark` | Toast Banner — No Speech Heard Error (Tamil, Dark) | `state-rendered` | `1280x720` | 301.9 KB |
| 107 | `08_hud_toasts_and_states/07_toast_en_light_bookmark_saved.png` | `en` | `light` | Toast Banner — Success / Bookmark Saved (English, Light) | `state-rendered` | `1280x720` | 190.8 KB |
| 108 | `08_hud_toasts_and_states/08_toast_en_dark_no_speech_warning.png` | `en` | `dark` | Toast Banner — No Speech Heard Error (English, Dark) | `state-rendered` | `1280x720` | 264.0 KB |
| 109 | `08_hud_toasts_and_states/09_state_ta_dark_speaking_active.png` | `ta` | `dark` | Audio Playing / Speaking Active Button State (Tamil, Dark) | `state-rendered` | `1280x720` | 281.3 KB |
| 110 | `08_hud_toasts_and_states/10_state_en_light_audio_muted.png` | `en` | `light` | Audio Muted Dock State (English, Light) | `state-rendered` | `1280x720` | 182.8 KB |
