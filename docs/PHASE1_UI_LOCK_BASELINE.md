# Phase 1 — Strict UI Preservation & App Branding Lock Baseline

## Identity Lock Summary
- **Application Name**: `Raspi Thiruvalluvar` (`APP_NAME`)
- **Primary Binary / XDG Identifier**: `raspi-thiruvalluvar` (`APP_BINARY_NAME`, with backwards-compatible `kural-app` alias)
- **Repository**: `https://github.com/ashwin20051222/Raspi-Thiruvalluvar-Ai`
- **UI Invariance Rule**: Zero bytes changed in `crates/kural-app/src/components/*`, `crates/kural-app/assets/*`, `crates/kural-app/src/copy.rs`, `crates/kural-app/src/state.rs`, `crates/kural-app/src/assets.rs`, `data/*`, or `seed_data/*`.

---

## Locked UI & Asset SHA256 Manifest

```text
b8c7b471e7069d29aee6b7efde648b73341b34f7f8e2cb7d232f57b9ee03df90  crates/kural-app/assets/app.css
1dcfbbc29c04ba2f2964369e0495eb3b53aa35c9209d85190599994683ae9470  crates/kural-app/assets/app-logo.png
8d8f81554c9c88f2300806cf40e8210d3675a20a0fd6f4fceaf1039471b8043d  crates/kural-app/assets/fonts.css
5c66f9e07e90c6d4ac4922cc68d60de26c17b1858e677fb5e603fce3952b3ff2  crates/kural-app/assets/fonts/font_10_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa2pL7SUc.woff2
6e9e020a25f9b56d418f2c085b1d3c09725a4da23fe693a5b463064606732190  crates/kural-app/assets/fonts/font_11_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa2ZL7SUc.woff2
98e5b968b0e64d56a5833e1f8059453784190564ceeeda96613fd87282d3d8a1  crates/kural-app/assets/fonts/font_12_ieVp2YdFI3GCY6SyQy1KfStzYKZgzN1z4LKDbeZce-048cFpwEFI.woff2
b65962351491579a406cc33d9374feda885e64c516f6954ccdb2bedeef2c9124  crates/kural-app/assets/fonts/font_13_ieVp2YdFI3GCY6SyQy1KfStzYKZgzN1z4LKDbeZce-048ddpwA.woff2
abf0a29196f04185752f0ff7dc4e821b4ba56ad46d1ce2f3e8f88ac1e6acdcc9  crates/kural-app/assets/fonts/font_14_ieVp2YdFI3GCY6SyQy1KfStzYKZgzN1z4LKDbeZce-048dlpwEFI.woff2
33e0fcfb7c9d8d011c39cee2021ba015d348b02e9f32b3098ba91c015efd6bd2  crates/kural-app/assets/fonts/font_15_LYjUdHr-klIgTfc40komjQ5OObazYp-6H94dBF-RX6nNRL340JYReA.woff2
d055ae9812792873a60583b569c9315e3f58eb3a7a4883d66ff04f6882c64ee8  crates/kural-app/assets/fonts/font_16_LYjUdHr-klIgTfc40komjQ5OObazYp-6H94dBF-RX6nNRL3g0JYReA.woff2
e5c3c135192324a27455b42b02efce21124690c3d463b0f91e4969b368613eb8  crates/kural-app/assets/fonts/font_17_LYjUdHr-klIgTfc40komjQ5OObazYp-6H94dBF-RX6nNRL3u0JY.woff2
5f99947db1ed04d6aaa12eb1eaa3d760411bdb941be38c240606ccf0585ab82e  crates/kural-app/assets/fonts/font_1_cY9cfjeOW0NHpmOQXranrbDyu7hADpI.woff2
b0d4b4c5119c6bc2685b445149ea1b05d6fdf5ae464c5e8fda7c632ffb0bf762  crates/kural-app/assets/fonts/font_2_cY9cfjeOW0NHpmOQXranrbDyu7hODpKBZQ.woff2
a50dcf53412062277b1fb56c92f94b5e84fe35c4adfd2df3cc741e0b16516fa3  crates/kural-app/assets/fonts/font_3_cY9cfjeOW0NHpmOQXranrbDyu7hPDpKBZQ.woff2
eed26ce30097f0e3947ed18d563abc703c46f604bc6cb7c571c17b14783e8ca9  crates/kural-app/assets/fonts/font_4_cY9cfjeOW0NHpmOQXranrbDyu7hWDpKBZQ.woff2
71d5ee93cc1e9f1d520a3a8b66456de18c7879d8df09d57fcd2eaff75fef0075  crates/kural-app/assets/fonts/font_5_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa0ZL7SUc.woff2
1be3448e292fbf05ffe176fe1e43f135013d50b1e7d324ad1a558f623d3bb6f6  crates/kural-app/assets/fonts/font_6_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa1pL7SUc.woff2
3100e775e8616cd2611beecfa23a4263d7037586789b43f035236a2e6fbd4c62  crates/kural-app/assets/fonts/font_7_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa1ZL7.woff2
34b9c504cab7a73e37b746343a449132e56cf7b5481af2cb81dc74dcff25c956  crates/kural-app/assets/fonts/font_8_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa25L7SUc.woff2
ca157063339ac4ad418f214f3abfed119b0798ab4d377386ce5c9e5a7a435ebd  crates/kural-app/assets/fonts/font_9_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa2JL7SUc.woff2
5b87421102183264a56a0f74e88637f91407fb7b4711d3703ad2805727a3876f  crates/kural-app/assets/valluvar-portrait.png
090e18100570b4df08d06584db2a3a2eca3edc87f5fbfcec4ae7f0abda786fd3  crates/kural-app/src/components/adult_screen.rs
2e4de5509c0bfd2b9454378c4045b5961142d99899b0f72e981055584d7a28e8  crates/kural-app/src/components/header.rs
2e085c391113aadf3a3df6aba2949196dde6874853e54a83fcafcbd1f3e1f1ef  crates/kural-app/src/components/icons.rs
aac62158b8d1fe3ce1b3a12fa7e85b9ad49594e6858f55b60b678f3e93b3f3e4  crates/kural-app/src/components/kids_screen.rs
f46c0f6bafc6bd382c9921da0d83f77f46ccc8a287c841fa7c4b460573a98d36  crates/kural-app/src/components/modals.rs
60f21ba0ec4a665ed4f20f4c77bf2befd3ce105e13405ce0d94b98593122f9ef  crates/kural-app/src/components/mod.rs
1387ab4df2057c0547b8f255bd24beb59974e68d16d280c6b7db615ed895b3bf  crates/kural-app/src/components/start_screen.rs
7e63fbbb3dd2204ef9482fd24b4b42390db9433a8a731c7a245086b4868746cc  crates/kural-app/src/components/voice_hud.rs
abec157425b6069a1025a68c3c2d8e9cc4794875581f90f71636d25799f9f7b5  crates/kural-app/src/components/youth_screen.rs
9d14efdc10ef023e3ae0ac9695e10a2d8fa23abef2164cac89a80d18dfadff5b  crates/kural-app/src/copy.rs
3a63bb5384d3218760615833f5ff852c9eca47d85d5afea19852a44532034303  crates/kural-app/src/state.rs
be476135c70325fc43b2762b94b8c9e14ba43f7769349e568cfe334cd77ec234  crates/kural-app/src/assets.rs
```

---

## Baseline `--verify-layout` Verification Matrix (4/4 Viewports Passed)

Command pattern (`xvfb-run` headless WebKitGTK, `GDK_BACKEND=x11 WEBKIT_DISABLE_DMABUF_RENDERER=1 GST_AUDIO_SINK=fakesink`):

| Viewport | CLI Flag | Passed | Failed |
|---|---|---:|---:|
| Desktop (`1280×720`) | `--verify-layout` | 19 | 0 |
| Pi 7" HD (`1024×600`) | `--pi7-hd-preview --verify-layout` | 28 | 0 |
| Pi 7" Standard (`800×480`) | `--pi7-preview --verify-layout` | 28 | 0 |
| Pi 3.5" LCD (`480×320`) | `--pi-preview --verify-layout` | 28 | 0 |
| **Total** | | **103** | **0** |

### Desktop (`1280×720`)
```text
AUDIT PASS [Start/ta/dark]: OK|720x1280|scroll=720x1280
AUDIT PASS [Start/ta/light]: OK|720x1280|scroll=720x1280
AUDIT PASS [Start/en/dark]: OK|720x1280|scroll=720x1280
AUDIT PASS [Start/en/light]: OK|720x1280|scroll=720x1280
AUDIT PASS [Kids/ta/dark]: OK|720x1280|scroll=720x1280
AUDIT PASS [Kids/ta/light]: OK|720x1280|scroll=720x1280
AUDIT PASS [Kids/en/dark]: OK|720x1280|scroll=720x1280
AUDIT PASS [Kids/en/light]: OK|720x1280|scroll=720x1280
AUDIT PASS [Youth/ta/dark]: OK|720x1280|scroll=720x1280
AUDIT PASS [Youth/ta/light]: OK|720x1280|scroll=720x1280
AUDIT PASS [Youth/en/dark]: OK|720x1280|scroll=720x1280
AUDIT PASS [Youth/en/light]: OK|720x1280|scroll=720x1280
AUDIT PASS [Adult/ta/dark]: OK|720x1280|scroll=720x1280
AUDIT PASS [Adult/ta/light]: OK|720x1280|scroll=720x1280
AUDIT PASS [Adult/en/dark]: OK|720x1280|scroll=720x1280
AUDIT PASS [Adult/en/light]: OK|720x1280|scroll=720x1280
AUDIT PASS [Modal/AiChat/Empty]: OK|720x1280|scroll=720x1280
AUDIT PASS [Modal/AiChat/VoiceTurn]: OK|720x1280|scroll=720x1280
AUDIT PASS [Modal/Search/Query]: OK|720x1280|scroll=720x1280
```

### Pi 7-inch HD (`1024×600`)
```text
AUDIT PASS [Start/ta/dark]: OK|600x1024|scroll=600x1024
AUDIT PASS [Start/ta/light]: OK|600x1024|scroll=600x1024
AUDIT PASS [Start/en/dark]: OK|600x1024|scroll=600x1024
AUDIT PASS [Start/en/light]: OK|600x1024|scroll=600x1024
AUDIT PASS [Kids/ta/dark]: OK|600x1024|scroll=600x1024
AUDIT PASS [Kids/ta/light]: OK|600x1024|scroll=600x1024
AUDIT PASS [Kids/en/dark]: OK|600x1024|scroll=600x1024
AUDIT PASS [Kids/en/light]: OK|600x1024|scroll=600x1024
AUDIT PASS [Youth/ta/dark]: OK|600x1024|scroll=600x1024
AUDIT PASS [Youth/ta/light]: OK|600x1024|scroll=600x1024
AUDIT PASS [Youth/en/dark]: OK|600x1024|scroll=600x1024
AUDIT PASS [Youth/en/light]: OK|600x1024|scroll=600x1024
AUDIT PASS [Adult/ta/dark]: OK|600x1024|scroll=600x1024
AUDIT PASS [Adult/ta/light]: OK|600x1024|scroll=600x1024
AUDIT PASS [Adult/en/dark]: OK|600x1024|scroll=600x1024
AUDIT PASS [Adult/en/light]: OK|600x1024|scroll=600x1024
AUDIT PASS [Youth/tab/Analysis]: OK|600x1024|scroll=600x1024
AUDIT PASS [Youth/tab/Quiz]: OK|600x1024|scroll=600x1024
AUDIT PASS [Adult/tab/Commentary]: OK|600x1024|scroll=600x1024
AUDIT PASS [Adult/tab/Study]: OK|600x1024|scroll=600x1024
AUDIT PASS [Modal/KidsStory]: OK|600x1024|scroll=600x1024
AUDIT PASS [Modal/KidsWordGame]: OK|600x1024|scroll=600x1024
AUDIT PASS [Modal/YouthQuiz]: OK|600x1024|scroll=600x1024
AUDIT PASS [Modal/YouthDeepDive]: OK|600x1024|scroll=600x1024
AUDIT PASS [Modal/Search/Divisions]: OK|600x1024|scroll=600x1024
AUDIT PASS [Modal/AiChat/Empty]: OK|600x1024|scroll=600x1024
AUDIT PASS [Modal/AiChat/VoiceTurn]: OK|600x1024|scroll=600x1024
AUDIT PASS [Modal/Search/Query]: OK|600x1024|scroll=600x1024
```

### Pi 7-inch Standard (`800×480`)
```text
AUDIT PASS [Start/ta/dark]: OK|480x800|scroll=480x800
AUDIT PASS [Start/ta/light]: OK|480x800|scroll=480x800
AUDIT PASS [Start/en/dark]: OK|480x800|scroll=480x800
AUDIT PASS [Start/en/light]: OK|480x800|scroll=480x800
AUDIT PASS [Kids/ta/dark]: OK|480x800|scroll=480x800
AUDIT PASS [Kids/ta/light]: OK|480x800|scroll=480x800
AUDIT PASS [Kids/en/dark]: OK|480x800|scroll=480x800
AUDIT PASS [Kids/en/light]: OK|480x800|scroll=480x800
AUDIT PASS [Youth/ta/dark]: OK|480x800|scroll=480x800
AUDIT PASS [Youth/ta/light]: OK|480x800|scroll=480x800
AUDIT PASS [Youth/en/dark]: OK|480x800|scroll=480x800
AUDIT PASS [Youth/en/light]: OK|480x800|scroll=480x800
AUDIT PASS [Adult/ta/dark]: OK|480x800|scroll=480x800
AUDIT PASS [Adult/ta/light]: OK|480x800|scroll=480x800
AUDIT PASS [Adult/en/dark]: OK|480x800|scroll=480x800
AUDIT PASS [Adult/en/light]: OK|480x800|scroll=480x800
AUDIT PASS [Youth/tab/Analysis]: OK|480x800|scroll=480x800
AUDIT PASS [Youth/tab/Quiz]: OK|480x800|scroll=480x800
AUDIT PASS [Adult/tab/Commentary]: OK|480x800|scroll=480x800
AUDIT PASS [Adult/tab/Study]: OK|480x800|scroll=480x800
AUDIT PASS [Modal/KidsStory]: OK|480x800|scroll=480x800
AUDIT PASS [Modal/KidsWordGame]: OK|480x800|scroll=480x800
AUDIT PASS [Modal/YouthQuiz]: OK|480x800|scroll=480x800
AUDIT PASS [Modal/YouthDeepDive]: OK|480x800|scroll=480x800
AUDIT PASS [Modal/Search/Divisions]: OK|480x800|scroll=480x800
AUDIT PASS [Modal/AiChat/Empty]: OK|480x800|scroll=480x800
AUDIT PASS [Modal/AiChat/VoiceTurn]: OK|480x800|scroll=480x800
AUDIT PASS [Modal/Search/Query]: OK|480x800|scroll=480x800
```

### Pi 3.5-inch LCD (`480×320`)
```text
AUDIT PASS [Start/ta/dark]: OK|320x480|scroll=320x480
AUDIT PASS [Start/ta/light]: OK|320x480|scroll=320x480
AUDIT PASS [Start/en/dark]: OK|320x480|scroll=320x480
AUDIT PASS [Start/en/light]: OK|320x480|scroll=320x480
AUDIT PASS [Kids/ta/dark]: OK|320x480|scroll=320x480
AUDIT PASS [Kids/ta/light]: OK|320x480|scroll=320x480
AUDIT PASS [Kids/en/dark]: OK|320x480|scroll=320x480
AUDIT PASS [Kids/en/light]: OK|320x480|scroll=320x480
AUDIT PASS [Youth/ta/dark]: OK|320x480|scroll=320x480
AUDIT PASS [Youth/ta/light]: OK|320x480|scroll=320x480
AUDIT PASS [Youth/en/dark]: OK|320x480|scroll=320x480
AUDIT PASS [Youth/en/light]: OK|320x480|scroll=320x480
AUDIT PASS [Adult/ta/dark]: OK|320x480|scroll=320x480
AUDIT PASS [Adult/ta/light]: OK|320x480|scroll=320x480
AUDIT PASS [Adult/en/dark]: OK|320x480|scroll=320x480
AUDIT PASS [Adult/en/light]: OK|320x480|scroll=320x480
AUDIT PASS [Youth/tab/Analysis]: OK|320x480|scroll=320x480
AUDIT PASS [Youth/tab/Quiz]: OK|320x480|scroll=320x480
AUDIT PASS [Adult/tab/Commentary]: OK|320x480|scroll=320x480
AUDIT PASS [Adult/tab/Study]: OK|320x480|scroll=320x480
AUDIT PASS [Modal/KidsStory]: OK|320x480|scroll=320x480
AUDIT PASS [Modal/KidsWordGame]: OK|320x480|scroll=320x480
AUDIT PASS [Modal/YouthQuiz]: OK|320x480|scroll=320x480
AUDIT PASS [Modal/YouthDeepDive]: OK|320x480|scroll=320x480
AUDIT PASS [Modal/Search/Divisions]: OK|320x480|scroll=320x480
AUDIT PASS [Modal/AiChat/Empty]: OK|320x480|scroll=320x480
AUDIT PASS [Modal/AiChat/VoiceTurn]: OK|320x480|scroll=320x480
AUDIT PASS [Modal/Search/Query]: OK|320x480|scroll=320x480
```
