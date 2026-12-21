//! Embedded offline static assets (`app.css`, `fonts.css`, `.woff2` fonts, and portrait PNG).

#[cfg(feature = "desktop")]
use dioxus::desktop::wry::http::{Response, header::CONTENT_TYPE, status::StatusCode};
#[cfg(feature = "desktop")]
use dioxus::desktop::{AssetRequest, RequestAsyncResponder};
#[cfg(all(feature = "mobile", not(feature = "desktop")))]
use dioxus::mobile::wry::http::{Response, header::CONTENT_TYPE, status::StatusCode};
#[cfg(all(feature = "mobile", not(feature = "desktop")))]
use dioxus::mobile::{AssetRequest, RequestAsyncResponder};

const APP_CSS: &[u8] = include_bytes!("../assets/app.css");
const FONTS_CSS: &[u8] = include_bytes!("../assets/fonts.css");
const PORTRAIT_PNG: &[u8] = include_bytes!("../assets/valluvar-portrait.png");
const APP_LOGO_PNG: &[u8] = include_bytes!("../assets/app-logo.png");

struct EmbeddedAsset {
    path: &'static str,
    mime: &'static str,
    bytes: &'static [u8],
}

const ASSETS: &[EmbeddedAsset] = &[
    EmbeddedAsset {
        path: "app.css",
        mime: "text/css; charset=utf-8",
        bytes: APP_CSS,
    },
    EmbeddedAsset {
        path: "fonts.css",
        mime: "text/css; charset=utf-8",
        bytes: FONTS_CSS,
    },
    EmbeddedAsset {
        path: "valluvar-portrait.png",
        mime: "image/png",
        bytes: PORTRAIT_PNG,
    },
    EmbeddedAsset {
        path: "app-logo.png",
        mime: "image/png",
        bytes: APP_LOGO_PNG,
    },
    EmbeddedAsset {
        path: "fonts/font_1_cY9cfjeOW0NHpmOQXranrbDyu7hADpI.woff2",
        mime: "font/woff2",
        bytes: include_bytes!("../assets/fonts/font_1_cY9cfjeOW0NHpmOQXranrbDyu7hADpI.woff2"),
    },
    EmbeddedAsset {
        path: "fonts/font_2_cY9cfjeOW0NHpmOQXranrbDyu7hODpKBZQ.woff2",
        mime: "font/woff2",
        bytes: include_bytes!("../assets/fonts/font_2_cY9cfjeOW0NHpmOQXranrbDyu7hODpKBZQ.woff2"),
    },
    EmbeddedAsset {
        path: "fonts/font_3_cY9cfjeOW0NHpmOQXranrbDyu7hPDpKBZQ.woff2",
        mime: "font/woff2",
        bytes: include_bytes!("../assets/fonts/font_3_cY9cfjeOW0NHpmOQXranrbDyu7hPDpKBZQ.woff2"),
    },
    EmbeddedAsset {
        path: "fonts/font_4_cY9cfjeOW0NHpmOQXranrbDyu7hWDpKBZQ.woff2",
        mime: "font/woff2",
        bytes: include_bytes!("../assets/fonts/font_4_cY9cfjeOW0NHpmOQXranrbDyu7hWDpKBZQ.woff2"),
    },
    EmbeddedAsset {
        path: "fonts/font_5_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa0ZL7SUc.woff2",
        mime: "font/woff2",
        bytes: include_bytes!(
            "../assets/fonts/font_5_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa0ZL7SUc.woff2"
        ),
    },
    EmbeddedAsset {
        path: "fonts/font_6_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa1pL7SUc.woff2",
        mime: "font/woff2",
        bytes: include_bytes!(
            "../assets/fonts/font_6_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa1pL7SUc.woff2"
        ),
    },
    EmbeddedAsset {
        path: "fonts/font_7_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa1ZL7.woff2",
        mime: "font/woff2",
        bytes: include_bytes!("../assets/fonts/font_7_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa1ZL7.woff2"),
    },
    EmbeddedAsset {
        path: "fonts/font_8_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa25L7SUc.woff2",
        mime: "font/woff2",
        bytes: include_bytes!(
            "../assets/fonts/font_8_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa25L7SUc.woff2"
        ),
    },
    EmbeddedAsset {
        path: "fonts/font_9_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa2JL7SUc.woff2",
        mime: "font/woff2",
        bytes: include_bytes!(
            "../assets/fonts/font_9_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa2JL7SUc.woff2"
        ),
    },
    EmbeddedAsset {
        path: "fonts/font_10_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa2pL7SUc.woff2",
        mime: "font/woff2",
        bytes: include_bytes!(
            "../assets/fonts/font_10_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa2pL7SUc.woff2"
        ),
    },
    EmbeddedAsset {
        path: "fonts/font_11_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa2ZL7SUc.woff2",
        mime: "font/woff2",
        bytes: include_bytes!(
            "../assets/fonts/font_11_UcC73FwrK3iLTeHuS_nVMrMxCp50SjIa2ZL7SUc.woff2"
        ),
    },
    EmbeddedAsset {
        path: "fonts/font_12_ieVp2YdFI3GCY6SyQy1KfStzYKZgzN1z4LKDbeZce-048cFpwEFI.woff2",
        mime: "font/woff2",
        bytes: include_bytes!(
            "../assets/fonts/font_12_ieVp2YdFI3GCY6SyQy1KfStzYKZgzN1z4LKDbeZce-048cFpwEFI.woff2"
        ),
    },
    EmbeddedAsset {
        path: "fonts/font_13_ieVp2YdFI3GCY6SyQy1KfStzYKZgzN1z4LKDbeZce-048ddpwA.woff2",
        mime: "font/woff2",
        bytes: include_bytes!(
            "../assets/fonts/font_13_ieVp2YdFI3GCY6SyQy1KfStzYKZgzN1z4LKDbeZce-048ddpwA.woff2"
        ),
    },
    EmbeddedAsset {
        path: "fonts/font_14_ieVp2YdFI3GCY6SyQy1KfStzYKZgzN1z4LKDbeZce-048dlpwEFI.woff2",
        mime: "font/woff2",
        bytes: include_bytes!(
            "../assets/fonts/font_14_ieVp2YdFI3GCY6SyQy1KfStzYKZgzN1z4LKDbeZce-048dlpwEFI.woff2"
        ),
    },
    EmbeddedAsset {
        path: "fonts/font_15_LYjUdHr-klIgTfc40komjQ5OObazYp-6H94dBF-RX6nNRL340JYReA.woff2",
        mime: "font/woff2",
        bytes: include_bytes!(
            "../assets/fonts/font_15_LYjUdHr-klIgTfc40komjQ5OObazYp-6H94dBF-RX6nNRL340JYReA.woff2"
        ),
    },
    EmbeddedAsset {
        path: "fonts/font_16_LYjUdHr-klIgTfc40komjQ5OObazYp-6H94dBF-RX6nNRL3g0JYReA.woff2",
        mime: "font/woff2",
        bytes: include_bytes!(
            "../assets/fonts/font_16_LYjUdHr-klIgTfc40komjQ5OObazYp-6H94dBF-RX6nNRL3g0JYReA.woff2"
        ),
    },
    EmbeddedAsset {
        path: "fonts/font_17_LYjUdHr-klIgTfc40komjQ5OObazYp-6H94dBF-RX6nNRL3u0JY.woff2",
        mime: "font/woff2",
        bytes: include_bytes!(
            "../assets/fonts/font_17_LYjUdHr-klIgTfc40komjQ5OObazYp-6H94dBF-RX6nNRL3u0JY.woff2"
        ),
    },
];

pub fn resolve_asset(uri_path: &str) -> Option<(&'static str, &'static [u8])> {
    let rel = uri_path
        .trim_start_matches('/')
        .strip_prefix("kural/")
        .unwrap_or(uri_path.trim_start_matches('/'));
    ASSETS
        .iter()
        .find(|a| a.path == rel)
        .map(|a| (a.mime, a.bytes))
}

/// Maximum practice media file size served from disk (clips are far smaller).
const MAX_PRACTICE_FILE_BYTES: u64 = 8 * 1024 * 1024;

/// MIME type for an allow-listed practice media extension (`.webp`, `.png`, `.webm`, `.wav`).
fn practice_mime(ext: &str) -> Option<&'static str> {
    match ext.to_ascii_lowercase().as_str() {
        "webp" => Some("image/webp"),
        "png" => Some("image/png"),
        "webm" => Some("video/webm"),
        "wav" => Some("audio/wav"),
        _ => None,
    }
}

/// Extract the safe `<rel>` of `/kural/practice/<rel>`; rejects traversal, backslashes,
/// percent-escapes, hidden components, and non-allow-listed extensions.
fn practice_rel(uri_path: &str) -> Option<(&str, &'static str)> {
    let rel = uri_path
        .trim_start_matches('/')
        .strip_prefix("kural/")
        .unwrap_or(uri_path.trim_start_matches('/'))
        .strip_prefix("practice/")?;
    if rel.is_empty() || rel.contains('\\') || rel.contains('%') || rel.contains('\0') {
        return None;
    }
    for part in rel.split('/') {
        if part.is_empty() || part.starts_with('.') {
            return None;
        }
    }
    let ext = std::path::Path::new(rel).extension()?.to_str()?;
    Some((rel, practice_mime(ext)?))
}

/// Resolve `/kural/practice/<rel>` inside `base` (the practice assets directory).
fn resolve_practice_asset_in(
    base: &std::path::Path,
    uri_path: &str,
) -> Option<(&'static str, std::path::PathBuf)> {
    let (rel, mime) = practice_rel(uri_path)?;
    let path = base.join(rel);
    // Defend against symlink escapes: the canonical file must stay inside the canonical base.
    let canon_base = base.canonicalize().ok()?;
    let canon = path.canonicalize().ok()?;
    if !canon.starts_with(&canon_base) || !canon.is_file() {
        return None;
    }
    if std::fs::metadata(&canon).ok()?.len() > MAX_PRACTICE_FILE_BYTES {
        return None;
    }
    Some((mime, canon))
}

/// Resolve `/kural/practice/<rel>` against the installed/bundled `assets/practice` directory.
pub fn resolve_practice_asset(uri_path: &str) -> Option<(&'static str, std::path::PathBuf)> {
    practice_rel(uri_path)?;
    let base = kural_audio::resolve_practice_assets_dir()?;
    resolve_practice_asset_in(&base, uri_path)
}

/// Parse a single `bytes=a-b` range header against `len`; `None` when absent/invalid.
#[cfg(any(feature = "desktop", feature = "mobile", test))]
fn parse_range(header: &str, len: usize) -> Option<(usize, usize)> {
    let spec = header.trim().strip_prefix("bytes=")?;
    if spec.contains(',') || len == 0 {
        return None;
    }
    let (a, b) = spec.split_once('-')?;
    let (start, end) = if a.is_empty() {
        let n: usize = b.parse().ok()?;
        (len.saturating_sub(n.min(len)), len - 1)
    } else {
        let start: usize = a.parse().ok()?;
        let end = if b.is_empty() {
            len - 1
        } else {
            b.parse::<usize>().ok()?.min(len - 1)
        };
        (start, end)
    };
    (start <= end && start < len).then_some((start, end))
}

#[cfg(any(feature = "desktop", feature = "mobile"))]
pub fn serve_kural_asset(request: AssetRequest, responder: RequestAsyncResponder) {
    let uri_path = request.uri().path().to_owned();
    let resp = if let Some((mime, bytes)) = resolve_asset(&uri_path) {
        Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, mime)
            .body(bytes.to_vec())
    } else if let Some((mime, path)) = resolve_practice_asset(&uri_path)
        && let Ok(bytes) = std::fs::read(&path)
    {
        let range = request
            .headers()
            .get("range")
            .and_then(|v| v.to_str().ok())
            .and_then(|h| parse_range(h, bytes.len()));
        match range {
            Some((start, end)) => Response::builder()
                .status(StatusCode::PARTIAL_CONTENT)
                .header(CONTENT_TYPE, mime)
                .header("Accept-Ranges", "bytes")
                .header(
                    "Content-Range",
                    format!("bytes {start}-{end}/{}", bytes.len()),
                )
                .body(bytes[start..=end].to_vec()),
            None => Response::builder()
                .status(StatusCode::OK)
                .header(CONTENT_TYPE, mime)
                .header("Accept-Ranges", "bytes")
                .body(bytes),
        }
    } else {
        Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(b"Asset not found".to_vec())
    };
    if let Ok(r) = resp {
        responder.respond(r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_offline_assets_resolve_without_external_urls() {
        assert!(resolve_asset("/kural/app.css").is_some());
        assert!(resolve_asset("/kural/fonts.css").is_some());
        let (_, png) = resolve_asset("/kural/valluvar-portrait.png").expect("portrait png");
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        let (_, logo_png) = resolve_asset("/kural/app-logo.png").expect("app logo png");
        assert!(logo_png.starts_with(b"\x89PNG\r\n\x1a\n"));

        let http_scheme = ["http", "://"].concat();
        let https_scheme = ["https", "://"].concat();

        let fonts_css = std::str::from_utf8(FONTS_CSS).expect("fonts.css utf8");
        assert!(!fonts_css.contains(&https_scheme));
        assert!(!fonts_css.contains(&http_scheme));

        let app_css = std::str::from_utf8(APP_CSS).expect("app.css utf8");
        assert!(!app_css.contains(&https_scheme));
        assert!(!app_css.contains(&http_scheme));
        assert!(!app_css.contains("height: 1024px"));
        assert!(app_css.contains("height: 100dvh !important"));
        assert!(app_css.contains("#kural-meaning, .pi-prose-text { font-size: 14px !important"));
        assert!(app_css.contains("max-height: 304px !important"));

        // Every /kural/fonts/*.woff2 referenced in fonts.css exists in ASSETS.
        for token in fonts_css.split("url(").skip(1) {
            let url = token.split(')').next().unwrap_or("");
            assert!(
                resolve_asset(url).is_some(),
                "missing bundled font asset: {url}"
            );
        }
    }

    #[test]
    fn practice_paths_reject_traversal_and_bad_extensions() {
        assert!(practice_rel("/kural/practice/audio/sfx/clap.wav").is_some());
        assert!(practice_rel("/kural/practice/images/practice_hero_dark.webp").is_some());
        assert!(practice_rel("/kural/practice/video/valluvar_light.webm").is_some());
        assert!(practice_rel("/kural/practice/images/a.PNG").is_some());
        assert!(practice_rel("/kural/practice/../secret.wav").is_none());
        assert!(practice_rel("/kural/practice/audio/../../x.wav").is_none());
        assert!(practice_rel("/kural/practice/audio\\x.wav").is_none());
        assert!(practice_rel("/kural/practice/%2e%2e/x.wav").is_none());
        assert!(practice_rel("/kural/practice/.hidden.wav").is_none());
        assert!(practice_rel("/kural/practice/audio/.git/x.wav").is_none());
        assert!(practice_rel("/kural/practice/audio/README.txt").is_none());
        assert!(practice_rel("/kural/practice/audio/noext").is_none());
        assert!(practice_rel("/kural/practice/").is_none());
        assert!(practice_rel("/kural/practice//etc/x.wav").is_none());
        assert!(practice_rel("/kural/app.css").is_none());
    }

    #[test]
    fn practice_assets_resolve_inside_base_only() {
        let base = std::env::temp_dir().join(format!("kural_app_practice_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("audio")).expect("mkdir");
        std::fs::write(base.join("audio/a.wav"), b"RIFF").expect("write");
        std::fs::write(base.join("audio/notes.txt"), b"x").expect("write");
        let outside = base.parent().expect("parent").join(format!(
            "kural_app_practice_outside_{}.wav",
            std::process::id()
        ));
        std::fs::write(&outside, b"RIFF").expect("write");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, base.join("audio/escape.wav")).expect("symlink");

        let (mime, path) =
            resolve_practice_asset_in(&base, "/kural/practice/audio/a.wav").expect("resolves");
        assert_eq!(mime, "audio/wav");
        assert!(path.ends_with("audio/a.wav"));
        assert!(resolve_practice_asset_in(&base, "/kural/practice/audio/missing.wav").is_none());
        assert!(resolve_practice_asset_in(&base, "/kural/practice/audio/notes.txt").is_none());
        #[cfg(unix)]
        assert!(resolve_practice_asset_in(&base, "/kural/practice/audio/escape.wav").is_none());

        let _ = std::fs::remove_file(&outside);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn range_header_parsing() {
        assert_eq!(parse_range("bytes=0-9", 100), Some((0, 9)));
        assert_eq!(parse_range("bytes=90-", 100), Some((90, 99)));
        assert_eq!(parse_range("bytes=-10", 100), Some((90, 99)));
        assert_eq!(parse_range("bytes=0-999", 100), Some((0, 99)));
        assert_eq!(parse_range("bytes=100-", 100), None);
        assert_eq!(parse_range("bytes=5-2", 100), None);
        assert_eq!(parse_range("bytes=0-1,5-6", 100), None);
        assert_eq!(parse_range("items=0-1", 100), None);
        assert_eq!(parse_range("bytes=0-1", 0), None);
    }

    #[test]
    fn portrait_phone_css_rules_present() {
        let app_css = std::str::from_utf8(APP_CSS).expect("app.css utf8");
        assert!(
            app_css.contains("@media (max-width: 600px) and (min-height: 500px)"),
            "missing portrait phone media query"
        );
        assert!(
            app_css.contains("env(safe-area-inset-bottom)"),
            "missing safe-area-inset-bottom handling"
        );
    }
}
