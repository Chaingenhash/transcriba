//! Locates, verifies and downloads the whisper speech models.
//!
//! Four sizes are offered, all q5 ggml files from ggerganov/whisper.cpp on
//! Hugging Face. They live side by side in the cache and each is fetched the
//! first time it is selected. A truncated download that passes as valid is
//! the most annoying possible failure, so verification is strict and failure
//! deletes the file.

use std::io::Read;
use std::path::{Path, PathBuf};

/// A whisper model size. Ordered by cost: `Small` is fastest and least
/// accurate, `LargeV3` the reverse. `LargeV3Turbo` is the default because it
/// is nearly as accurate as `LargeV3` at a fraction of the time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Model {
    Small,
    Medium,
    LargeV3Turbo,
    LargeV3,
}

impl Model {
    pub const ALL: [Model; 4] = [
        Model::Small,
        Model::Medium,
        Model::LargeV3Turbo,
        Model::LargeV3,
    ];
    pub const DEFAULT: Model = Model::LargeV3Turbo;

    /// Stable identifier used on the command line, over IPC and in settings.
    pub fn id(self) -> &'static str {
        match self {
            Model::Small => "small",
            Model::Medium => "medium",
            Model::LargeV3Turbo => "large-v3-turbo",
            Model::LargeV3 => "large-v3",
        }
    }

    pub fn from_id(id: &str) -> Option<Model> {
        Model::ALL.into_iter().find(|m| m.id() == id)
    }

    pub fn filename(self) -> &'static str {
        match self {
            Model::Small => "ggml-small-q5_1.bin",
            Model::Medium => "ggml-medium-q5_0.bin",
            Model::LargeV3Turbo => "ggml-large-v3-turbo-q5_0.bin",
            Model::LargeV3 => "ggml-large-v3-q5_0.bin",
        }
    }

    pub fn url(self) -> String {
        format!(
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{}?download=true",
            self.filename()
        )
    }

    /// Exact size of the published file, so the UI can show "x% of N MB"
    /// before the server has answered with a content length.
    pub fn bytes(self) -> u64 {
        match self {
            Model::Small => 190_085_487,
            Model::Medium => 539_212_467,
            Model::LargeV3Turbo => 574_041_195,
            Model::LargeV3 => 1_081_140_203,
        }
    }

    /// Anything materially smaller than the published file is truncated.
    pub fn min_bytes(self) -> u64 {
        self.bytes() / 100 * 95
    }
}

/// Floor applied to a `TRANSCRIBA_MODEL_PATH` override, which may legitimately
/// point at a model far smaller than any in the table (the tiny test model is
/// 75MB). Only guards against an empty or obviously broken file.
pub const OVERRIDE_MIN_BYTES: u64 = 1_000_000;

#[derive(Debug)]
pub enum ModelError {
    Io(String),
    Network(String),
    Invalid(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::Io(m) => write!(f, "could not read or write the model file: {m}"),
            ModelError::Network(m) => write!(
                f,
                "could not download the speech model: {m}. Check your internet connection, \
or set TRANSCRIBA_MODEL_PATH to a copy of the model file."
            ),
            ModelError::Invalid(m) => write!(f, "the model file is not valid: {m}"),
        }
    }
}

impl std::error::Error for ModelError {}

/// Silero VAD, bundled into the binary rather than downloaded like the speech
/// model: it is 885KB, so it costs nothing to ship, and voice activity
/// detection is not optional — without it whisper fills silent stretches with
/// hallucinated text (a real recording's first four minutes of room noise
/// became one word repeated forty times per window). Making it a second
/// download would add a second first-run failure mode on corporate networks
/// for no saving. whisper.cpp only accepts a file path, hence
/// [`ensure_vad_model`].
pub const VAD_MODEL_FILENAME: &str = "ggml-silero-v5.1.2.bin";
pub static VAD_MODEL_BYTES: &[u8] = include_bytes!("../assets/ggml-silero-v5.1.2.bin");

/// Writes the bundled VAD model into `dir` unless an identical copy is already
/// there, and returns its path. Compared by length, which is enough to catch
/// the two realistic failures: a partial write from a crash, and a stale file
/// from an older release that bundled a different model.
pub fn ensure_vad_model(dir: &Path) -> Result<PathBuf, ModelError> {
    let path = dir.join(VAD_MODEL_FILENAME);
    let up_to_date = std::fs::metadata(&path)
        .map(|m| m.len() == VAD_MODEL_BYTES.len() as u64)
        .unwrap_or(false);
    if !up_to_date {
        std::fs::create_dir_all(dir).map_err(|e| ModelError::Io(e.to_string()))?;
        std::fs::write(&path, VAD_MODEL_BYTES).map_err(|e| ModelError::Io(e.to_string()))?;
    }
    Ok(path)
}

/// The bundled VAD model, materialised in the same cache directory as the
/// speech model.
pub fn vad_model_path() -> Result<PathBuf, ModelError> {
    ensure_vad_model(&cache_dir()?)
}

pub fn cache_dir() -> Result<PathBuf, ModelError> {
    let base = dirs::data_local_dir()
        .ok_or_else(|| ModelError::Io("no local data directory for this user".into()))?;
    Ok(base.join("transcriba").join("models"))
}

/// Checks size and the ggml magic bytes. ggml files begin with the little-endian
/// bytes of "ggml", which read as `lmgg`.
pub fn verify(path: &Path, min_bytes: u64) -> Result<(), ModelError> {
    let meta = std::fs::metadata(path).map_err(|e| ModelError::Io(e.to_string()))?;
    if meta.len() < min_bytes {
        return Err(ModelError::Invalid(format!(
            "expected at least {min_bytes} bytes, found {}",
            meta.len()
        )));
    }
    let mut magic = [0u8; 4];
    std::fs::File::open(path)
        .map_err(|e| ModelError::Io(e.to_string()))?
        .read_exact(&mut magic)
        .map_err(|e| ModelError::Io(e.to_string()))?;
    if &magic != b"lmgg" {
        return Err(ModelError::Invalid("missing ggml magic bytes".into()));
    }
    Ok(())
}

/// Returns the model path if one is already available, or None if it must be downloaded.
pub fn resolve(model: Model) -> Result<Option<PathBuf>, ModelError> {
    if let Some(override_path) = std::env::var_os("TRANSCRIBA_MODEL_PATH") {
        let path = PathBuf::from(override_path);
        verify(&path, OVERRIDE_MIN_BYTES)?;
        return Ok(Some(path));
    }
    resolve_cached(&cache_dir()?.join(model.filename()), model.min_bytes())
}

/// Whether `model` is already fully downloaded into `dir`. A pure check — no
/// deletion of corrupt files, no network — so the UI can call it freely to
/// mark which choices will start immediately.
pub fn is_cached_in(dir: &Path, model: Model) -> bool {
    std::fs::metadata(dir.join(model.filename()))
        .map(|m| m.len() >= model.min_bytes())
        .unwrap_or(false)
}

/// The models already present in `dir`, in [`Model::ALL`] order.
pub fn cached_models_in(dir: &Path) -> Vec<Model> {
    Model::ALL
        .into_iter()
        .filter(|m| is_cached_in(dir, *m))
        .collect()
}

/// The models already present in the real cache directory.
pub fn cached_models() -> Result<Vec<Model>, ModelError> {
    Ok(cached_models_in(&cache_dir()?))
}

/// The cache-path half of [`resolve`], split out so its not-found/corrupt/IO-error
/// branching can be exercised directly against an arbitrary path in tests, without
/// needing to control the real OS cache directory.
fn resolve_cached(cached: &Path, min_bytes: u64) -> Result<Option<PathBuf>, ModelError> {
    // Checked separately from the `verify` match below: `ModelError::Io(String)` has
    // already discarded the underlying `io::ErrorKind`, so "not found" can no longer be
    // told apart from a genuine permissions or I/O problem once it's wrapped in that
    // variant. Ruling out "not found" here first means any `Io` error `verify` returns
    // past this point is real and must propagate, rather than being treated as "must
    // download" — which would otherwise re-download the model on every launch and then fail
    // to rename over a file it was never actually permitted to touch, with nothing
    // pointing at the real cause.
    if !cached.exists() {
        return Ok(None);
    }
    match verify(cached, min_bytes) {
        Ok(()) => Ok(Some(cached.to_path_buf())),
        // A corrupt cached file is deleted so the next run re-downloads cleanly.
        Err(ModelError::Invalid(_)) => {
            std::fs::remove_file(cached).ok();
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// Downloads `model` to `dest`, streaming to a `.part` file so an interrupted
/// transfer is never mistaken for a valid model. `on_progress` receives
/// `(bytes_written_so_far, total_bytes_if_known)` as the transfer proceeds.
pub fn download(
    model: Model,
    dest: &Path,
    on_progress: &mut dyn FnMut(u64, Option<u64>),
) -> Result<(), ModelError> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| ModelError::Io(e.to_string()))?;
    }
    let response = ureq::get(&model.url())
        .call()
        .map_err(|e| ModelError::Network(e.to_string()))?;
    let total: Option<u64> = response.body().content_length();

    // Download to a .part file so an interrupted transfer is never mistaken for a model.
    let part = dest.with_extension("part");
    let mut file = std::fs::File::create(&part).map_err(|e| ModelError::Io(e.to_string()))?;
    let mut reader = response.into_body().into_reader();
    let mut buf = vec![0u8; 1 << 16];
    let mut written = 0u64;

    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| ModelError::Network(e.to_string()))?;
        if n == 0 {
            break;
        }
        std::io::Write::write_all(&mut file, &buf[..n])
            .map_err(|e| ModelError::Io(e.to_string()))?;
        written += n as u64;
        on_progress(written, total);
    }
    drop(file);

    if let Err(e) = verify(&part, model.min_bytes()) {
        std::fs::remove_file(&part).ok();
        return Err(e);
    }
    std::fs::rename(&part, dest).map_err(|e| ModelError::Io(e.to_string()))?;
    Ok(())
}

/// Returns a usable model path, downloading it first if necessary.
///
/// This is the whole find-or-fetch sequence in one call so that every front end
/// — the CLI and the desktop app — shares it rather than reimplementing it.
pub fn ensure_available(
    model: Model,
    on_progress: &mut dyn FnMut(u64, Option<u64>),
) -> Result<PathBuf, ModelError> {
    if let Some(path) = resolve(model)? {
        return Ok(path);
    }
    let dest = cache_dir()?.join(model.filename());
    download(model, &dest, on_progress)?;
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::Mutex;

    /// `TRANSCRIBA_MODEL_PATH` is process-global, and cargo runs tests in this
    /// binary concurrently by default. Any test that sets and removes it must hold
    /// this lock for the duration of that manipulation, or two such tests can
    /// interleave: one observes the other's value, or finds the variable already
    /// removed before its own assertion runs.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn temp_file(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("transcriba-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(bytes).unwrap();
        path
    }

    /// A file that passes `verify` for `model`: ggml magic, then zeros up to the
    /// model's minimum size. Sparse (`set_len`), so nothing near that many bytes
    /// actually hits the disk.
    fn fake_model_file(name: &str, min_bytes: u64) -> std::path::PathBuf {
        let path = temp_file(name, b"lmgg");
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(min_bytes + 1)
            .unwrap();
        path
    }

    #[test]
    fn every_model_round_trips_through_its_id() {
        for model in Model::ALL {
            assert_eq!(Model::from_id(model.id()), Some(model), "{}", model.id());
        }
        assert_eq!(Model::from_id("gpt-9"), None);
    }

    #[test]
    fn ids_are_the_whisper_names_users_already_know() {
        assert_eq!(Model::Small.id(), "small");
        assert_eq!(Model::Medium.id(), "medium");
        assert_eq!(Model::LargeV3Turbo.id(), "large-v3-turbo");
        assert_eq!(Model::LargeV3.id(), "large-v3");
    }

    #[test]
    fn the_default_is_still_large_v3_turbo() {
        assert_eq!(Model::DEFAULT, Model::LargeV3Turbo);
        assert_eq!(Model::DEFAULT.filename(), "ggml-large-v3-turbo-q5_0.bin");
    }

    #[test]
    fn each_model_has_its_own_file_and_url() {
        let mut files: Vec<&str> = Model::ALL.iter().map(|m| m.filename()).collect();
        files.sort();
        files.dedup();
        assert_eq!(files.len(), Model::ALL.len());
        for model in Model::ALL {
            assert!(model.filename().starts_with("ggml-"));
            assert!(model.filename().ends_with(".bin"));
            assert!(model.url().contains(model.filename()), "{}", model.url());
            assert!(model
                .url()
                .starts_with("https://huggingface.co/ggerganov/whisper.cpp/"));
        }
    }

    #[test]
    fn minimum_size_is_below_but_near_the_real_download_size() {
        for model in Model::ALL {
            assert!(model.min_bytes() < model.bytes(), "{}", model.id());
            assert!(model.min_bytes() > model.bytes() * 9 / 10, "{}", model.id());
        }
    }

    #[test]
    fn sizes_are_ordered_small_to_large() {
        assert!(Model::Small.bytes() < Model::Medium.bytes());
        assert!(Model::Medium.bytes() < Model::LargeV3Turbo.bytes());
        assert!(Model::LargeV3Turbo.bytes() < Model::LargeV3.bytes());
    }

    #[test]
    fn vad_model_is_written_to_the_given_dir_with_ggml_magic() {
        let dir = std::env::temp_dir().join("transcriba-tests-vad");
        let _ = std::fs::remove_dir_all(&dir);
        let path = ensure_vad_model(&dir).expect("writes the bundled VAD model");
        assert_eq!(path, dir.join(VAD_MODEL_FILENAME));
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..4], b"lmgg");
        assert_eq!(bytes.len(), VAD_MODEL_BYTES.len());
    }

    #[test]
    fn vad_model_is_rewritten_when_the_cached_copy_is_corrupt() {
        let dir = std::env::temp_dir().join("transcriba-tests-vad-corrupt");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(VAD_MODEL_FILENAME), b"truncated").unwrap();
        let path = ensure_vad_model(&dir).unwrap();
        assert_eq!(std::fs::read(&path).unwrap().len(), VAD_MODEL_BYTES.len());
    }

    #[test]
    fn rejects_a_file_that_is_too_small() {
        let path = temp_file("small.bin", b"ggml and nothing else");
        assert!(matches!(
            verify(&path, Model::Small.min_bytes()),
            Err(ModelError::Invalid(_))
        ));
    }

    #[test]
    fn rejects_a_file_that_is_big_enough_for_a_smaller_model_only() {
        let path = fake_model_file("small-for-large.bin", Model::Small.min_bytes());
        assert!(verify(&path, Model::Small.min_bytes()).is_ok());
        assert!(matches!(
            verify(&path, Model::LargeV3.min_bytes()),
            Err(ModelError::Invalid(_))
        ));
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn rejects_a_file_without_ggml_magic() {
        let path = fake_model_file("nomagic.bin", Model::Small.min_bytes());
        std::fs::write(&path, b"junk").unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(Model::Small.min_bytes() + 1)
            .unwrap();
        assert!(matches!(
            verify(&path, Model::Small.min_bytes()),
            Err(ModelError::Invalid(_))
        ));
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn accepts_a_file_with_ggml_magic_and_sufficient_size() {
        let path = fake_model_file("good.bin", Model::Small.min_bytes());
        assert!(verify(&path, Model::Small.min_bytes()).is_ok());
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn missing_file_is_reported_as_io_error() {
        assert!(matches!(
            verify(std::path::Path::new("/nonexistent"), 1),
            Err(ModelError::Io(_))
        ));
    }

    #[test]
    fn env_override_takes_precedence_over_any_model() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The override may point at any ggml file, including ones far smaller than
        // the selected model (the tiny test model is 75MB): only the magic and a
        // sanity floor are checked, not the selected model's size.
        let path = fake_model_file("override.bin", OVERRIDE_MIN_BYTES);
        std::env::set_var("TRANSCRIBA_MODEL_PATH", &path);
        let got = resolve(Model::LargeV3);
        std::env::remove_var("TRANSCRIBA_MODEL_PATH");
        assert_eq!(got.unwrap(), Some(path.clone()));
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn cache_dir_ends_with_expected_path() {
        let dir = cache_dir().unwrap();
        assert!(dir.ends_with("transcriba/models"));
    }

    #[test]
    fn models_live_side_by_side_in_the_cache() {
        let dir = std::env::temp_dir().join("transcriba-tests-side-by-side");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!is_cached_in(&dir, Model::Small));
        assert!(!is_cached_in(&dir, Model::Medium));

        let small = dir.join(Model::Small.filename());
        std::fs::write(&small, b"lmgg").unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&small)
            .unwrap()
            .set_len(Model::Small.min_bytes() + 1)
            .unwrap();

        assert!(is_cached_in(&dir, Model::Small));
        assert!(!is_cached_in(&dir, Model::Medium), "other models untouched");
        assert_eq!(cached_models_in(&dir), vec![Model::Small]);
    }

    #[test]
    fn a_truncated_cached_file_does_not_count_as_available() {
        let dir = std::env::temp_dir().join("transcriba-tests-truncated-cache");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(Model::Medium.filename()), b"lmgg half a download").unwrap();
        assert!(!is_cached_in(&dir, Model::Medium));
        assert!(cached_models_in(&dir).is_empty());
    }

    #[test]
    fn resolve_cached_reports_none_when_nothing_is_cached() {
        let dir = std::env::temp_dir().join("transcriba-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("does-not-exist.bin");
        std::fs::remove_file(&path).ok();
        assert!(matches!(resolve_cached(&path, 1), Ok(None)));
    }

    #[test]
    fn resolve_cached_still_deletes_and_redownloads_on_corruption() {
        let path = temp_file("resolve-corrupt.bin", b"junk");
        assert!(matches!(resolve_cached(&path, 1), Ok(None)));
        assert!(!path.exists(), "corrupt cached file should be deleted");
    }

    // Regression test for the finding that `resolve()` was collapsing every IO error
    // (permissions, EIO, ...) to "must download", which on a real permissions problem
    // means every launch re-downloads the model and then fails to rename over a
    // file it was never allowed to touch, forever, with nothing pointing at the real
    // cause. A permission-denied file is used to produce a genuine IO error: the file
    // is a sparse file (created via `set_len`, so this doesn't actually write ~500MB to
    // disk) sized past the minimum so `verify` reaches the point of trying to open
    // and read it, then chmod'd to be unreadable so that open fails.
    #[cfg(unix)]
    #[test]
    fn resolve_cached_propagates_genuine_io_errors_instead_of_redownloading() {
        use std::os::unix::fs::PermissionsExt;

        let min = Model::Small.min_bytes();
        let path = temp_file("resolve-permission-denied.bin", b"");
        let file = std::fs::File::create(&path).unwrap();
        file.set_len(min + 1).unwrap();
        drop(file);
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();

        // Root (and some CI/container setups) ignores file permission bits entirely, in
        // which case the scenario this test relies on can't be constructed at all; skip
        // rather than fail on an assumption that doesn't hold on this machine.
        let root_can_read_anyway = std::fs::File::open(&path).is_ok();

        if !root_can_read_anyway {
            assert!(
                matches!(resolve_cached(&path, min), Err(ModelError::Io(_))),
                "a genuine IO error must propagate, not be reported as 'must download'"
            );
        }

        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn ensure_available_returns_the_override_without_downloading() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let path = fake_model_file("ensure-override.bin", OVERRIDE_MIN_BYTES);
        std::env::set_var("TRANSCRIBA_MODEL_PATH", &path);
        let mut called = false;
        let got = ensure_available(Model::LargeV3, &mut |_, _| called = true);
        std::env::remove_var("TRANSCRIBA_MODEL_PATH");
        assert_eq!(got.expect("resolves"), path);
        assert!(
            !called,
            "must not report download progress when the model already exists"
        );
        std::fs::remove_file(path).ok();
    }
}
