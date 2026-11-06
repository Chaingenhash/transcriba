// Prevents an extra console window on Windows in release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod commands;
mod jobs;

fn main() {
    // WebKitGTK 2.50+ renders through DMA-BUF by default, and on some
    // multi-GPU Linux machines (AMD iGPU + NVIDIA, Wayland) that path fails
    // with "Failed to create GBM buffer ... Invalid argument" and the window
    // stays blank. The release AppImage bundles WebKit 2.44 from the
    // ubuntu-24.04 runner and is unaffected, but a build on a current distro
    // is not. Turning the renderer off costs nothing for a page this simple.
    // An explicit setting in the environment wins.
    #[cfg(target_os = "linux")]
    if std::env::var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_none() {
        std::env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1");
    }

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(jobs::Jobs::default())
        .invoke_handler(tauri::generate_handler![
            commands::transcribe_file,
            commands::cancel_job,
            commands::list_models
        ])
        .run(tauri::generate_context!())
        .expect("error while running the Transcriba app");
}
