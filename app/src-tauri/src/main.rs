// Tauri desktop app: UI window (app/ui) + auto-starts the FastAPI backend (backend/app.py).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::Mutex;
use std::time::Duration;

const PORT: u16 = 8765;

/// Project root (contains backend/ and solver/): the NEST_ROOT env var, or searched upward from the exe,
/// or the source location at compile time.
fn project_root() -> PathBuf {
    if let Ok(p) = std::env::var("NEST_ROOT") {
        return PathBuf::from(p);
    }
    if let Ok(exe) = std::env::current_exe() {
        for dir in exe.ancestors() {
            if dir.join("backend").join("app.py").exists() {
                return dir.to_path_buf();
            }
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn backend_running() -> bool {
    TcpStream::connect_timeout(&([127, 0, 0, 1], PORT).into(), Duration::from_millis(300)).is_ok()
}

fn spawn_backend() -> Option<Child> {
    if backend_running() {
        return None; // backend already running (e.g. started manually via run_backend.bat)
    }
    let python = std::env::var("NEST_PYTHON").unwrap_or_else(|_| "python".into());
    let mut cmd = Command::new(python);
    cmd.args(["-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", &PORT.to_string()])
        .current_dir(project_root());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: do not show a console window
    }
    match cmd.spawn() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("Failed to start backend: {e}");
            None
        }
    }
}

struct Backend(Mutex<Option<Child>>);

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Backend(Mutex::new(spawn_backend())))
        .build(tauri::generate_context!())
        .expect("error while initializing the Tauri application");
    app.run(|handle, event| {
        if let tauri::RunEvent::Exit = event {
            use tauri::Manager;
            if let Some(mut c) = handle.state::<Backend>().0.lock().unwrap().take() {
                let _ = c.kill();
            }
        }
    });
}
