//! Desktop engine launcher: start, wait until ready, show it, and stop it again. Same protocol and structure as SciCal's (`applications/SciCal/src-tauri`);
//! the names below are this application's (they are checked against `../desktop.json` by `tests/test_desktop_config.py`).

use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

use serde::Deserialize;
use tauri::{AppHandle, Manager};

/// The port the atlas prefers, so the web view keeps the same address (and the same browser storage) from one run to the next.
/// If something else holds it the engine takes any free port (`--port-fallback`).
const PREFERRED_PORT: u16 = 47871;
/// What the engine prints: `<PREFIX>_READY {json}` when it listens, `<PREFIX>_ERROR <message>` when it cannot start.
const READY_PREFIX: &str = "SHADOW_SOVEREIGNTY_READY ";
const ERROR_PREFIX: &str = "SHADOW_SOVEREIGNTY_ERROR ";
const ENGINE_EXE: &str = "shadow-sovereignty-engine";
const DEV_PYTHON_VARIABLE: &str = "SHADOW_SOVEREIGNTY_DEV_PYTHON";
const TITLE: &str = "Shadow Sovereignty";
/// Loading the map and building SLAI's Spatial Agent take a while on a first start.
const START_TIMEOUT: Duration = Duration::from_secs(180);

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Deserialize)]
struct Ready {
    url: String,
}

struct Engine {
    child: Child,
    _stdin: Option<ChildStdin>, // kept open for the engine's lifetime; it ends with this process either way (it watches the processes, not this pipe)
}

static ENGINE: Mutex<Option<Engine>> = Mutex::new(None);

/// Where the engine lives. A release build ships the launcher as a resource folder made by `freeze_launcher.py`; it runs the atlas in the SLAI checkout's
/// Python environment. A debug build (`tauri dev`) runs the checkout's own Python directly.
fn command(app: &AppHandle) -> Result<Command, String> {
    let common = ["--no-browser", "--ready-line", "--exit-on-stdin-close", "--port-fallback", "--port"];
    let port = PREFERRED_PORT.to_string();
    if cfg!(debug_assertions) || std::env::var_os(DEV_PYTHON_VARIABLE).is_some() {
        let python = std::env::var(DEV_PYTHON_VARIABLE).unwrap_or_else(|_| if cfg!(windows) { "python".into() } else { "python3".into() });
        let slai_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join(".."); // applications/shadow_sovereignty/src-tauri -> the SLAI folder
        let mut c = Command::new(python);
        c.current_dir(slai_root).args(["-m", "applications.shadow_sovereignty"]).args(common).arg(&port);
        return Ok(c);
    }
    let dir = app
        .path()
        .resource_dir()
        .map_err(|e| format!("no resource folder: {e}"))?
        .join("engine");
    let exe = dir.join(if cfg!(windows) { format!("{ENGINE_EXE}.exe") } else { ENGINE_EXE.to_string() });
    if !exe.is_file() {
        return Err(format!("The {TITLE} engine is missing: {}", exe.display()));
    }
    let mut c = Command::new(exe);
    c.current_dir(&dir).args(common).arg(&port).arg("--client-dir").arg(dir.join("client"));
    Ok(c)
}

pub fn start_engine(app: AppHandle) {
    std::thread::spawn(move || {
        let outcome = launch(&app);
        if let Err(message) = outcome {
            show_error(&app, &message);
        }
    });
}

fn launch(app: &AppHandle) -> Result<(), String> {
    let mut cmd = command(app)?;
    cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = cmd.spawn().map_err(|e| format!("Could not start the {TITLE} engine: {e}"))?;
    let stdout = child.stdout.take().ok_or("The engine has no output")?;
    let stdin = child.stdin.take();
    *ENGINE.lock().unwrap() = Some(Engine { child, _stdin: stdin });

    // Read lines until the READY line; keep draining afterwards so the engine never blocks on a full pipe.
    let (tx, rx) = std::sync::mpsc::channel::<Result<Ready, String>>();
    std::thread::spawn(move || {
        let mut sent = false;
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if !sent {
                if let Some(json) = line.strip_prefix(READY_PREFIX) {
                    if let Ok(ready) = serde_json::from_str::<Ready>(json) {
                        let _ = tx.send(Ok(ready));
                        sent = true;
                    }
                } else if let Some(message) = line.strip_prefix(ERROR_PREFIX) {
                    let _ = tx.send(Err(message.to_string()));
                    sent = true;
                }
            }
        }
    });
    let ready = rx
        .recv_timeout(START_TIMEOUT)
        .map_err(|_| format!("The {TITLE} engine did not start in time. Check that the app was installed completely and that SLAI's environment works (python -m applications.shadow_sovereignty --check)."))??;

    let window = app.get_webview_window("main").ok_or("The main window is missing")?;
    let target = serde_json::to_string(&ready.url).map_err(|e| e.to_string())?;
    window.eval(&format!("window.location.replace({target})")).map_err(|e| format!("Could not open the {TITLE} window: {e}"))?;
    Ok(())
}

fn show_error(app: &AppHandle, message: &str) {
    if let Some(window) = app.get_webview_window("main") {
        let text = serde_json::to_string(message).unwrap_or_else(|_| format!("\"{TITLE} could not start.\""));
        let _ = window.eval(&format!("window.shadowSovereigntyFailed && window.shadowSovereigntyFailed({text})"));
    }
}

pub fn stop_engine(_app: &AppHandle) {
    if let Some(mut engine) = ENGINE.lock().unwrap().take() {
        drop(engine._stdin.take());
        for _ in 0..20 {
            if matches!(engine.child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let _ = engine.child.kill();
    }
}
