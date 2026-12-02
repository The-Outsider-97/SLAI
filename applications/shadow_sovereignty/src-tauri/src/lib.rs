//! SLAI Shadow Sovereignty as a Tauri 2 app.
//!
//! The atlas's engine is Python (see `../app.py`) and its screen is the web client in `../dist/`. This crate only does two things:
//!
//! * start the engine as a child process (the launcher of `applications/tools/build/freeze_launcher.py`, which runs the atlas inside the SLAI checkout's own
//!   Python environment so that the real Spatial Agent is used), wait for its `SHADOW_SOVEREIGNTY_READY {...}` line, then point the window at the
//!   engine's loopback address;
//! * stop the engine when the app closes (and the engine also ends by itself when the app is gone).
//!
//! The page the window shows (the engine's own) never calls Tauri, so no Tauri permissions are granted to it (see `capabilities/`).
//! Desktop only: Shadow Sovereignty has no Android or iOS build.

mod desktop;

pub fn run() {
    tauri::Builder::default()
        .setup(|app| {
            desktop::start_engine(app.handle().clone());
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Shadow Sovereignty")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                desktop::stop_engine(app);
            }
        });
}
