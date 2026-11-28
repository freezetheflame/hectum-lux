mod app;
mod cli;
mod renderer;
mod scene;
mod ui_hud;

use anyhow::{Context, Result};
use clap::Parser;
use winit::event_loop::{ControlFlow, EventLoop};

use crate::app::RendererApp;
use crate::cli::CliArgs;
use crate::renderer::RendererError;
use crate::renderer::context::validation_issue_count;
use crate::scene::skinning::CharacterPose;
use crate::scene::{SceneConfig, ShadingStyle};

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let args = CliArgs::parse();
    let mut scene = match args.scene.as_deref() {
        Some(path) => SceneConfig::load_from_file(path)?,
        None => SceneConfig::default(),
    };
    if let Some(ref style_str) = args.style {
        match style_str.to_lowercase().as_str() {
            "pbr" | "realistic" => scene.style.apply_preset(ShadingStyle::RealisticPbr),
            "endfield" | "stylized" => {
                if args.scene.is_none() {
                    scene = SceneConfig::preset_endfield_talos();
                } else {
                    scene.style.apply_preset(ShadingStyle::EndfieldStylized);
                }
            }
            "genshin" | "toon" | "anime" => {
                if args.scene.is_none() {
                    scene = SceneConfig::preset_genshin_teyvat();
                } else {
                    scene.style.apply_preset(ShadingStyle::GenshinToon);
                }
            }
            other => log::warn!("Unknown --style '{other}' (expected pbr, endfield, or genshin)"),
        }
    }
    if let Some(ref char_path) = args.character {
        scene.character_gltf_path = Some(char_path.clone());
    }
    if let Some(ref env_path) = args.env {
        scene.gltf_scene_path = Some(env_path.clone());
    }
    if let Some(ref pose_str) = args.pose {
        match pose_str.to_lowercase().as_str() {
            "relaxed" | "stand" => scene.pose.preset = CharacterPose::RelaxedStand,
            "operator" | "hero" | "idle" => scene.pose.preset = CharacterPose::HeroicIdle,
            "wave" => scene.pose.preset = CharacterPose::AnimeWave,
            "combat" | "action" => scene.pose.preset = CharacterPose::ActionReady,
            "tpose" | "bind" => scene.pose.preset = CharacterPose::TPose,
            other => log::warn!("Unknown --pose '{other}' (expected relaxed, operator, wave, combat, or tpose)"),
        }
    }
    if args.pathtrace {
        scene.post_process.path_tracing = true;
    }

    let event_loop = EventLoop::new().context("failed to create Win32 winit EventLoop")?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = RendererApp::new(args, scene);
    event_loop
        .run_app(&mut app)
        .context("winit event loop terminated with error")?;

    if let Some(err) = app.take_error() {
        drop(app);
        return Err(err);
    }

    // Explicitly drop `app` (and `Renderer`) BEFORE checking `validation_issue_count()`, so any
    // Vulkan destruction-order VUID errors emitted during teardown are caught as hard failures!
    drop(app);

    let issues = validation_issue_count();
    if issues > 0 {
        return Err(RendererError::ValidationFailure { count: issues }.into());
    }

    log::info!("Clean shutdown with 0 Vulkan Validation errors/warnings.");
    Ok(())
}
