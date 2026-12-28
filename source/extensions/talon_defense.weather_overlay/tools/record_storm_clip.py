"""Record the storm demo as an MP4: the whole storm once, then a flight-level sweep.

Starts the built viewer, steps it one video frame at a time (so nothing is dropped,
however fast the machine is) and encodes the result.

    pip install imageio-ffmpeg
    python record_storm_clip.py --kit-dir _build/windows-x86_64/release ^
        --storm-file _data/mrms/ian_echotop18.npz --title "Hurricane Ian" --out ian.mp4

The same file runs twice: as this command, and inside Kit through --exec.
"""
import argparse
import asyncio
import os
import subprocess
import sys
import tempfile

FPS = 30
PLAY_SECONDS = 18
SWEEP_SECONDS = 10
SWEEP_FRAME = 33  # near landfall in the default Ian file
SETTLE_UPDATES = 4  # app updates per video frame, so the renderer catches up
VIEWER_EXT = "talon_defense.geospatial_virtual_testbed_viewer_ext"


def sweep_level(t: float) -> int:
    """Flight level at t in 0..1: everything, up to FL450, then back to rest at FL350."""
    if t < 0.1:
        return 0
    if t < 0.6:
        return int(150 + 300 * (t - 0.1) / 0.5) // 10 * 10
    return max(350, int(450 - 100 * (t - 0.6) / 0.2) // 10 * 10)


async def record(out_dir: str) -> None:
    """Runs inside Kit: write numbered PNGs of the app window."""
    import importlib
    import math
    import traceback

    import carb
    import omni.kit.app

    app = omni.kit.app.get_app()

    async def updates(n):
        for _ in range(n):
            await app.next_update_async()

    try:
        from omni.kit.viewport.utility import get_active_viewport
        from omni.kit.viewport.utility.camera_state import ViewportCameraState
        from pxr import Gf

        viewer = importlib.import_module(VIEWER_EXT + ".extension")
        globe = importlib.import_module(VIEWER_EXT + ".globe_mesh")
        scale = importlib.import_module(VIEWER_EXT + ".constants").EARTH_DISPLAY_SCALE
        app.get_extension_manager().set_extension_enabled_immediate("omni.kit.renderer.capture", True)
        capture = importlib.import_module("omni.kit.renderer_capture").acquire_renderer_capture_interface()

        await updates(400)  # textures and shaders
        manager = viewer.get_sim_manager()
        storm = manager._storm
        manager.set_simulation_paused(True)
        storm.panel.window.visible = False
        manager._clock_manager.visible = False
        lat, lon = storm.center

        def place(point):
            return Gf.Vec3d(*point) * scale

        def aim(swing_deg):
            """The opening view, swung around the storm."""
            swing = math.radians(swing_deg)
            camera = ViewportCameraState(viewport_api=get_active_viewport())
            camera.set_position_world(place(globe.latlon_to_xyz(
                lat - 5.0 * math.cos(swing),
                lon + 5.0 * math.sin(swing) / math.cos(math.radians(lat)), 400e3)), True)
            camera.set_target_world(place(globe.latlon_to_xyz(lat, lon)), True)

        play, sweep = PLAY_SECONDS * FPS, SWEEP_SECONDS * FPS
        aim(-15)
        storm.seek(0)
        await updates(100)
        for i in range(play + sweep):
            aim(-15 + 30 * i / (play + sweep - 1))
            if i < play:
                storm.seek(i * len(storm.times) // play)
            else:
                storm.seek(min(SWEEP_FRAME, len(storm.times) - 1))
                level = sweep_level((i - play) / (sweep - 1))
                if level != storm.flight_level:
                    storm.set_flight_level(level)
            await updates(SETTLE_UPDATES)
            capture.capture_next_frame_swapchain(f"{out_dir}/{i:05d}.png")
            await updates(1)
            capture.wait_async_capture()
        await updates(30)  # the last capture is still on its way
        capture.wait_async_capture()
    except Exception:  # noqa: BLE001 - always quit, or the caller waits forever
        carb.log_error("[clip] " + traceback.format_exc())
    app.post_quit()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kit-dir", required=True, help="the built release folder")
    p.add_argument("--storm-file", required=True)
    p.add_argument("--title", default="")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import imageio_ffmpeg

    kit = os.path.abspath(args.kit_dir).replace(os.sep, "/")
    storm_file = os.path.abspath(args.storm_file).replace(os.sep, "/")
    if not os.path.isfile(storm_file):
        p.error(f"no such file: {storm_file}")
    with tempfile.TemporaryDirectory() as frames:
        frames = frames.replace(os.sep, "/")
        subprocess.run([f"{kit}/kit/kit.exe", f"{kit}/apps/talon_defense.geospatial_virtual_testbed_viewer.kit",
                        "--exec", os.path.abspath(__file__).replace(os.sep, "/"),
                        "--/exts/talon_defense.gvt_simulation/autostart=false",
                        f"--/exts/{VIEWER_EXT}/storm_file={storm_file}",
                        f"--/exts/{VIEWER_EXT}/storm_title={args.title}"],
                       env={**os.environ, "GVT_CLIP_FRAMES": frames},
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1800)
        want, got = (PLAY_SECONDS + SWEEP_SECONDS) * FPS, len(os.listdir(frames))
        if got != want:
            print(f"recording failed: {got} of {want} frames; see Kit's log for '[clip]'")
            return 1
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(FPS),
                        "-i", f"{frames}/%05d.png", "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
                        "-c:v", "libx264", "-crf", "20", "-preset", "slow", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", args.out], check=True)
    print(f"{want} frames, {want / FPS:.0f} s -> {os.path.abspath(args.out)} "
          f"({os.path.getsize(args.out) / 1e6:.1f} MB)")
    return 0


if "GVT_CLIP_FRAMES" in os.environ:  # inside Kit
    asyncio.ensure_future(record(os.environ["GVT_CLIP_FRAMES"]))
elif __name__ == "__main__":
    sys.exit(main())
