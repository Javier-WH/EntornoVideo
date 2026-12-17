from pathlib import Path

from PIL import Image

from skills.video_assembler import prepare_frame


def test_prepare_frame_cover_outputs_exact_resolution(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (1600, 900), (120, 30, 20)).save(source)
    target = tmp_path / "frame.png"
    prepare_frame(source, target, (1080, 1920), fit="smart_center_crop")
    with Image.open(target) as result:
        assert result.size == (1080, 1920)
        assert result.mode == "RGB"


def test_prepare_frame_blur_pad_outputs_exact_resolution(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (800, 800), (20, 80, 120)).save(source)
    target = tmp_path / "frame.png"
    prepare_frame(source, target, (1920, 1080), fit="blur_pad")
    with Image.open(target) as result:
        assert result.size == (1920, 1080)


def test_animated_camera_changes_frames_continuously_without_large_jumps(tmp_path):
    import numpy as np
    from skills.video_assembler import animated_image_clip

    width, height = 320, 180
    x = np.linspace(0, 255, width, dtype=np.uint8)
    gradient = np.repeat(np.repeat(x[None, :, None], height, axis=0), 3, axis=2)
    source = tmp_path / "gradient.png"
    Image.fromarray(gradient).save(source)
    clip = animated_image_clip(
        source,
        resolution=(64, 36),
        duration=1.0,
        focus=(0.5, 0.5),
        camera={"pan": {"mode": "slow_pan_right", "zoom_start": 1.1, "zoom_end": 1.1, "ease": "linear"}},
        fit="cover",
        camera_config={"render_scale": 1.0, "crop_margin": 0.0, "pan_travel": 1.0, "resampling": "bicubic"},
    )
    frames = [clip.get_frame(index / 30.0).astype(np.float32) for index in range(4)]
    diffs = [float(np.mean(np.abs(frames[index + 1] - frames[index]))) for index in range(3)]
    assert all(diff > 0.01 for diff in diffs)
    assert all(diff < 3.0 for diff in diffs)
    clip.close()


def test_supersampled_subpixel_pan_changes_every_frame(tmp_path):
    import numpy as np
    from skills.video_assembler import animated_image_clip

    width, height = 640, 180
    x = np.linspace(0, 255, width, dtype=np.float32)
    gradient = np.repeat(np.repeat(x[None, :, None], height, axis=0), 3, axis=2).astype(np.uint8)
    source = tmp_path / "wide_gradient.png"
    Image.fromarray(gradient).save(source)
    clip = animated_image_clip(
        source,
        resolution=(64, 36),
        duration=3.0,
        focus=(0.5, 0.5),
        camera={"pan": {"mode": "slow_pan_right", "zoom_start": 1.1, "zoom_end": 1.1, "ease": "linear"}},
        fit="cover",
        camera_config={
            "backend": "opencv",
            "supersample_factor": 2.0,
            "crop_margin": 0.0,
            "pan_travel": 0.05,
            "resampling": "bicubic",
        },
    )
    frames = [clip.get_frame(index / 30.0).astype(np.float32) for index in range(30)]
    diffs = np.array([np.mean(np.abs(frames[index + 1] - frames[index])) for index in range(29)])
    means = np.array([frame.mean() for frame in frames])

    assert np.all(diffs > 0.01)
    assert np.all(np.diff(means) > 0.0)
    assert float(diffs.max() / diffs.min()) < 6.0
    clip.close()


def test_supersampled_zoom_has_continuous_small_steps(tmp_path):
    import numpy as np
    from skills.video_assembler import animated_image_clip

    width, height = 640, 180
    x = np.arange(width)
    y = np.arange(height)
    xx, yy = np.meshgrid(x, y)
    pattern = (127 + 80 * np.sin(2 * np.pi * xx / 83) + 40 * np.cos(2 * np.pi * yy / 47)).clip(0, 255).astype(np.uint8)
    source = tmp_path / "soft_pattern.png"
    Image.fromarray(np.repeat(pattern[:, :, None], 3, axis=2)).save(source)
    clip = animated_image_clip(
        source,
        resolution=(64, 36),
        duration=1.0,
        focus=(0.5, 0.5),
        camera={"pan": {"mode": "slow_zoom_in", "zoom_start": 1.02, "zoom_end": 1.14, "ease": "linear"}},
        fit="cover",
        camera_config={
            "backend": "opencv",
            "supersample_factor": 2.0,
            "crop_margin": 0.0,
            "resampling": "bicubic",
        },
    )
    frames = [clip.get_frame(index / 30.0).astype(np.float32) for index in range(15)]
    diffs = np.array([np.mean(np.abs(frames[index + 1] - frames[index])) for index in range(14)])

    assert np.all(diffs > 0.05)
    assert float(diffs.max()) < 2.0
    assert float(diffs.std() / diffs.mean()) < 0.15
    clip.close()


def test_crossfade_blends_only_overlapping_frames():
    import numpy as np
    from moviepy import ImageClip
    from skills.video_assembler import _concatenate_with_crossfade, _with_duration

    red = _with_duration(ImageClip(np.zeros((20, 20, 3), dtype=np.uint8) + [255, 0, 0]), 1.0)
    blue = _with_duration(ImageClip(np.zeros((20, 20, 3), dtype=np.uint8) + [0, 0, 255]), 1.0)
    clip = _concatenate_with_crossfade([red, blue], 0.5)

    assert abs(clip.duration - 1.5) < 0.01
    assert clip.get_frame(0.25)[0, 0].tolist() == [255, 0, 0]
    middle = clip.get_frame(0.75)[0, 0]
    assert 100 <= middle[0] <= 155
    assert 100 <= middle[2] <= 155
    assert clip.get_frame(1.25)[0, 0].tolist() == [0, 0, 255]
    clip.close()
    red.close()
    blue.close()


def test_layered_overlay_enters_with_transparency_and_subpixel_motion(tmp_path):
    import numpy as np
    from moviepy import ImageClip
    from skills.video_assembler import composite_layered_clip, _with_duration

    overlay_path = tmp_path / "overlay.png"
    overlay = Image.new("RGBA", (40, 60), (0, 0, 0, 0))
    for y in range(10, 55):
        for x in range(8, 32):
            overlay.putpixel((x, y), (255, 0, 0, 255))
    overlay.save(overlay_path)

    base_array = np.zeros((180, 320, 3), dtype=np.uint8) + [0, 0, 180]
    base = _with_duration(ImageClip(base_array), 1.0)
    clip = composite_layered_clip(
        base,
        [{
            "overlay_id": "test",
            "path": str(overlay_path),
            "position": ["center", "bottom"],
            "scale": 0.5,
            "enter_at_sec": 0.2,
            "animation": "slide_in_left",
            "anim_duration_sec": 0.5,
        }],
        resolution=(320, 180),
        duration=1.0,
    )

    early = clip.get_frame(0.1)
    entering = clip.get_frame(0.45)
    settled = clip.get_frame(0.9)
    assert not bool(((early[:, :, 0] > 150) & (early[:, :, 1] < 80)).any())
    entering_mask = (entering[:, :, 0] > 150) & (entering[:, :, 1] < 100)
    settled_mask = (settled[:, :, 0] > 150) & (settled[:, :, 1] < 100)
    assert entering_mask.sum() > 100
    assert settled_mask.sum() > entering_mask.sum()
    entering_x = np.where(entering_mask)[1].mean()
    settled_x = np.where(settled_mask)[1].mean()
    assert settled_x > entering_x
    clip.close()
    base.close()
