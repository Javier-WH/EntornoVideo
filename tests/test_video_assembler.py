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
