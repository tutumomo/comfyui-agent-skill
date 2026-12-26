"""Exercise registered H3 graphs with real workflow binding and a simulated queue."""
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from comfyui.cli_generate import parse_media_inputs, validate_dimensions
from comfyui.preflight import extract_model_references, _model_ref_is_available
from comfyui.services import executor, submitter
from comfyui.services.workflow_config import WORKFLOW_REGISTRY
from comfyui.workflow_selection import select_generation_workflow_id


CASES = [
    ("minimax_h3_tela_t2v", [], 5),
    ("minimax_h3_tela_i2v", ["input_image"], 5),
    ("minimax_h3_tela_fl2v", ["first_frame", "last_frame"], 5),
    ("minimax_h3_tela_r2v", ["input_image"] * 3, 5),
    ("minimax_h3_tela_v2v", ["input_video"], 5),
    ("minimax_h3_image", [], 3),
    ("minimax_h3_image_edit", ["input_image"], 4),
    ("minimax_h3_image_ref", ["input_image"] * 9, 4),
]


@pytest.mark.parametrize("wid,roles,weights", CASES)
@pytest.mark.parametrize("submit", [False, True])
def test_tela_binding(tmp_path, skill_root, monkeypatch, wid, roles, weights, submit):
    cfg = WORKFLOW_REGISTRY[wid]
    images, videos = [], []
    for index, role in enumerate(roles):
        video = role == "input_video"
        path = tmp_path / (f"{index}.mp4" if video else f"{index}.png")
        path.touch()
        (videos if video else images).append(f"{role}={path}")
    inputs = parse_media_inputs(cfg, image_args=images, video_args=videos, audio_args=[])
    api = MagicMock()
    api.upload_image.side_effect = api.upload_media.side_effect = lambda path: {"name": Path(path).name}
    api.queue_prompt.return_value = {"prompt_id": "job"}
    api.queue_prompt_and_wait = AsyncMock(return_value="job")
    video = cfg.output_kind == "video"
    saved = {"videos": [{"filename": "clip.mp4"}]} if video else {"images": [{"filename": "image.png"}]}
    api.get_history.return_value = {"job": {"outputs": {"6" if video else "3": saved}}}
    api.get_image.return_value = b"test"
    monkeypatch.setattr(submitter if submit else executor, "ComfyApiWrapper", lambda *a, **kw: api)
    args = dict(prompt="motion", skill_root=skill_root, seed=123, input_images=inputs)
    if submit:
        monkeypatch.setattr(submitter, "check_server", lambda url: {"available": True})
        result = submitter.submit_workflow(wid, job_store_path=tmp_path / "jobs.db",
                                           skip_preflight=True, **args)
        assert result["submitted"], result
        graph = api.queue_prompt.call_args.args[0]
    else:
        result = executor.execute_workflow(cfg, results_dir=tmp_path, **args)
        assert result.success, result.error
        graph = api.queue_prompt_and_wait.call_args.args[0]
    refs = extract_model_references(graph)
    assert len(refs) == weights
    assert all(_model_ref_is_available(r, {r.folder + "/" + r.path.replace(chr(92), "/")}) for r in refs)
    assert not _model_ref_is_available(refs[0], {refs[0].path})
    sampler = graph["3" if video else "2"]["inputs"]
    assert (sampler["prompt"], sampler["seed"]) == ("motion", 123)
    size = graph["2"]["inputs"]
    assert (size["width"], size["height"]) == ((960, 544) if video else (2048, 2048))
    if video:
        assert graph["5"]["inputs"] == {"images": ["3", 2], "audio": ["3", 1], "fps": 24}
        assert size["length"] == 124
        assert (sampler["sampler"], sampler["steps"]) == ("pika_6", 6)
        assert "lora_stack" in graph["1"]["inputs"]
    else:
        assert sampler["sampler"] == "lcm"
    if not roles:
        return
    sockets = graph["4"]["inputs"] if video else sampler
    if "first_frame" in sockets:
        for index, key in enumerate(("first_frame", "last_frame")[:len(roles)]):
            assert graph[sockets[key][0]]["inputs"]["image"] == f"{index}.png"
    elif "reference_video" in sockets:
        assert graph[sockets["reference_video"][0]]["inputs"]["file"] == "0.mp4"
    else:
        for index in range(len(roles)):
            scale, _ = sockets[f"reference_images.ref_image_{index}"]
            source, _ = graph[scale]["inputs"]["image"]
            assert graph[source]["inputs"]["image"] == f"{index}.png"
        assert f"reference_images.ref_image_{len(roles)}" not in sockets


def test_h3_limits_and_selection(tmp_path):
    cfg = WORKFLOW_REGISTRY["minimax_h3_image_ref"]
    assert validate_dimensions(cfg, 1024, 1536) is None
    for width in (0, 1000, 8224):
        assert validate_dimensions(cfg, width, 1024)["code"] == "INVALID_PARAM"
    path = tmp_path / "ref.png"
    path.touch()
    with pytest.raises(ValueError, match="9 reference"):
        parse_media_inputs(cfg, image_args=[str(path)] * 10, video_args=[], audio_args=[])
    with pytest.raises(ValueError, match="Duplicate"):
        parse_media_inputs(WORKFLOW_REGISTRY["minimax_h3_image_edit"],
                           image_args=[str(path)] * 2, video_args=[], audio_args=[])


@pytest.mark.parametrize("prompt,images,videos,expected", [
    ("写实人像，柔和自然光", [], [], "z_image_turbo"),
    ("photorealistic portrait of a woman", [], [], "z_image_turbo"),
    ("年轻女生撑着透明伞", [], [], "z_image_turbo"),
    ("日落下的海岸线", [], [], "minimax_h3_image"),
    ("H3 Image 人像", [], [], "minimax_h3_image"),
    ("换人像的背景", ["a.png"], [], "minimax_h3_image_edit"),
    ("同一人物换场景", ["a.png", "b.png"], [], "minimax_h3_image_ref"),
    ("文生视频，一位男士走过车站", [], [], "minimax_h3_tela_t2v"),
    ("图生视频，人物微笑", ["a.png"], [], "minimax_h3_tela_i2v"),
    ("平滑转场", ["first_frame=a.png", "last_frame=b.png"], [], "minimax_h3_tela_fl2v"),
    ("参考图生视频", ["a.png"], [], "minimax_h3_tela_r2v"),
    ("跟随动作", [], ["v.mp4"], "minimax_h3_tela_v2v"),
    ("人物海报", [], [], "qwen_image_2512_4step"),
    ("动漫人物", [], [], "anima_turbo"),
    ("视频游戏海报", [], [], "qwen_image_2512_4step"),
])
def test_model_recommendations(prompt, images, videos, expected):
    assert select_generation_workflow_id(
        prompt, images=images, videos=videos, registry=WORKFLOW_REGISTRY,
        default_workflow_id="minimax_h3_image",
    ) == expected
