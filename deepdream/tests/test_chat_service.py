from unittest.mock import MagicMock, patch

import pytest
from deepdream.src.services.chat_service import ChatService
from PIL import Image


@pytest.fixture
def chat_service(deepdream_engine, tmp_path):
    # 使用真实的 Agent，但 Agent 底层的 LLM 和 生成器已经被 mock 掉了
    return ChatService(agent=deepdream_engine, upload_dir=str(tmp_path / "uploads"))


def test_process_chat_success(chat_service):
    """测试 UI 发起的普通对话请求，返回的字典格式是否正确"""
    user_img = Image.new("RGB", (50, 50), color="red")

    # 这里的 chat_service.agent.chat 会走我们 mock 好的流程，返回伪造的图
    result = chat_service.process_chat("做个美梦", user_img)

    assert result["success"] is True
    assert result["error_msg"] == ""
    assert result["status"] is not None
    assert isinstance(result["text"], str)
    # 验证是否成功将输出路径记入了缓存
    assert chat_service.last_output_path is not None


def test_process_chat_exception_handling(chat_service):
    """测试 Agent 底层突然抛出异常时，ChatService 能否兜住并返回错误字典，而不是让 UI 崩溃"""
    with patch.object(chat_service.agent, "chat") as mock_chat:
        mock_chat.side_effect = RuntimeError("模拟大模型断网")

        result = chat_service.process_chat("做个噩梦", None)

        assert result["success"] is False
        assert "模拟大模型断网" in result["error_msg"]
        assert "执行出错了" in result["text"]
        assert result["image"] is None


def test_reproduce_dream_no_original(chat_service):
    """测试没有原图时的复现边界"""
    result = chat_service.reproduce_dream(original_img=None)
    assert result["success"] is False
    assert "没有可复用的原图" in result["error_msg"]


def test_reproduce_dream_success(chat_service, real_input_image):
    """测试成功复现流程，验证底层 generator 是否被以正确的参数调用"""
    chat_service.last_output_path = "fake_path.png"

    with (
        patch("deepdream.src.services.chat_service.load_dream_meta") as mock_meta,
        patch("deepdream.src.services.chat_service.get_dream_generator") as mock_get_gen,
        patch("deepdream.src.services.chat_service.Image.open") as mock_img_open,
    ):
        mock_meta.return_value = {"dream_type": "sweet", "config": {}, "layers_used": []}
        mock_gen = MagicMock()
        mock_gen.generate.return_value = "new_dream.png"
        mock_get_gen.return_value = mock_gen

        # 伪造返回的图片
        mock_img = MagicMock()
        mock_img_open.return_value = mock_img

        result = chat_service.reproduce_dream(original_img=Image.new("RGB", (10, 10)), new_upload_img=None)

        assert result["success"] is True
        # 验证是否真的调用了底层生成器
        mock_gen.generate.assert_called_once()
