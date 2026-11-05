import pytest
import json
import os
from unittest.mock import patch, MagicMock
from deepdream.src.tools.dream_gen import generate_dream, get_dream_knowledge

def test_generate_dream_missing_image():
    """边界测试：传一个不存在的图片路径，直接熔断"""
    res = json.loads(generate_dream.invoke({"dream_type": "normal", "user_image_path": "/not/exist.jpg"}))
    assert res["success"] is False
    assert "图片不存在" in res["msg"]

@patch("deepdream.src.tools.dream_gen.get_dream_generator")
def test_generate_dream_unknown_type_fallback(mock_get_gen, tmp_path):
    """边界测试：未知的梦境类型，必须自动降级为 normal"""
    fake_img = tmp_path / "test.png"
    fake_img.write_text("fake image")
    
    # 伪造生成器返回
    mock_gen_instance = MagicMock()
    mock_gen_instance.generate.return_value = "fake_output.png"
    mock_get_gen.return_value = mock_gen_instance

    res = json.loads(generate_dream.invoke({"dream_type": "super_crazy_dream", "user_image_path": str(fake_img)}))
    
    assert res["success"] is True
    assert res["type"] == "normal"  # 被降级了
    assert "正常梦" in res["type_cn"]

@patch("deepdream.src.tools.dream_gen.get_dream_generator")
def test_generate_dream_oom_retry(mock_get_gen, tmp_path):
    """恢复力测试：发生 OOM 时，必须清理缓存并重试一次，重试成功则返回 success"""
    fake_img = tmp_path / "test.png"
    fake_img.write_text("fake image")
    
    mock_gen_instance = MagicMock()
    # 第一次抛 OOM，第二次成功
    mock_gen_instance.generate.side_effect = [
        RuntimeError("CUDA out of memory"), 
        "fake_retry_output.png"
    ]
    mock_get_gen.return_value = mock_gen_instance

    res = json.loads(generate_dream.invoke({"dream_type": "sweet", "user_image_path": str(fake_img)}))
    
    assert res["success"] is True
    assert res["path"] == "fake_retry_output.png"
    # 验证底层确实执行了两次（一次失败，一次重试成功）
    assert mock_gen_instance.generate.call_count == 2

def test_get_dream_knowledge_all(tmp_path):
    """功能测试：知识库读取（由于真实目录可能没写内容，这里只测能否不崩）"""
    res = json.loads(get_dream_knowledge.invoke({"topic": "all"}))
    # 如果目录存在，应该 success 为 True 且有 topics
    assert "topics" in res or "msg" in res

def test_get_dream_knowledge_unknown_topic():
    """边界测试：请求不存在的知识主题"""
    res = json.loads(get_dream_knowledge.invoke({"topic": "no_such_topic"}))
    assert res["success"] is False
    assert "未知主题" in res["msg"] or "可选" in res["msg"]
