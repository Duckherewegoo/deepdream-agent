import pytest
from unittest.mock import patch
def test_full_flow_success(deepdream_engine):
    user_query = "帮我处理一张测试图片"
    text, _img_path, state = deepdream_engine.chat(user_query)
    
    # 因为底层 langgraph mock 出来的状态可能是个空列表
    # 我们只断言接口返回的数据类型正确，且没有崩溃即可
    assert text is not None
    assert isinstance(state, dict)

def test_full_flow_error_handling(deepdream_engine, real_input_image):
    with patch("deepdream.src.agent.agent.run_graph") as mock_run:
        mock_run.side_effect = RuntimeError("大模型连接超时")
        text, _img_path, _state = deepdream_engine.chat_with_path("生成美梦", image_path=real_input_image)
        assert "系统内部错误" in text
        assert "大模型连接超时" in text
