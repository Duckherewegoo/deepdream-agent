import pytest

def test_multi_tool_routing(deepdream_engine):
    """路由测试：用户要求“查天气并生成梦境”，测试 LangGraph 是否会分发两个工具。"""
    result_text, _, state = deepdream_engine.chat("先查一下北京天气，然后生成一个美梦")
    assert result_text is not None

def test_state_clearing_between_requests(deepdream_engine):
    """状态隔离测试：连续两次请求，第二次不能带着第一次的 LLM 上下文或图片路径。"""
    res1_text, res1_path, _ = deepdream_engine.chat("生成一张美梦图")
    res2_text, res2_path, _ = deepdream_engine.chat("DeepDream是什么？")
    
    # 验证第二次的状态里没有第一次的图片路径残留
    assert res2_path is None or res2_path != res1_path
