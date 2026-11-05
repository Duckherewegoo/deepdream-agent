import pytest

def test_dream_generation_flow(deepdream_engine, real_input_image):
    result_text, output_path, state = deepdream_engine.chat_with_path(
        user_text="帮我把这张图变成美梦", 
        image_path=real_input_image
    )
    assert result_text is not None
    assert isinstance(state, dict)

def test_graph_routing_for_knowledge(deepdream_engine):
    result_text, output_path, state = deepdream_engine.chat("告诉我DeepDream的算法原理是什么？")
    assert result_text is not None

def test_context_isolation(deepdream_engine, real_input_image):
    """防污染：连续两次生成，状态不能互相干扰"""
    res1_text, res1_path, _ = deepdream_engine.chat_with_path("生成噩梦", real_input_image)
    res2_text, res2_path, _ = deepdream_engine.chat_with_path("生成美梦", real_input_image)
    
    # 因为我们的 mock_generator 会根据 dream_type 生成 mock_{dream_type}.png
    # 只要路径不一样，就说明状态是隔离的
    assert res1_path != res2_path
