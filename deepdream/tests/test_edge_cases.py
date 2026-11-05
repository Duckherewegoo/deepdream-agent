def test_empty_input_handling(deepdream_engine):
    """测试空输入时 Agent 是否崩溃（对应 UI 层用户直接点发送的边界）"""
    text, _img_path, _state = deepdream_engine.chat("")
    assert text is not None
    assert isinstance(text, str)


def test_image_only_no_text(deepdream_engine, real_input_image):
    """测试只传图不传文字（UI 边界情况）"""
    text, _img_path, _state = deepdream_engine.chat_with_path("", image_path=real_input_image)
    assert text is not None
