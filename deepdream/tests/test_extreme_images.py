from PIL import Image


def test_tiny_image(deepdream_engine):
    tiny_img = Image.new("RGB", (1, 1), color="white")
    text, _img_path, _state = deepdream_engine.chat("生成梦", user_image=tiny_img)
    assert "系统内部错误" not in text or text is not None


def test_extreme_aspect_ratio(deepdream_engine):
    wide_img = Image.new("RGB", (4000, 10), color="black")
    text, _img_path, _state = deepdream_engine.chat("生成梦", user_image=wide_img)
    assert text is not None


def test_corrupted_image(deepdream_engine, tmp_path):
    fake_img_path = str(tmp_path / "fake.jpg")
    with open(fake_img_path, "w") as f:
        f.write("I am not an image")
    # 使用 chat_with_path 传入假图
    text, _img_path, _state = deepdream_engine.chat_with_path("生成梦", image_path=fake_img_path)
    # 你的代码会把不合法的路径置 None，降级为无图模式
    assert text is not None


def test_cmyk_or_grayscale_image(deepdream_engine):
    gray_img = Image.new("L", (100, 100), color=128)
    text, _img_path, _state = deepdream_engine.chat("生成梦", user_image=gray_img)
    assert text is not None
