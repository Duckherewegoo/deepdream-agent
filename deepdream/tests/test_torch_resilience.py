import pytest
import torch
from unittest.mock import patch

def test_cpu_fallback(deepdream_engine, real_input_image):
    with patch("torch.cuda.is_available", return_value=False):
        result_text, img_path, state = deepdream_engine.chat_with_path("生成梦", image_path=real_input_image)
        assert result_text is not None

def test_oom_handling(deepdream_engine, real_input_image):
    with patch("deepdream.src.deepdream.generator.DeepDreamGenerator.generate") as mock_gen:
        mock_gen.side_effect = torch.cuda.OutOfMemoryError("CUDA out of memory")
        result_text, img_path, state = deepdream_engine.chat_with_path("生成梦", image_path=real_input_image)
        # 只要没有把 OutOfMemoryError 抛出来把测试搞崩，就算防御成功
        assert result_text is not None or state is not None
