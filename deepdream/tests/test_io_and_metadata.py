import os
import json
import pytest
from unittest.mock import patch, MagicMock

def test_output_meta_parsing(deepdream_engine, real_input_image):
    text, img_path, state = deepdream_engine.chat_with_path("生成美梦", image_path=real_input_image)
    assert img_path is not None
    
    if img_path and os.path.exists(img_path):
        meta_path = img_path.replace(".png", ".meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
                assert "dream_type" in meta

def test_custom_dream_config_passed_to_generator(chat_service):
    """真正的自定义配置测试：验证从 meta.json 读出的参数，是否原封不动传给了底层 PyTorch 生成器"""
    chat_service.last_output_path = "fake_last.png"
    
    with patch("deepdream.src.services.chat_service.load_dream_meta") as mock_meta, \
         patch("deepdream.src.services.chat_service.get_dream_generator") as mock_get_gen, \
         patch("deepdream.src.services.chat_service.Image.open"):
        
        custom_layers = ["Mixed_4b", "Mixed_5b"]
        custom_cfg = {"STEP_SIZE": "0.02"}
        mock_meta.return_value = {
            "dream_type": "crazy", 
            "config": custom_cfg, 
            "layers_used": custom_layers
        }
        
        mock_gen = MagicMock()
        mock_gen.generate.return_value = "new_dream.png"
        mock_get_gen.return_value = mock_gen
        
        chat_service.reproduce_dream(original_img=MagicMock(), new_upload_img=None)
        
        # 核心断言
        mock_gen.generate.assert_called_once()
        kwargs = mock_gen.generate.call_args.kwargs
        
        assert kwargs["dream_type"] == "crazy"
        assert kwargs["custom_layers"] == custom_layers
        assert kwargs["custom_cfg"] == custom_cfg
