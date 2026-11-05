import os
import json
import pytest
from PIL import Image
from unittest.mock import patch, MagicMock
from pathlib import Path
from deepdream.src.services.chat_service import ChatService

def pytest_addoption(parser):
    parser.addoption("--real-llm", action="store_true", default=False, help="真实 LLM")

@pytest.fixture(scope="session")
def use_real_llm(request):
    return request.config.getoption("--real-llm")

@pytest.fixture
def real_input_image():
    current_dir = Path(__file__).parent
    return str(current_dir / "res" / "cat.jpg")

@pytest.fixture
def mock_generator():
    with patch("deepdream.src.deepdream.generator.DeepDreamGenerator.generate") as mock_gen:
        def fake_generate(input_path, dream_type, output_dir, custom_cfg=None, custom_layers=None):
            out_path = os.path.join(output_dir, f"mock_{dream_type}.png")
            os.makedirs(output_dir, exist_ok=True)
            Image.new("RGB", (100, 100), color="blue").save(out_path)
            meta_path = out_path.replace(".png", ".meta.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump({"dream_type": dream_type, "config": {"STEP_SIZE": "0.01"}, "input_source": input_path}, f)
            return out_path
        mock_gen.side_effect = fake_generate
        yield mock_gen

@pytest.fixture
def mock_llm():
    with patch("dashscope.Generation.call") as mock_call:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.output.text = "这是大模型的模拟回复。"
        mock_call.return_value = mock_response
        yield mock_call

@pytest.fixture
def deepdream_engine(tmp_path, use_real_llm, mock_generator, mock_llm):
    os.environ["DASHSCOPE_API_KEY"] = "fake_key"
    from deepdream.src.agent.agent import DreamAgent
    agent = DreamAgent(
        upload_dir=str(tmp_path / "uploads"),
        output_dir=str(tmp_path / "dream_outputs")
    )
    if use_real_llm:
        mock_generator.stop()
        mock_llm.stop()
    return agent

# 新增：解决 fixture 找不到的问题
@pytest.fixture
def chat_service(deepdream_engine, tmp_path):
    return ChatService(agent=deepdream_engine, upload_dir=str(tmp_path / "uploads"))
