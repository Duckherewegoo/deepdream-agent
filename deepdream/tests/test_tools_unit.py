import pytest
import json
from unittest.mock import patch, MagicMock
from deepdream.src.tools.calculator import scientific_calculator
from deepdream.src.tools.weather import get_weather

def test_calculator_basic():
    assert "18" in scientific_calculator.invoke({"expression": "3 * 6"})

def test_calculator_invalid():
    result = scientific_calculator.invoke({"expression": "1 + "})
    assert "计算错误" in result or '"success": false' in result

# ================= 天气工具测试 =================

def test_weather_missing_credentials():
    """边界测试：当完全没有私钥时，工具应返回 JSON 错误，而不是崩溃"""
    # 强制模拟缺失私钥和 KID
    with patch("deepdream.src.tools.weather._PRIVATE_KEY", None):
        result_str = get_weather.invoke({"city": "北京"})
        result = json.loads(result_str)
        assert result["success"] is False
        assert "缺少私钥" in result["msg"]

@patch("deepdream.src.tools.weather.requests.get")
@patch("deepdream.src.tools.weather._generate_jwt", return_value="fake_jwt_token")
def test_weather_api_success(mock_jwt, mock_requests_get):
    """功能测试：在鉴权和网络都正常时，能否正确解析和风天气的两段式返回"""
    # 伪造两段请求的返回
    mock_geo_resp = MagicMock()
    mock_geo_resp.json.return_value = {
        "code": "200",
        "location": [{"id": "101010100", "name": "北京"}]
    }
    
    mock_weather_resp = MagicMock()
    mock_weather_resp.json.return_value = {
        "code": "200",
        "now": {"text": "晴", "temp": "26"}
    }
    
    # 依次返回伪造的数据
    mock_requests_get.side_effect = [mock_geo_resp, mock_weather_resp]

    result_str = get_weather.invoke({"city": "北京"})
    result = json.loads(result_str)
    
    assert result["success"] is True
    assert result["city"] == "北京"
    assert "晴，气温26摄氏度" in result["info"]
    # 验证底层是否真的发了两次请求（geo lookup + weather now）
    assert mock_requests_get.call_count == 2

@patch("deepdream.src.tools.weather.requests.get")
@patch("deepdream.src.tools.weather._generate_jwt", return_value="fake_jwt_token")
def test_weather_network_timeout(mock_jwt, mock_requests_get):
    """恢复力测试：网络超时，是否优雅返回错误 JSON"""
    import requests
    # 模拟网络请求直接抛出 Timeout 异常
    mock_requests_get.side_effect = requests.exceptions.Timeout("Connection timed out")

    result_str = get_weather.invoke({"city": "上海"})
    result = json.loads(result_str)
    
    assert result["success"] is False
    assert "网络请求异常" in result["msg"]

@patch("deepdream.src.tools.weather.requests.get")
@patch("deepdream.src.tools.weather._generate_jwt", return_value="fake_jwt_token")
def test_weather_city_not_found(mock_jwt, mock_requests_get):
    """边界测试：查不到城市时，是否优雅返回提示"""
    mock_geo_resp = MagicMock()
    # 伪造和风天气返回空列表
    mock_geo_resp.json.return_value = {"code": "200", "location": []}
    mock_requests_get.return_value = mock_geo_resp

    result_str = get_weather.invoke({"city": "不存在的城市"})
    result = json.loads(result_str)
    
    assert result["success"] is False
    assert "未找到城市" in result["msg"]
