import pytest
import json
from deepdream.src.tools.calculator import scientific_calculator

def test_calculator_sandbox_security():
    """安全测试：尝试通过 eval 执行系统命令，必须被 builtins 拦截"""
    # 这是一个典型的注入攻击 payload
    malicious_expr = "__import__('os').system('echo hacked')"
    
    result_str = scientific_calculator.invoke({"expression": malicious_expr})
    result = json.loads(result_str)
    
    # 必须返回失败，且包含报错信息（比如 name '__import__' is not defined）
    assert result["success"] is False
    assert "error" in result

def test_calculator_math_functions():
    """功能测试：验证复杂的数学函数调用"""
    res1 = json.loads(scientific_calculator.invoke({"expression": "sqrt(16) + sin(pi/2)"}))
    assert res1["success"] is True
    assert res1["result"] == 5.0

    res2 = json.loads(scientific_calculator.invoke({"expression": "factorial(5)"}))
    assert res2["result"] == 120
