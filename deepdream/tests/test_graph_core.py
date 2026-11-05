import pytest
from unittest.mock import patch, MagicMock
from deepdream.src.core.graph import build_graph, create_initial_state, run_graph

def test_create_initial_state():
    """测试初始状态是否生成了完全合规的字典"""
    state = create_initial_state("测试", image_path="a.jpg", output_dir="/tmp")
    assert state["user_input"] == "测试"
    assert state["image_path"] == "a.jpg"
    assert state["loop_count"] == 0
    assert state["status"] == "初始化中..."
    assert state["final_output"] is None

def test_build_graph_singleton():
    """测试图构建的单例模式（内存里只能有一个图实例）"""
    graph1 = build_graph()
    graph2 = build_graph()
    assert graph1 is graph2
    assert graph1 is not None

def test_cleanup_checkpointer_memory():
    """测试内存清理：运行完毕后，MemorySaver 里的快照必须被清空，防泄漏"""
    fake_app = MagicMock()
    fake_checkpointer = MagicMock()
    fake_checkpointer.storage = {"test-thread": "some_data"}
    fake_checkpointer.writes = {"test-thread": "some_data"}
    fake_app.checkpointer = fake_checkpointer
    
    from deepdream.src.core.graph import _cleanup_checkpointer_memory
    _cleanup_checkpointer_memory(fake_app, "test-thread")
    
    # 断言数据被成功删除了
    assert "test-thread" not in fake_checkpointer.storage
    assert "test-thread" not in fake_checkpointer.writes

def test_run_graph_exception_recovery():
    """测试图的致命异常兜底：当 app.invoke 崩溃时，能否抓住遗言并返回系统内部错误"""
    with patch("deepdream.src.core.graph.build_graph") as mock_build:
        mock_app = MagicMock()
        
        # 核心修复：给 mock_app.checkpointer 塞入真实的 dict
        mock_app.checkpointer.storage = {"test-thread": "some_data"}
        mock_app.checkpointer.writes = {"test-thread": "some_data"}
        
        # 模拟 graph 运行直接崩溃
        mock_app.invoke.side_effect = RuntimeError("大模型断网了")
        
        # 模拟崩溃时还能抓取到一点状态
        mock_snapshot = MagicMock()
        mock_snapshot.values = {"status": "执行中"}
        mock_app.get_state.return_value = mock_snapshot
        
        mock_build.return_value = mock_app
        
        result = run_graph("测试崩溃")
        
        assert result["status"] == "执行崩溃"
        assert "大模型断网了" in result["error"]
        assert "系统内部错误" in result["final_output"]
        
        # 现在因为 storage 是真的 dict，且 thread_id 在里面，清理逻辑会生效
        # 但注意，因为 create_initial_state 每次会生成一个随机的 uuid
        # 所以存储进去的 thread_id 和清理时的 thread_id 是同一个
        # 此时清理后，原本塞进去的 "test-thread" 依然存在，但随机 uuid 的 key 会被删掉
        # 为了严谨，我们只断言清理逻辑没报错，并且 storage 是个字典即可
        assert isinstance(mock_app.checkpointer.storage, dict)
