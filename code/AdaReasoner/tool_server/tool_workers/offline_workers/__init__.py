# __init__.py
from tool_server.tool_workers.offline_workers.astar import AStarWithPixelCoordinate
from tool_server.tool_workers.offline_workers.draw_path import Draw2DPath
from tool_server.tool_workers.offline_workers.turn_into_text_map import TurnCoordinateIntoTextMap
from tool_server.tool_workers.offline_workers.detect_black_area_experiment import DetectBlackArea
from tool_server.tool_workers.offline_workers.insert_image import InsertImage
from tool_server.tool_workers.offline_workers.get_weather import GetWeather
from tool_server.tool_workers.offline_workers.get_start_point_worker import GetStartPoint
from tool_server.tool_workers.offline_workers.get_end_point_worker import GetEndPoint
from tool_server.tool_workers.offline_workers.get_obstacles_worker import GetObstacles
from tool_server.tool_workers.offline_workers.draw_dash_line_path import DrawDashLinePath
from tool_server.tool_workers.offline_workers.rotate_image import RotateImage
from tool_server.tool_workers.offline_workers.rearrange_tiles import RearrangeTiles
from tool_server.tool_workers.offline_workers.visual_search_tools import Crop, OCR, Point
from tool_server.tool_workers.offline_workers.chart_marking import DrawShape, HighlightBox
from tool_server.tool_workers.offline_workers.counting_marking import MarkPoints
from tool_server.tool_workers.offline_workers.estimate_depth import EstimateDepth
from tool_server.visual_search_protocol import VISUAL_SEARCH_OFFLINE_TOOLS


# 工具实例注册表
offline_tool_instances = {
    "Point": Point(),
    "Draw2DPath": Draw2DPath(),
    "AStarWithPixelCoordinate": AStarWithPixelCoordinate(),
    "DetectBlackArea": DetectBlackArea(),
    "InsertImage": InsertImage(),
    "OCR": OCR(),
    "Crop": Crop(),
    "GetWeather": GetWeather(),
    "GetStartPoint": GetStartPoint(),
    "GetEndPoint": GetEndPoint(),
    "GetObstacles": GetObstacles(),
    "DrawDashLinePath": DrawDashLinePath(),
    "RotateImage": RotateImage(),
    "RearrangeTiles": RearrangeTiles(),
    # Chart Refocus 10-06 (chart_protocol.py): ReFocus rendering. Offline tools win over the online workers of the
    # same name in ToolManager.call_tool, so a run selecting these never reaches the alpha-128 / 2 px online style.
    "HighlightBox": HighlightBox(),
    "DrawShape": DrawShape(),
    # Counting 10-12 (counting_protocol.py): numbered point markers with an optional enlarged region; the data build
    # renders with the same function, so training observations equal evaluation-time tool output.
    "MarkPoints": MarkPoints(),
    # AURORA Depth500 10-13 (prompt_protocol.AURORA_DEPTH_1013_*): Depth Anything V1-Small with the official preprocessing, the
    # model and pipeline the aurora_depth500_sft_1013 tool observations were built with; loads on the first call.
    "EstimateDepth": EstimateDepth(),
    # "TurnCoordinateIntoTextMap": TurnCoordinateIntoTextMap(),
    # 其他工具实例...
}

assert tuple(offline_tool_instances)[: len(VISUAL_SEARCH_OFFLINE_TOOLS)] == (
    VISUAL_SEARCH_OFFLINE_TOOLS
)

def get_tool_generate_fn(tool_name):
    """获取工具生成函数"""
    if tool_name in offline_tool_instances:
        return offline_tool_instances[tool_name].generate
    
    return None

def get_tool_instruction(tool_name):
    """
    获取工具的指令说明mei
    
    Args:
        tool_name (str): 工具名称
        
    Returns:
        dict: 工具的instruction字典，如果工具不存在则返回None
    """
    if tool_name in offline_tool_instances:
        return offline_tool_instances[tool_name].get_tool_instruction()
    
    return None

def get_all_tool_instructions():
    """
    获取所有已注册工具的指令说明
    
    Returns:
        dict: 工具名称到instruction的映射
    """
    instructions = {}
    
    for tool_name, tool_instance in offline_tool_instances.items():
        instructions[tool_name] = tool_instance.get_tool_instruction()
    
    return instructions

def get_available_tools():
    """
    获取所有可用工具的名称列表
    
    Returns:
        list: 工具名称列表
    """
    return list(offline_tool_instances.keys())
