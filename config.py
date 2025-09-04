from dataclasses import dataclass
from typing import Dict, Any  

# @dataclass是 Python 中的一个装饰器，用于自动生成特殊方法（如 __init__、__repr__等）来简化类的定义。
@dataclass  
class RAGConfig:

    # 路径配置（存储文档数据和索引文件的路径）
    data_path: str = "./cook" # 数据目录路径，默认为相对路径
    index_save_path: str = "./vector_index"  # 向量索引保存路径，默认为当前目录下的vector_index

    # 模型配置（嵌入模型和LLM模型名称）
    embedding_model: str = "../bge-small-zh-v1.5"
    llm_model: str = "deepseek-chat"
    # 检索配置（控制检索行为）
    top_k: int = 3

    temperature: float = 0.1
    max_tokens: int = 2048

    def __post_init__(self):
        """初始化后的处理（可选方法）
        
        在实例创建后自动调用，可用于数据验证或复杂初始化逻辑。
        当前为空实现，可根据需要扩展。
        """
        pass  

    @classmethod  
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'RAGConfig':
        """从字典创建配置对象
        
        参数:
            config_dict (Dict[str, Any]): 包含配置键值对的字典
            
        返回:
            RAGConfig: 根据字典创建的配置实例
        """
        return cls(**config_dict)

    def to_dict(self) -> Dict[str, Any]:
        """将配置对象转换为字典
        
        返回:
            Dict[str, Any]: 包含配置信息的字典
        """
        return {
            "data_path": self.data_path, 
            "index_save_path": self.index_save_path,  
            "embedding_model": self.embedding_model,  
            "llm_model": self.llm_model,  
            "top_k": self.top_k,  
            "temperature": self.temperature,  
            "max_tokens": self.max_tokens,  
        }
        
# 默认配置实例
DEFAULT_CONFIG = RAGConfig()