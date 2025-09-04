import logging  
from typing import List  
from pathlib import Path  

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS  
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

class IndexConstructionModule:
    """
    索引构建模块 - 负责向量化和索引构建
    """
    def __init__(self, model_name="../bge-small-zh-v1.5", index_save_path='./vector_index'):
        """
        初始化索引构建模块
        """
        self.model_name = model_name
        self.index_save_path = index_save_path
        self.embeddings = None  
        self.vectorstore = None
        self.setup_embeddings()

    def setup_embeddings(self):
        """
        初始化嵌入模型
        """
        logger.info(f"正在初始化嵌入模型: {self.model_name}")

        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name, 
            model_kwargs={'device':'cpu'},
            encode_kwargs={'normalize_embeddings':True}
        )

        logger.info("嵌入模型初始化成果")

    def build_vector_index(self, chunks) -> FAISS:  
        """
        构建向量索引
        """
        logger.info("正在构建FAISS向量索引")

        if not chunks:  
            raise ValueError("文档块列表不能为空")

        self.vectorstore = FAISS.from_documents(
            documents=chunks, 
            embedding=self.embeddings,  
        )

        logger.info(f"向量索引构建完成，包含 {len(chunks)} 个向量")
        return self.vectorstore

    def add_documents(self, new_chunks):
        """
        向现有索引添加文档
        """
        if not self.vectorstore:
            raise ValueError("请先构建向量索引")
        
        logger.info(f"正在添加 {len(new_chunks)} 个新文档到索引")
        self.vectorstore.add_documents(new_chunks)
        logger.info(f"新文档添加完成")

    def save_index(self):
        """
        保存向量索引到配置的路径
        """
        Path(self.index_save_path).mkdir(parents=True, exist_ok=True) # 如果它的上级目录不存在

        self.vectorstore.save_local(self.index_save_path)
        logger.info(f"向量索引已保存到: {self.index_save_path}")

    def load_index(self):
        """
        从配置的路径加载向量索引
        """
        if not self.embeddings:
            self.setup_embeddings

        if not Path(self.index_save_path).exists():
            logger.info(f"索引路径不存在: {self.index_save_path}，将构建新索引")
            return None  

        try:  
            self.vectorstore = FAISS.load_local(
                self.index_save_path, 
                self.embeddings, 
                allow_dangerous_deserialization=True
            )
            logger.info(f"向量索引已从 {self.index_save_path} 加载")
            return self.vectorstore

        except Exception as e:  
            logger.warning(f"加载向量索引失败: {e}，将构建新索引")
            return None  

    def similarity_search(self, query, k=5):
        """
        相似度搜索
        """
        if not self.vectorstore:
            raise ValueError("请先构建或加载向量索引")
        
        return self.vectorstore.similarity_search(query, k=k)