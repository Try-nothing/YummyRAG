import logging  
import hashlib  
from pathlib import Path  
from typing import List, Dict, Any  

from langchain_text_splitters import MarkdownHeaderTextSplitter  
from langchain_core.documents import Document
from pathlib import Path  
import uuid  

logger = logging.getLogger(__name__)

class DataPreparationModule:  
    """数据准备模块 - 负责数据加载、清洗和预处理"""
    def __init__(self, data_path):
        """
        初始化数据准备模块
        
        Args:
            data_path: 数据文件夹路径
        """
        self.data_path = data_path  
        self.documents: List[Document] = [] # 原始文档
        self.chunks: List[Document] = [] # 子文档
        self.parent_child_map: Dict[str, str] = {} # 子文档 -> 原始文档的映射

    def load_documents(self) -> List[Document]:
        """
        加载文档数据
        """
        logger.info(f"正在从 {self.data_path} 加载文档。。。")

        documents = []
        data_path_obj = Path(self.data_path)

        for md_file in data_path_obj.rglob("*.md"): # 递归查找匹配指定模式的所有文件
            try:
                with open(md_file, 'r', encoding='utf-8') as f:  
                    content = f.read()  

                # 为每个父文档分配确定性的唯一ID（基于数据根目录的相对路径）
                try:  
                    # resolve: 将路径转化为绝对路径
                    data_root = Path(self.data_path).resolve()
                    # 1. 确保md_file是绝对路径 
                    # 2. 计算它相对于根目录data_root的相对路径 
                    # 3. 转换为跨平台的字符串表示 

                    # Path(md_file)→ Path("docs/report.md")
                    # .resolve()→ Path("/project/docs/report.md")
                    # .relative_to(data_root)→ Path("docs/report.md")
                    # .as_posix()→ "docs/report.md"
                    relative_path = Path(md_file).resolve().relative_to(data_root).as_posix()
                except Exception:  
                    relative_path = Path(md_file).as_posix()
                # 使用 MD5 哈希算法为相对路径字符串生成一个唯一的标识符（ID）
                parent_id = hashlib.md5(relative_path.encode("utf-8")).hexdigest()

                # 创建Document
                doc = Document(
                    page_content=content, 
                    metadata = {
                        "source": str(md_file),
                        "parent_id": parent_id, 
                        "doc_type": "parent"
                    }
                )
                documents.append(doc)

            except Exception as e:  
                logger.warning(f"读取文件 {md_file} 失败: {e}") 

        # 增强文档元数据
        for doc in documents:
            self._enhance_metadata(doc)

        self.documents = documents
        logger.info(f"成功加载 {len(documents)} 个文档")
        return documents

    def _enhance_metadata(self, doc):
        """
        增强文档元数据
        """
        file_path = Path(doc.metadata.get("source",""))
        path_parts = file_path.parts  # Path("/home/user/documents/report.txt") ---> ('/', 'home', 'user', 'documents', 'report.txt')

        # 提取菜品分类
        category_mapping = {
            "meat_dish": "荤菜",
            "vegetable_dis": "素菜",
            "soup": "汤品",
            "dessert": "甜品",
            "breakfast": "早餐",
            "staple": "主食",
            "aquatic": "水产",
            "condiment": "调料",
            "drink": "饮品",
        }

        doc.metadata["category"] = "其他"
        for key, value in category_mapping.items():
            if key in path_parts:
                doc.metadata["category"] = value  
                break  

        
        # 提取菜名称
        content = doc.page_content
        if '★★★★★' in content:
            doc.metadata['difficulty'] = '非常困难'
        elif '★★★★' in content:
            doc.metadata['difficulty'] = '困难'
        elif '★★★' in content:
            doc.metadata['difficulty'] = '中等'
        elif '★★' in content:
            doc.metadata['difficulty'] = '简单'
        elif '★' in content:
            doc.metadata['difficulty'] = '非常简单'
        else:
            doc.metadata['difficulty'] = '未知'

    def chunk_documents(self) -> List[Document]:
        """
        Markdown结构感知分块
        """
        logger.info("正在进行Markdown结构分块")

        if not self.documents:
            raise ValueError("请先加载文档")

        # 使用Markdown标题分割器
        chunks = self._markdown_header_split()

        # 为每个chunk添加基础元数据
        for i, chunk in enumerate(chunks):
            if "chunk_id" not in chunk.metadata:
                chunk.metadata["chunk_id"] = str(uuid.uuid4())
            chunk.metadata['batch_index'] = i  
            chunk.metadata['chunk_size'] = len(chunk.page_content)

        self.chunks = chunks
        logger.info(f"Markdown分块完成，共生成 {len(chunks)} 个chunk")
        return chunks  

    def _markdown_header_split(self) -> List[Document]:
        """
        使用Markdown标题分割器进行结构化分割
        """
        headers_to_split_on = [
            ("#", "主标题"), 
            ("##", "二级标题"),
            ("###", "三级标题")
        ]

        # Markdown分割器
        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on = headers_to_split_on,
            strip_headers=False  
        )

        all_chunks = []

        for doc in self.documents:
            try:  
                # 检查文档内容是否包含Markdown标题
                content_preview = doc.page_content[:200]
                # 将文本切分为句子，然后检查每一句中是否出现标题
                has_headers = any(line.strip().startswith("#") for line in content_preview.split("\n"))

                if not has_headers:
                    logger.warning(f"文档 {doc.metadata.get('dish_name', '未知')} 中没有发现Markdown标题")
                    logger.debug(f"内容预览: {content_preview}")

                # 对每个Markdown进行分割
                md_chunks = markdown_splitter.split_text(doc.page_content)

                logger.debug(f"文档 {doc.metadata.get('dish_name', '未知')} 分割成 {len(md_chunks)} 个chunk")

                # 如果没有分割成功，说明文档可能没有标题结构
                if len(md_chunks) <= 1:
                    logger.warning(f"文档 {doc.metadata.get('dish_name', '未知')} 未能按标题分割，可能缺少标题结构")

                # 为每个子块建立与父文档的关系
                parent_id = doc.metadata["parent_id"]

                for i, chunk in enumerate(md_chunks):
                    # 为子块分配唯一ID
                    child_id = str(uuid.uuid4())

                    # 合并原文档元数据和新的标题元数据
                    chunk.metadata.update(doc.metadata)
                    chunk.metadata.update({
                        "chunk_id": child_id, 
                        "parent_id": parent_id, 
                        "doc_type": "child",
                        "chunk_index": i
                    })

                    # 建立父子映射关系
                    self.parent_child_map[child_id] = parent_id

                all_chunks.extend(md_chunks)

            except Exception as e:  
                logger.warning(f"文档 {doc.metadata.get('source', '未知')} Markdown分割失败: {e}")
                # 如果Markdown分割失败，将整个文档作为一个chunk
                all_chunks.append(doc)

        logger.info(f"Markdown结构分割完成，生成 {len(all_chunks)} 个结构化块")
        return all_chunks

    def filter_documents_by_category(self, category) -> List[Document]:
        """
        按分类过滤文档
        """
        return [doc for doc in self.documents if doc.metadata.get('category')==category]

    def filter_documents_by_difficulty(self, difficulty) -> List[Document]:
        """
        按难度过滤文档
        """
        return [doc for doc in self.documents if doc.metadata.get("difficulty") == difficulty]

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计数据
        """
        if not self.documents:
            return {}

        categories = {}
        difficulties = {}

        for doc in self.documents:
            category = doc.metadata.get("category", "未知")
            categories[category] = categories.get("category", 0) + 1

            difficulty = doc.metadata.get("difficulty", "未知")
            difficulties[difficulty] = difficulties.get(difficulty, 0) + 1

        return {
            "total_documents": len(self.documents),
            "total_chunks": len(self.chunks), 
            "categories": len(categories), 
            "difficulties": len(difficulties), 
            "avg_chunk_size": sum(chunk.metadata.get('chunk_size', 0) for chunk in self.chunks) / len(self.chunks) if self.chunks else 0
        }

    def export_metadata(self, output_path):
        """
        导出元数据到JSON文件
        """
        import json  

        metadata_list = []
        for doc in self.documents:
            metadata_list.append({
                'source': doc.metadata.get('source'),
                'dish_name': doc.metadata.get('dish_name'),
                'category': doc.metadata.get('category'),
                'difficulty': doc.metadta.get('difficulty'),
                'content_length': len(doc.page_content)
            })
        
        with open(output_path, 'w', encoding='utf-8') as f: 
            json.dump(metadata_list, f, ensure_ascii=False, indent=2)

        logger.info(f"元数据已导出到: {output_path}")

    def get_parent_documents(self, child_chunks) -> List[Document]:
        """
        根据子块获取对应的父文档（智能去重）
        """

        # 统计每个父文档被匹配的次数（相关性指标）
        parent_relevance = {}
        parent_docs_map = {}

        # 收集所有相关的父文档ID和相关性分数
        for chunk in child_chunks:
            parent_id = chunk.metadata.get('parent_id')
            if parent_id: 
                # 增加相关性计数
                parent_relevance[parent_id] = parent_relevance.get(parent_id,0)+1

                # 缓存父文档
                if parent_id not in parent_docs_map:
                    for doc in self.documents:
                        if doc.metadata.get('parent_id') == parent_id:  
                            parent_docs_map[parent_id] = doc  
                            break  


        # 按相关性排序
        sorted_parent_ids = sorted(
            parent_relevance.keys(),
            key=lambda x: parent_relevance[x],
            reverse=True
        )

        # 构建去重后的父文档列表
        parent_docs = []
        for parent_id in sorted_parent_ids:
            if parent_id in parent_docs_map:
                parent_docs.append(parent_docs_map[parent_id])

        # 收集父文档名称和相关性信息用于日志
        parent_info = []
        for doc in parent_docs:
            dish_name = doc.metadata.get('dish_name', '未知菜品')
            parent_id = doc.metadata.get('parent_id')
            relevance_count = parent_relevance.get(parent_id, 0)
            parent_info.append(f"{dish_name}({relevance_count}块)")

        logger.info(f"从 {len(child_chunks)} 个子块中找到 {len(parent_docs)} 个去重父文档: {', '.join(parent_info)}")
        return parent_docs