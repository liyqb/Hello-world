"""
Data Editor - Core editing functionality for training data
"""

import json
import os
from typing import List, Dict, Any, Optional, Callable
from datetime import datetime

from .formats import (
    FormatType,
    Conversation,
    CoTSample,
    Message,
    get_format,
    convert_format,
    load_jsonl,
    save_jsonl,
)


class DataEditor:
    """数据编辑器 - 提供数据的增删改查、格式转换等功能"""
    
    def __init__(self, dataset_name: str = "default"):
        self.dataset_name = dataset_name
        self.data: List[Any] = []
        self.format_type: Optional[str] = None
        self.created_at = datetime.now()
        self.modified_at = datetime.now()
        self.metadata: Dict[str, Any] = {}
    
    def load(self, file_path: str, format_type: str) -> 'DataEditor':
        """
        从文件加载数据
        
        Args:
            file_path: 文件路径
            format_type: 数据格式 (alpaca, chatml, llama2_chat, sharegpt, etc.)
        
        Returns:
            self
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        self.format_type = format_type.lower()
        
        # 根据文件扩展名选择加载方式
        if file_path.endswith('.jsonl'):
            self.data = load_jsonl(file_path)
        elif file_path.endswith('.json'):
            with open(file_path, 'r', encoding='utf-8') as f:
                content = json.load(f)
                self.data = content if isinstance(content, list) else [content]
        else:
            # 默认按 JSONL 处理
            self.data = load_jsonl(file_path)
        
        self.metadata['source_file'] = file_path
        self.modified_at = datetime.now()
        
        return self
    
    def save(self, file_path: str, format_type: Optional[str] = None) -> None:
        """
        保存数据到文件
        
        Args:
            file_path: 输出文件路径
            format_type: 目标格式（可选，不指定则使用当前格式）
        """
        target_format = format_type.lower() if format_type else self.format_type
        
        if not target_format:
            raise ValueError("Format type must be specified")
        
        save_jsonl(self.data, file_path)
        self.metadata['last_saved_file'] = file_path
        self.metadata['last_saved_format'] = target_format
        self.modified_at = datetime.now()
    
    def add(self, item: Any, index: Optional[int] = None) -> 'DataEditor':
        """
        添加单条数据
        
        Args:
            item: 数据项
            index: 插入位置（None 表示追加到末尾）
        
        Returns:
            self
        """
        if index is not None:
            self.data.insert(index, item)
        else:
            self.data.append(item)
        
        self.modified_at = datetime.now()
        return self
    
    def add_batch(self, items: List[Any]) -> 'DataEditor':
        """批量添加数据"""
        self.data.extend(items)
        self.modified_at = datetime.now()
        return self
    
    def remove(self, index: int) -> Any:
        """
        删除指定索引的数据
        
        Args:
            index: 数据索引
        
        Returns:
            被删除的数据项
        """
        if index < 0 or index >= len(self.data):
            raise IndexError(f"Index out of range: {index}")
        
        removed = self.data.pop(index)
        self.modified_at = datetime.now()
        return removed
    
    def update(self, index: int, item: Any) -> 'DataEditor':
        """
        更新指定索引的数据
        
        Args:
            index: 数据索引
            item: 新数据项
        
        Returns:
            self
        """
        if index < 0 or index >= len(self.data):
            raise IndexError(f"Index out of range: {index}")
        
        self.data[index] = item
        self.modified_at = datetime.now()
        return self
    
    def get(self, index: int) -> Any:
        """获取指定索引的数据"""
        if index < 0 or index >= len(self.data):
            raise IndexError(f"Index out of range: {index}")
        return self.data[index]
    
    def filter(self, predicate: Callable[[Any], bool]) -> 'DataEditor':
        """
        过滤数据
        
        Args:
            predicate: 过滤函数
        
        Returns:
            self
        """
        self.data = [item for item in self.data if predicate(item)]
        self.modified_at = datetime.now()
        return self
    
    def search(self, keyword: str, fields: Optional[List[str]] = None) -> List[int]:
        """
        搜索包含关键词的数据
        
        Args:
            keyword: 搜索关键词
            fields: 搜索的字段列表（None 表示搜索所有文本字段）
        
        Returns:
            匹配的数据索引列表
        """
        results = []
        keyword_lower = keyword.lower()
        
        for idx, item in enumerate(self.data):
            if self._contains_keyword(item, keyword_lower, fields):
                results.append(idx)
        
        return results
    
    def _contains_keyword(self, item: Any, keyword: str, fields: Optional[List[str]] = None) -> bool:
        """检查数据项是否包含关键词"""
        def search_in_value(value: Any) -> bool:
            if isinstance(value, str):
                return keyword in value.lower()
            elif isinstance(value, dict):
                return any(search_in_value(v) for v in value.values())
            elif isinstance(value, list):
                return any(search_in_value(v) for v in value)
            return False
        
        if fields:
            for field in fields:
                if field in item and search_in_value(item[field]):
                    return True
            return False
        else:
            return search_in_value(item)
    
    def convert_format(self, target_format: str) -> 'DataEditor':
        """
        转换数据格式
        
        Args:
            target_format: 目标格式
        
        Returns:
            self
        """
        if not self.format_type:
            raise ValueError("Source format type not set")
        
        converted_data = []
        for item in self.data:
            try:
                converted = convert_format(item, self.format_type, target_format)
                converted_data.append(converted)
            except Exception as e:
                print(f"Warning: Failed to convert item at index {len(converted_data)}: {e}")
                converted_data.append(item)  # 保持原数据
        
        self.data = converted_data
        self.format_type = target_format.lower()
        self.modified_at = datetime.now()
        
        return self
    
    def transform(self, func: Callable[[Any], Any]) -> 'DataEditor':
        """
        对每条数据应用转换函数
        
        Args:
            func: 转换函数
        
        Returns:
            self
        """
        self.data = [func(item) for item in self.data]
        self.modified_at = datetime.now()
        return self
    
    def deduplicate(self, key_fields: Optional[List[str]] = None) -> 'DataEditor':
        """
        去重
        
        Args:
            key_fields: 用于比较的字段（None 表示比较整个对象）
        
        Returns:
            self
        """
        seen = set()
        unique_data = []
        
        for item in self.data:
            if key_fields:
                key = tuple(str(item.get(field, '')) for field in key_fields)
            else:
                key = json.dumps(item, sort_keys=True, ensure_ascii=False)
            
            if key not in seen:
                seen.add(key)
                unique_data.append(item)
        
        self.data = unique_data
        self.modified_at = datetime.now()
        return self
    
    def sample(self, n: int, random: bool = False) -> List[Any]:
        """
        采样数据
        
        Args:
            n: 采样数量
            random: 是否随机采样
        
        Returns:
            采样结果
        """
        import random as rand
        
        if n >= len(self.data):
            return self.data.copy()
        
        if random:
            return rand.sample(self.data, n)
        else:
            return self.data[:n]
    
    def statistics(self) -> Dict[str, Any]:
        """
        获取数据统计信息
        
        Returns:
            统计信息字典
        """
        stats = {
            'total_count': len(self.data),
            'format_type': self.format_type,
            'created_at': self.created_at.isoformat(),
            'modified_at': self.modified_at.isoformat(),
        }
        
        # 根据格式类型计算特定统计
        if self.format_type in ['alpaca', 'chatml', 'llama2_chat', 'sharegpt']:
            # 对话格式统计
            total_tokens = 0
            max_turns = 0
            
            for item in self.data:
                turns = self._count_turns(item)
                max_turns = max(max_turns, turns)
                tokens = self._estimate_tokens(item)
                total_tokens += tokens
            
            stats['avg_turns'] = round(sum(self._count_turns(item) for item in self.data) / len(self.data), 2) if self.data else 0
            stats['max_turns'] = max_turns
            stats['estimated_total_tokens'] = total_tokens
            stats['avg_tokens_per_sample'] = round(total_tokens / len(self.data), 2) if self.data else 0
        
        elif self.format_type in ['openo1_sft', 'gsm8k_socratic', 'react']:
            # CoT 格式统计
            avg_reasoning_len = 0
            if self.data:
                reasoning_lengths = []
                for item in self.data:
                    if 'reasoning' in item:
                        reasoning_lengths.append(len(item['reasoning']))
                    elif 'steps' in item and item['steps']:
                        reasoning_lengths.append(sum(len(s.get('content', '')) for s in item['steps']))
                
                if reasoning_lengths:
                    avg_reasoning_len = round(sum(reasoning_lengths) / len(reasoning_lengths), 2)
            
            stats['avg_reasoning_length'] = avg_reasoning_len
        
        return stats
    
    def _count_turns(self, item: Dict) -> int:
        """计算对话轮数"""
        if 'messages' in item:
            return len(item['messages']) // 2
        elif 'conversations' in item:
            return len(item['conversations']) // 2
        return 1
    
    def _estimate_tokens(self, item: Dict) -> int:
        """估算 token 数量（简单按字符数/4 估算）"""
        text = json.dumps(item, ensure_ascii=False)
        return len(text) // 4
    
    def export_report(self, output_file: str) -> None:
        """导出统计报告"""
        stats = self.statistics()
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("Training Data Statistics Report\n")
            f.write("=" * 60 + "\n\n")
            
            for key, value in stats.items():
                f.write(f"{key}: {value}\n")
            
            f.write("\n" + "=" * 60 + "\n")
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, index: int) -> Any:
        return self.get(index)
    
    def __iter__(self):
        return iter(self.data)
    
    def __repr__(self) -> str:
        return f"DataEditor(dataset='{self.dataset_name}', count={len(self.data)}, format={self.format_type})"
