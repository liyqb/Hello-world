"""
Data Validator - Quality validation for training data
"""

import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


class ValidationLevel(Enum):
    """验证级别"""
    ERROR = "error"      # 严重错误，必须修复
    WARNING = "warning"  # 警告，建议修复
    INFO = "info"        # 提示信息


@dataclass
class ValidationResult:
    """验证结果"""
    level: ValidationLevel
    message: str
    field: Optional[str] = None
    suggestion: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "level": self.level.value,
            "message": self.message,
            "field": self.field,
            "suggestion": self.suggestion
        }


class DataValidator:
    """数据验证器 - 检查数据质量和格式正确性"""
    
    def __init__(self, format_type: str):
        """
        初始化验证器
        
        Args:
            format_type: 数据格式类型
        """
        self.format_type = format_type.lower()
    
    def validate(self, data: Any) -> List[ValidationResult]:
        """
        验证单条数据
        
        Args:
            data: 待验证的数据
        
        Returns:
            验证结果列表
        """
        results = []
        
        if self.format_type in ['alpaca', 'chatml', 'llama2_chat', 'sharegpt']:
            results.extend(self._validate_conversation(data))
        elif self.format_type in ['openo1_sft', 'gsm8k_socratic', 'react']:
            results.extend(self._validate_cot(data))
        else:
            results.append(ValidationResult(
                level=ValidationLevel.ERROR,
                message=f"Unknown format type: {self.format_type}"
            ))
        
        # 通用验证
        results.extend(self._validate_common(data))
        
        return results
    
    def validate_batch(self, data_list: List[Any]) -> Dict[str, Any]:
        """
        批量验证数据
        
        Args:
            data_list: 数据列表
        
        Returns:
            验证报告
        """
        total = len(data_list)
        error_count = 0
        warning_count = 0
        info_count = 0
        failed_indices = []
        
        all_results = []
        
        for idx, data in enumerate(data_list):
            results = self.validate(data)
            all_results.append({"index": idx, "results": [r.to_dict() for r in results]})
            
            has_error = False
            for result in results:
                if result.level == ValidationLevel.ERROR:
                    error_count += 1
                    has_error = True
                elif result.level == ValidationLevel.WARNING:
                    warning_count += 1
                elif result.level == ValidationLevel.INFO:
                    info_count += 1
            
            if has_error:
                failed_indices.append(idx)
        
        return {
            "total": total,
            "passed": total - len(failed_indices),
            "failed": len(failed_indices),
            "error_count": error_count,
            "warning_count": warning_count,
            "info_count": info_count,
            "failed_indices": failed_indices,
            "details": all_results,
            "pass_rate": round((total - len(failed_indices)) / total * 100, 2) if total > 0 else 0
        }
    
    def _validate_common(self, data: Any) -> List[ValidationResult]:
        """通用验证规则"""
        results = []
        
        if not data:
            results.append(ValidationResult(
                level=ValidationLevel.ERROR,
                message="Data is empty or None",
                suggestion="Please provide valid data"
            ))
            return results
        
        if not isinstance(data, dict):
            results.append(ValidationResult(
                level=ValidationLevel.ERROR,
                message="Data must be a dictionary",
                suggestion="Convert data to dictionary format"
            ))
            return results
        
        # 检查是否包含非 UTF-8 字符（可能导致问题的字符）
        try:
            json.dumps(data, ensure_ascii=False)
        except Exception as e:
            results.append(ValidationResult(
                level=ValidationLevel.ERROR,
                message=f"Data contains invalid characters: {str(e)}",
                suggestion="Remove or escape special characters"
            ))
        
        return results
    
    def _validate_conversation(self, data: Dict) -> List[ValidationResult]:
        """验证对话格式数据"""
        results = []
        
        if self.format_type == 'alpaca':
            results.extend(self._validate_alpaca(data))
        elif self.format_type == 'chatml':
            results.extend(self._validate_chatml(data))
        elif self.format_type == 'llama2_chat':
            results.extend(self._validate_llama2(data))
        elif self.format_type == 'sharegpt':
            results.extend(self._validate_sharegpt(data))
        
        return results
    
    def _validate_alpaca(self, data: Dict) -> List[ValidationResult]:
        """验证 Alpaca 格式"""
        results = []
        
        # 检查必需字段
        required_fields = ['instruction', 'output']
        for field in required_fields:
            if field not in data:
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    message=f"Missing required field: {field}",
                    field=field,
                    suggestion=f"Add '{field}' field to the data"
                ))
            elif not data[field]:
                results.append(ValidationResult(
                    level=ValidationLevel.WARNING,
                    message=f"Field '{field}' is empty",
                    field=field,
                    suggestion=f"Provide content for '{field}'"
                ))
        
        # 检查 instruction 长度
        if 'instruction' in data and data['instruction']:
            inst_len = len(data['instruction'])
            if inst_len < 5:
                results.append(ValidationResult(
                    level=ValidationLevel.WARNING,
                    message="Instruction is too short",
                    field="instruction",
                    suggestion="Provide more detailed instruction (at least 5 characters)"
                ))
            elif inst_len > 1000:
                results.append(ValidationResult(
                    level=ValidationLevel.INFO,
                    message="Instruction is very long",
                    field="instruction",
                    suggestion="Consider splitting into multiple samples"
                ))
        
        # 检查 output 长度
        if 'output' in data and data['output']:
            out_len = len(data['output'])
            if out_len < 10:
                results.append(ValidationResult(
                    level=ValidationLevel.WARNING,
                    message="Output is too short",
                    field="output",
                    suggestion="Provide more detailed output (at least 10 characters)"
                ))
        
        # 检查 input 字段（可选）
        if 'input' in data and data['input']:
            if len(data['input']) < 3:
                results.append(ValidationResult(
                    level=ValidationLevel.INFO,
                    message="Input field is present but very short",
                    field="input",
                    suggestion="Consider removing input field if not needed"
                ))
        
        return results
    
    def _validate_chatml(self, data: Any) -> List[ValidationResult]:
        """验证 ChatML 格式"""
        results = []
        
        if not isinstance(data, list):
            results.append(ValidationResult(
                level=ValidationLevel.ERROR,
                message="ChatML data must be a list of messages",
                suggestion="Convert data to list format"
            ))
            return results
        
        if len(data) == 0:
            results.append(ValidationResult(
                level=ValidationLevel.ERROR,
                message="Message list is empty",
                suggestion="Add at least one user-assistant message pair"
            ))
            return results
        
        valid_roles = ['system', 'user', 'assistant']
        last_role = None
        
        for idx, msg in enumerate(data):
            if not isinstance(msg, dict):
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    message=f"Message at index {idx} is not a dictionary",
                    field=f"messages[{idx}]",
                    suggestion="Each message should be a dictionary with 'role' and 'content'"
                ))
                continue
            
            # 检查 role
            if 'role' not in msg:
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    message=f"Message at index {idx} missing 'role' field",
                    field=f"messages[{idx}].role"
                ))
            elif msg['role'] not in valid_roles:
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    message=f"Invalid role '{msg['role']}' at index {idx}",
                    field=f"messages[{idx}].role",
                    suggestion=f"Use one of: {', '.join(valid_roles)}"
                ))
            
            # 检查 content
            if 'content' not in msg:
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    message=f"Message at index {idx} missing 'content' field",
                    field=f"messages[{idx}].content"
                ))
            elif not msg['content']:
                results.append(ValidationResult(
                    level=ValidationLevel.WARNING,
                    message=f"Message at index {idx} has empty content",
                    field=f"messages[{idx}].content"
                ))
            
            # 检查角色顺序
            current_role = msg.get('role')
            if last_role and current_role:
                if last_role == current_role and last_role != 'system':
                    results.append(ValidationResult(
                        level=ValidationLevel.WARNING,
                        message=f"Consecutive messages with same role '{current_role}' at index {idx}",
                        field=f"messages[{idx}].role",
                        suggestion="Consider merging consecutive messages with the same role"
                    ))
            
            last_role = current_role
        
        # 检查是否以 assistant 结尾（期望的对话模式）
        if data and data[-1].get('role') != 'assistant':
            results.append(ValidationResult(
                level=ValidationLevel.INFO,
                message="Conversation does not end with assistant message",
                suggestion="Complete conversations should end with an assistant response"
            ))
        
        return results
    
    def _validate_llama2(self, data: str) -> List[ValidationResult]:
        """验证 Llama 2 Chat 格式"""
        results = []
        
        if not isinstance(data, str):
            results.append(ValidationResult(
                level=ValidationLevel.ERROR,
                message="Llama2 Chat data must be a string",
                suggestion="Convert data to string format"
            ))
            return results
        
        # 检查必需标记
        if '[INST]' not in data:
            results.append(ValidationResult(
                level=ValidationLevel.ERROR,
                message="Missing [INST] tag",
                suggestion="Add [INST] tag for user messages"
            ))
        
        if '[/INST]' not in data:
            results.append(ValidationResult(
                level=ValidationLevel.ERROR,
                message="Missing [/INST] tag",
                suggestion="Add [/INST] tag to close user messages"
            ))
        
        # 检查标签配对
        inst_count = data.count('[INST]')
        inst_end_count = data.count('[/INST]')
        if inst_count != inst_end_count:
            results.append(ValidationResult(
                level=ValidationLevel.ERROR,
                message=f"Mismatched INST tags: {inst_count} [INST] vs {inst_end_count} [/INST]",
                suggestion="Ensure each [INST] has a matching [/INST]"
            ))
        
        return results
    
    def _validate_sharegpt(self, data: Dict) -> List[ValidationResult]:
        """验证 ShareGPT 格式"""
        results = []
        
        if 'conversations' not in data:
            results.append(ValidationResult(
                level=ValidationLevel.ERROR,
                message="Missing 'conversations' field",
                field="conversations",
                suggestion="Add 'conversations' field containing the dialogue"
            ))
            return results
        
        convs = data['conversations']
        if not isinstance(convs, list):
            results.append(ValidationResult(
                level=ValidationLevel.ERROR,
                message="'conversations' must be a list",
                field="conversations"
            ))
            return results
        
        if len(convs) == 0:
            results.append(ValidationResult(
                level=ValidationLevel.ERROR,
                message="Conversations list is empty",
                field="conversations",
                suggestion="Add at least one conversation turn"
            ))
        
        valid_from_roles = ['human', 'gpt', 'system']
        
        for idx, conv in enumerate(convs):
            if not isinstance(conv, dict):
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    message=f"Conversation at index {idx} is not a dictionary",
                    field=f"conversations[{idx}]"
                ))
                continue
            
            if 'from' not in conv:
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    message=f"Conversation at index {idx} missing 'from' field",
                    field=f"conversations[{idx}].from"
                ))
            elif conv['from'] not in valid_from_roles:
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    message=f"Invalid 'from' value '{conv['from']}' at index {idx}",
                    field=f"conversations[{idx}].from",
                    suggestion=f"Use one of: {', '.join(valid_from_roles)}"
                ))
            
            if 'value' not in conv:
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    message=f"Conversation at index {idx} missing 'value' field",
                    field=f"conversations[{idx}].value"
                ))
            elif not conv['value']:
                results.append(ValidationResult(
                    level=ValidationLevel.WARNING,
                    message=f"Conversation at index {idx} has empty value",
                    field=f"conversations[{idx}].value"
                ))
        
        return results
    
    def _validate_cot(self, data: Dict) -> List[ValidationResult]:
        """验证思维链格式数据"""
        results = []
        
        if self.format_type == 'openo1_sft':
            results.extend(self._validate_openo1(data))
        elif self.format_type == 'gsm8k_socratic':
            results.extend(self._validate_gsm8k(data))
        elif self.format_type == 'react':
            results.extend(self._validate_react(data))
        
        return results
    
    def _validate_openo1(self, data: Dict) -> List[ValidationResult]:
        """验证 OpenO1-SFT 格式"""
        results = []
        
        required_fields = ['question', 'reasoning', 'answer']
        for field in required_fields:
            if field not in data:
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    message=f"Missing required field: {field}",
                    field=field
                ))
            elif not data[field]:
                results.append(ValidationResult(
                    level=ValidationLevel.WARNING,
                    message=f"Field '{field}' is empty",
                    field=field
                ))
        
        # 检查 reasoning 质量
        if 'reasoning' in data and data['reasoning']:
            reasoning = data['reasoning']
            if len(reasoning) < 50:
                results.append(ValidationResult(
                    level=ValidationLevel.WARNING,
                    message="Reasoning is too short for CoT",
                    field="reasoning",
                    suggestion="Provide more detailed reasoning steps (at least 50 characters)"
                ))
            
            # 检查是否包含推理关键词
            cot_keywords = ['首先', '然后', '因此', '所以', '因为', 'first', 'then', 'therefore', 'because']
            has_cot_keyword = any(kw in reasoning.lower() for kw in cot_keywords)
            if not has_cot_keyword:
                results.append(ValidationResult(
                    level=ValidationLevel.INFO,
                    message="Reasoning may lack clear logical flow",
                    field="reasoning",
                    suggestion="Consider adding logical connectors (first, then, therefore, etc.)"
                ))
        
        return results
    
    def _validate_gsm8k(self, data: Dict) -> List[ValidationResult]:
        """验证 GSM8K Socratic 格式"""
        results = []
        
        required_fields = ['question', 'dialogue', 'answer']
        for field in required_fields:
            if field not in data:
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    message=f"Missing required field: {field}",
                    field=field
                ))
        
        if 'dialogue' in data:
            dialogue = data['dialogue']
            if not isinstance(dialogue, list):
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    message="'dialogue' must be a list",
                    field="dialogue"
                ))
            elif len(dialogue) == 0:
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    message="'dialogue' is empty",
                    field="dialogue"
                ))
            else:
                # 检查对话角色
                roles = [turn.get('role') for turn in dialogue]
                if 'tutor' not in roles:
                    results.append(ValidationResult(
                        level=ValidationLevel.WARNING,
                        message="Dialogue missing 'tutor' role",
                        field="dialogue",
                        suggestion="Include tutor guidance in the dialogue"
                    ))
        
        return results
    
    def _validate_react(self, data: Dict) -> List[ValidationResult]:
        """验证 ReACT 格式"""
        results = []
        
        required_fields = ['question', 'trajectory', 'answer']
        for field in required_fields:
            if field not in data:
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    message=f"Missing required field: {field}",
                    field=field
                ))
        
        if 'trajectory' in data:
            trajectory = data['trajectory']
            if not isinstance(trajectory, list):
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    message="'trajectory' must be a list",
                    field="trajectory"
                ))
            elif len(trajectory) == 0:
                results.append(ValidationResult(
                    level=ValidationLevel.ERROR,
                    message="'trajectory' is empty",
                    field="trajectory"
                ))
            else:
                # 检查是否包含完整的 ReACT 循环
                types = [step.get('type') for step in trajectory]
                if 'thought' not in types:
                    results.append(ValidationResult(
                        level=ValidationLevel.WARNING,
                        message="Trajectory missing 'thought' step",
                        field="trajectory"
                    ))
                if 'action' not in types:
                    results.append(ValidationResult(
                        level=ValidationLevel.WARNING,
                        message="Trajectory missing 'action' step",
                        field="trajectory"
                    ))
        
        return results


def validate_file(file_path: str, format_type: str) -> Dict[str, Any]:
    """
    验证文件中的数据
    
    Args:
        file_path: 文件路径
        format_type: 数据格式
    
    Returns:
        验证报告
    """
    from .formats import load_jsonl
    
    data = load_jsonl(file_path)
    validator = DataValidator(format_type)
    return validator.validate_batch(data)


if __name__ == "__main__":
    # 测试示例
    print("Testing Data Validator...")
    
    # 测试 Alpaca 格式
    alpaca_data = {
        "instruction": "解释机器学习",
        "input": "",
        "output": "机器学习是人工智能的一个分支..."
    }
    
    validator = DataValidator("alpaca")
    results = validator.validate(alpaca_data)
    
    print(f"\nAlpaca validation results ({len(results)} issues):")
    for result in results:
        print(f"  [{result.level.value}] {result.message}")
        if result.suggestion:
            print(f"    → {result.suggestion}")
    
    # 测试 ChatML 格式
    chatml_data = [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好！有什么可以帮助你的吗？"}
    ]
    
    validator = DataValidator("chatml")
    results = validator.validate(chatml_data)
    
    print(f"\nChatML validation results ({len(results)} issues):")
    for result in results:
        print(f"  [{result.level.value}] {result.message}")
