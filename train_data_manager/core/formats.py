"""
Training Data Format Definitions and Converters
支持多种主流对话模式和思维链数据格式
"""

import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from enum import Enum


class FormatType(Enum):
    """支持的数据格式类型"""
    ALPACA = "alpaca"
    CHATML = "chatml"
    LLAMA2_CHAT = "llama2_chat"
    SHAREGPT = "sharegpt"
    OPENO1_SFT = "openo1_sft"
    GSM8K_SOCRATIC = "gsm8k_socratic"
    REACT = "react"


@dataclass
class Message:
    """单条消息"""
    role: str
    content: str
    name: Optional[str] = None


@dataclass
class Conversation:
    """对话样本"""
    messages: List[Message]
    system: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class CoTSample:
    """思维链样本"""
    question: str
    reasoning: str
    answer: str
    steps: Optional[List[Dict[str, str]]] = None
    metadata: Optional[Dict[str, Any]] = None


class BaseFormat:
    """基础格式类"""
    
    @staticmethod
    def validate(data: Any) -> bool:
        raise NotImplementedError
    
    @staticmethod
    def to_internal(data: Any) -> Any:
        raise NotImplementedError
    
    @staticmethod
    def from_internal(internal_data: Any) -> Any:
        raise NotImplementedError


class AlpacaFormat(BaseFormat):
    """
    Alpaca 格式
    {
        "instruction": "...",
        "input": "...",
        "output": "..."
    }
    """
    
    @staticmethod
    def validate(data: Dict) -> bool:
        return isinstance(data, dict) and "instruction" in data and "output" in data
    
    @staticmethod
    def to_internal(data: Dict) -> Conversation:
        messages = []
        instruction = data.get("instruction", "")
        input_text = data.get("input", "")
        output_text = data.get("output", "")
        
        # 构建 prompt
        if input_text:
            user_content = f"{instruction}\n\nInput:\n{input_text}"
        else:
            user_content = instruction
        
        messages.append(Message(role="user", content=user_content))
        messages.append(Message(role="assistant", content=output_text))
        
        return Conversation(messages=messages)
    
    @staticmethod
    def from_internal(conv: Conversation) -> Dict:
        if len(conv.messages) < 2:
            return {"instruction": "", "input": "", "output": ""}
        
        user_msg = conv.messages[0]
        assistant_msg = conv.messages[1]
        
        # 尝试解析 instruction 和 input
        content = user_msg.content
        if "\n\nInput:\n" in content:
            parts = content.split("\n\nInput:\n")
            instruction = parts[0]
            input_text = parts[1] if len(parts) > 1 else ""
        else:
            instruction = content
            input_text = ""
        
        return {
            "instruction": instruction,
            "input": input_text,
            "output": assistant_msg.content
        }


class ChatMLFormat(BaseFormat):
    """
    ChatML 格式
    [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
    ]
    """
    
    @staticmethod
    def validate(data: Any) -> bool:
        if not isinstance(data, list):
            return False
        for item in data:
            if not isinstance(item, dict) or "role" not in item or "content" not in item:
                return False
        return True
    
    @staticmethod
    def to_internal(data: List[Dict]) -> Conversation:
        messages = []
        system = None
        
        for item in data:
            role = item.get("role", "user")
            content = item.get("content", "")
            name = item.get("name")
            
            if role == "system":
                system = content
            else:
                messages.append(Message(role=role, content=content, name=name))
        
        return Conversation(messages=messages, system=system)
    
    @staticmethod
    def from_internal(conv: Conversation) -> List[Dict]:
        result = []
        
        if conv.system:
            result.append({"role": "system", "content": conv.system})
        
        for msg in conv.messages:
            item = {"role": msg.role, "content": msg.content}
            if msg.name:
                item["name"] = msg.name
            result.append(item)
        
        return result


class Llama2ChatFormat(BaseFormat):
    """
    Llama 2 Chat 格式
    <s>[INST] <<SYS>>
    system message
    <</SYS>>
    
    user message
    [/INST] assistant message </s>
    """
    
    @staticmethod
    def validate(data: str) -> bool:
        return isinstance(data, str) and "[INST]" in data and "[/INST]" in data
    
    @staticmethod
    def to_internal(data: str) -> Conversation:
        import re
        
        messages = []
        system = None
        
        # 提取 system message
        sys_match = re.search(r'<<SYS>>\n(.*?)\n<</SYS>>', data, re.DOTALL)
        if sys_match:
            system = sys_match.group(1).strip()
            data = data.replace(sys_match.group(0), "").strip()
        
        # 提取用户和助手消息
        pattern = r'\[INST\](.*?)\[/INST\](.*?)(?:</s>|$)'
        matches = re.findall(pattern, data, re.DOTALL)
        
        for user_content, assistant_content in matches:
            messages.append(Message(role="user", content=user_content.strip()))
            messages.append(Message(role="assistant", content=assistant_content.strip()))
        
        return Conversation(messages=messages, system=system)
    
    @staticmethod
    def from_internal(conv: Conversation) -> str:
        result = "<s>"
        
        if conv.system:
            result += f"[INST] <<SYS>>\n{conv.system}\n<</SYS>>\n\n"
        else:
            result += "[INST] "
        
        # 成对处理消息
        i = 0
        while i < len(conv.messages):
            if conv.messages[i].role == "user":
                user_content = conv.messages[i].content
                
                if i + 1 < len(conv.messages) and conv.messages[i + 1].role == "assistant":
                    assistant_content = conv.messages[i + 1].content
                    result += f"{user_content} [/INST] {assistant_content} </s><s>[INST] "
                    i += 2
                else:
                    result += f"{user_content} [/INST] "
                    i += 1
            else:
                i += 1
        
        # 移除末尾多余的标记
        result = result.rstrip("<s>[INST] ").rstrip()
        if not result.endswith("</s>"):
            result += "</s>"
        
        return result


class ShareGPTFormat(BaseFormat):
    """
    ShareGPT 格式
    {
        "conversations": [
            {"from": "human", "value": "..."},
            {"from": "gpt", "value": "..."}
        ]
    }
    """
    
    @staticmethod
    def validate(data: Dict) -> bool:
        return isinstance(data, dict) and "conversations" in data and isinstance(data["conversations"], list)
    
    @staticmethod
    def to_internal(data: Dict) -> Conversation:
        messages = []
        convs = data.get("conversations", [])
        
        for item in convs:
            from_role = item.get("from", "human")
            value = item.get("value", "")
            
            # 映射角色
            if from_role == "human":
                role = "user"
            elif from_role == "gpt":
                role = "assistant"
            elif from_role == "system":
                role = "system"
            else:
                role = from_role
            
            messages.append(Message(role=role, content=value))
        
        # 检查是否有 system 消息
        system = None
        non_system_messages = []
        for msg in messages:
            if msg.role == "system":
                system = msg.content
            else:
                non_system_messages.append(msg)
        
        return Conversation(messages=non_system_messages, system=system)
    
    @staticmethod
    def from_internal(conv: Conversation) -> Dict:
        conversations = []
        
        if conv.system:
            conversations.append({"from": "system", "value": conv.system})
        
        for msg in conv.messages:
            if msg.role == "user":
                from_role = "human"
            elif msg.role == "assistant":
                from_role = "gpt"
            else:
                from_role = msg.role
            
            conversations.append({"from": from_role, "value": msg.content})
        
        return {"conversations": conversations}


class OpenO1SFTFormat(BaseFormat):
    """
    OpenO1-SFT 格式 (思维链)
    {
        "question": "...",
        "reasoning": "...",
        "answer": "..."
    }
    """
    
    @staticmethod
    def validate(data: Dict) -> bool:
        return isinstance(data, dict) and "question" in data and "reasoning" in data and "answer" in data
    
    @staticmethod
    def to_internal(data: Dict) -> CoTSample:
        return CoTSample(
            question=data.get("question", ""),
            reasoning=data.get("reasoning", ""),
            answer=data.get("answer", ""),
            steps=data.get("steps"),
            metadata=data.get("metadata")
        )
    
    @staticmethod
    def from_internal(cot: CoTSample) -> Dict:
        result = {
            "question": cot.question,
            "reasoning": cot.reasoning,
            "answer": cot.answer
        }
        if cot.steps:
            result["steps"] = cot.steps
        if cot.metadata:
            result["metadata"] = cot.metadata
        return result


class GSM8KSocraticFormat(BaseFormat):
    """
    GSM8K Socratic 格式 (逐步推理对话)
    {
        "question": "...",
        "dialogue": [
            {"role": "tutor", "content": "..."},
            {"role": "student", "content": "..."}
        ],
        "answer": "..."
    }
    """
    
    @staticmethod
    def validate(data: Dict) -> bool:
        return isinstance(data, dict) and "question" in data and "dialogue" in data and "answer" in data
    
    @staticmethod
    def to_internal(data: Dict) -> CoTSample:
        dialogue = data.get("dialogue", [])
        steps = []
        
        for turn in dialogue:
            steps.append({
                "role": turn.get("role", "tutor"),
                "content": turn.get("content", "")
            })
        
        # 将对话合并为 reasoning
        reasoning = "\n".join([f"{s['role']}: {s['content']}" for s in steps])
        
        return CoTSample(
            question=data.get("question", ""),
            reasoning=reasoning,
            answer=data.get("answer", ""),
            steps=steps,
            metadata=data.get("metadata")
        )
    
    @staticmethod
    def from_internal(cot: CoTSample) -> Dict:
        dialogue = []
        if cot.steps:
            for step in cot.steps:
                dialogue.append({
                    "role": step.get("role", "tutor"),
                    "content": step.get("content", "")
                })
        
        return {
            "question": cot.question,
            "dialogue": dialogue,
            "answer": cot.answer,
            "metadata": cot.metadata
        }


class ReACTFormat(BaseFormat):
    """
    ReACT 格式 (Thought/Action/Observation)
    {
        "question": "...",
        "trajectory": [
            {"type": "thought", "content": "..."},
            {"type": "action", "content": "..."},
            {"type": "observation", "content": "..."}
        ],
        "answer": "..."
    }
    """
    
    @staticmethod
    def validate(data: Dict) -> bool:
        return isinstance(data, dict) and "question" in data and "trajectory" in data and "answer" in data
    
    @staticmethod
    def to_internal(data: Dict) -> CoTSample:
        trajectory = data.get("trajectory", [])
        steps = []
        
        for step in trajectory:
            steps.append({
                "type": step.get("type", "thought"),
                "content": step.get("content", "")
            })
        
        # 将轨迹合并为 reasoning
        reasoning_parts = []
        for step in steps:
            reasoning_parts.append(f"{step['type'].capitalize()}: {step['content']}")
        reasoning = "\n".join(reasoning_parts)
        
        return CoTSample(
            question=data.get("question", ""),
            reasoning=reasoning,
            answer=data.get("answer", ""),
            steps=steps,
            metadata=data.get("metadata")
        )
    
    @staticmethod
    def from_internal(cot: CoTSample) -> Dict:
        trajectory = []
        if cot.steps:
            for step in cot.steps:
                trajectory.append({
                    "type": step.get("type", "thought"),
                    "content": step.get("content", "")
                })
        
        return {
            "question": cot.question,
            "trajectory": trajectory,
            "answer": cot.answer,
            "metadata": cot.metadata
        }


# 格式注册表
FORMAT_REGISTRY = {
    FormatType.ALPACA: AlpacaFormat,
    FormatType.CHATML: ChatMLFormat,
    FormatType.LLAMA2_CHAT: Llama2ChatFormat,
    FormatType.SHAREGPT: ShareGPTFormat,
    FormatType.OPENO1_SFT: OpenO1SFTFormat,
    FormatType.GSM8K_SOCRATIC: GSM8KSocraticFormat,
    FormatType.REACT: ReACTFormat,
}


def get_format(format_type: str) -> BaseFormat:
    """获取格式处理器"""
    try:
        fmt_type = FormatType(format_type.lower())
        return FORMAT_REGISTRY[fmt_type]
    except (ValueError, KeyError):
        raise ValueError(f"Unsupported format: {format_type}. Supported formats: {[f.value for f in FormatType]}")


def convert_format(data: Any, from_format: str, to_format: str) -> Any:
    """
    在不同格式之间转换数据
    
    Args:
        data: 输入数据
        from_format: 源格式
        to_format: 目标格式
    
    Returns:
        转换后的数据
    """
    from_fmt = get_format(from_format)
    to_fmt = get_format(to_format)
    
    # 确定数据类型（对话或 CoT）
    conversation_formats = [FormatType.ALPACA, FormatType.CHATML, FormatType.LLAMA2_CHAT, FormatType.SHAREGPT]
    cot_formats = [FormatType.OPENO1_SFT, FormatType.GSM8K_SOCRATIC, FormatType.REACT]
    
    from_type = FormatType(from_format.lower())
    to_type = FormatType(to_format.lower())
    
    if from_type in conversation_formats and to_type in conversation_formats:
        # 对话格式之间的转换
        internal = from_fmt.to_internal(data)
        return to_fmt.from_internal(internal)
    elif from_type in cot_formats and to_type in cot_formats:
        # CoT 格式之间的转换
        internal = from_fmt.to_internal(data)
        return to_fmt.from_internal(internal)
    else:
        raise ValueError(f"Cannot convert between {from_format} and {to_format}. They are different format types.")


def load_jsonl(file_path: str) -> List[Any]:
    """加载 JSONL 文件"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(data: List[Any], file_path: str):
    """保存为 JSONL 文件"""
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


if __name__ == "__main__":
    # 测试示例
    alpaca_data = {
        "instruction": "解释什么是机器学习",
        "input": "",
        "output": "机器学习是人工智能的一个分支，它使计算机能够从数据中学习并做出决策或预测，而无需明确编程。"
    }
    
    # 转换为 ChatML
    chatml_data = convert_format(alpaca_data, "alpaca", "chatml")
    print("ChatML 格式:")
    print(json.dumps(chatml_data, ensure_ascii=False, indent=2))
    
    # 转换为 Llama2 Chat
    llama2_data = convert_format(alpaca_data, "alpaca", "llama2_chat")
    print("\nLlama2 Chat 格式:")
    print(llama2_data)
    
    # 转换为 ShareGPT
    sharegpt_data = convert_format(alpaca_data, "alpaca", "sharegpt")
    print("\nShareGPT 格式:")
    print(json.dumps(sharegpt_data, ensure_ascii=False, indent=2))
