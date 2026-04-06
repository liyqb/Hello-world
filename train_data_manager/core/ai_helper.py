"""
AI Helper - AI-assisted data generation and enhancement
支持本地模型和 API 调用
"""

import json
import os
from typing import List, Dict, Any, Optional, Callable
from abc import ABC, abstractmethod


class BaseAIProvider(ABC):
    """AI 提供商基类"""
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """生成文本"""
        pass
    
    @abstractmethod
    def chat(self, messages: List[Dict], **kwargs) -> str:
        """对话生成"""
        pass


class LocalLLMProvider(BaseAIProvider):
    """
    本地 LLM 提供商
    支持 Ollama、LM Studio 等本地模型服务
    """
    
    def __init__(self, api_url: str = "http://localhost:11434", model: str = "llama2"):
        self.api_url = api_url.rstrip('/')
        self.model = model
        self._use_ollama = '11434' in api_url
    
    def generate(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7, **kwargs) -> str:
        """使用本地模型生成文本"""
        try:
            import requests
            
            if self._use_ollama:
                # Ollama API
                response = requests.post(
                    f"{self.api_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "num_predict": max_tokens,
                            "temperature": temperature
                        }
                    },
                    timeout=120
                )
                response.raise_for_status()
                return response.json().get("response", "")
            else:
                # OpenAI-compatible API (LM Studio, etc.)
                response = requests.post(
                    f"{self.api_url}/v1/completions",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "max_tokens": max_tokens,
                        "temperature": temperature
                    },
                    timeout=120
                )
                response.raise_for_status()
                return response.json()["choices"][0]["text"]
        
        except ImportError:
            raise RuntimeError("Please install requests: pip install requests")
        except Exception as e:
            return f"Error generating text: {str(e)}"
    
    def chat(self, messages: List[Dict], max_tokens: int = 1024, temperature: float = 0.7, **kwargs) -> str:
        """使用本地模型进行对话"""
        try:
            import requests
            
            if self._use_ollama:
                # Ollama Chat API
                response = requests.post(
                    f"{self.api_url}/api/chat",
                    json={
                        "model": self.model,
                        "messages": messages,
                        "stream": False,
                        "options": {
                            "num_predict": max_tokens,
                            "temperature": temperature
                        }
                    },
                    timeout=120
                )
                response.raise_for_status()
                return response.json().get("message", {}).get("content", "")
            else:
                # OpenAI-compatible API
                response = requests.post(
                    f"{self.api_url}/v1/chat/completions",
                    json={
                        "model": self.model,
                        "messages": messages,
                        "max_tokens": max_tokens,
                        "temperature": temperature
                    },
                    timeout=120
                )
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"]
        
        except Exception as e:
            return f"Error in chat: {str(e)}"


class OpenAIProvider(BaseAIProvider):
    """
    OpenAI API 提供商
    也兼容其他 OpenAI-compatible API (如 Moonshot, DeepSeek 等)
    """
    
    def __init__(self, api_key: str, api_url: str = "https://api.openai.com/v1", model: str = "gpt-3.5-turbo"):
        self.api_key = api_key
        self.api_url = api_url.rstrip('/')
        self.model = model
    
    def generate(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7, **kwargs) -> str:
        """使用 OpenAI API 生成文本"""
        try:
            import requests
            
            response = requests.post(
                f"{self.api_url}/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "temperature": temperature
                },
                timeout=60
            )
            response.raise_for_status()
            return response.json()["choices"][0]["text"]
        
        except Exception as e:
            return f"Error: {str(e)}"
    
    def chat(self, messages: List[Dict], max_tokens: int = 1024, temperature: float = 0.7, **kwargs) -> str:
        """使用 OpenAI API 进行对话"""
        try:
            import requests
            
            response = requests.post(
                f"{self.api_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature
                },
                timeout=60
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        
        except Exception as e:
            return f"Error: {str(e)}"


class MockProvider(BaseAIProvider):
    """
    模拟 AI 提供商（用于测试或无网络环境）
    """
    
    def __init__(self):
        self.call_count = 0
    
    def generate(self, prompt: str, **kwargs) -> str:
        self.call_count += 1
        return f"[Mock Response {self.call_count}] Generated for: {prompt[:50]}..."
    
    def chat(self, messages: List[Dict], **kwargs) -> str:
        self.call_count += 1
        last_message = messages[-1]["content"] if messages else ""
        return f"[Mock Response {self.call_count}] Reply to: {last_message[:50]}..."


class AIHelper:
    """
    AI 辅助工具 - 提供数据生成、增强等功能
    """
    
    def __init__(self, provider: str = "mock", **kwargs):
        """
        初始化 AI 助手
        
        Args:
            provider: 提供商类型 ("local", "openai", "mock")
            **kwargs: 提供商特定参数
        """
        if provider == "local":
            self.provider = LocalLLMProvider(
                api_url=kwargs.get("api_url", "http://localhost:11434"),
                model=kwargs.get("model", "llama2")
            )
        elif provider == "openai":
            self.provider = OpenAIProvider(
                api_key=kwargs.get("api_key", ""),
                api_url=kwargs.get("api_url", "https://api.openai.com/v1"),
                model=kwargs.get("model", "gpt-3.5-turbo")
            )
        else:
            self.provider = MockProvider()
    
    def generate_instruction(self, topic: str, count: int = 1) -> List[Dict]:
        """
        生成指令数据（Alpaca 格式）
        
        Args:
            topic: 主题
            count: 生成数量
        
        Returns:
            Alpaca 格式的数据列表
        """
        prompt = f"""请生成{count}个关于"{topic}"的指令数据，格式如下：
{{
    "instruction": "清晰的指令",
    "input": "可选的输入内容，如果没有则留空",
    "output": "期望的输出回答"
}}

请直接返回 JSON 数组，不要有其他说明。"""
        
        response = self.provider.generate(prompt, max_tokens=2048)
        
        try:
            # 尝试解析 JSON
            start_idx = response.find('[')
            end_idx = response.rfind(']') + 1
            if start_idx >= 0 and end_idx > start_idx:
                json_str = response[start_idx:end_idx]
                data = json.loads(json_str)
                return data if isinstance(data, list) else [data]
        except:
            pass
        
        # 如果解析失败，返回示例数据
        return [{
            "instruction": f"请解释{topic}相关的概念",
            "input": "",
            "output": f"{topic}是一个重要的主题。以下是相关解释..."
        }]
    
    def generate_cot(self, topic: str, count: int = 1, style: str = "openo1") -> List[Dict]:
        """
        生成思维链数据
        
        Args:
            topic: 主题
            count: 生成数量
            style: CoT 风格 ("openo1", "gsm8k", "react")
        
        Returns:
            CoT 格式的数据列表
        """
        if style == "openo1":
            prompt = f"""请生成{count}个关于"{topic}"的思维链推理数据，格式如下：
{{
    "question": "问题描述",
    "reasoning": "详细的推理过程，展示思考步骤",
    "answer": "最终答案"
}}

请直接返回 JSON 数组。"""
        elif style == "gsm8k":
            prompt = f"""请生成{count}个关于"{topic}"的数学推理对话数据，格式如下：
{{
    "question": "数学问题",
    "dialogue": [
        {{"role": "tutor", "content": "引导性提示"}},
        {{"role": "student", "content": "学生回应"}}
    ],
    "answer": "最终答案"
}}

请直接返回 JSON 数组。"""
        elif style == "react":
            prompt = f"""请生成{count}个关于"{topic}"的 ReACT 推理数据，格式如下：
{{
    "question": "需要推理的问题",
    "trajectory": [
        {{"type": "thought", "content": "思考内容"}},
        {{"type": "action", "content": "采取的行动"}},
        {{"type": "observation", "content": "观察结果"}}
    ],
    "answer": "最终答案"
}}

请直接返回 JSON 数组。"""
        else:
            raise ValueError(f"Unknown CoT style: {style}")
        
        response = self.provider.generate(prompt, max_tokens=2048)
        
        try:
            start_idx = response.find('[')
            end_idx = response.rfind(']') + 1
            if start_idx >= 0 and end_idx > start_idx:
                json_str = response[start_idx:end_idx]
                data = json.loads(json_str)
                return data if isinstance(data, list) else [data]
        except:
            pass
        
        # 返回示例数据
        return [{
            "question": f"如何解决{topic}相关问题？",
            "reasoning": f"首先，我们需要理解{topic}的基本概念。然后...",
            "answer": f"通过以上分析，我们可以得出结论..."
        }]
    
    def enhance_data(self, item: Dict, format_type: str) -> Dict:
        """
        增强现有数据（扩展、改写等）
        
        Args:
            item: 原始数据
            format_type: 数据格式
        
        Returns:
            增强后的数据
        """
        if format_type in ['alpaca', 'chatml', 'llama2_chat', 'sharegpt']:
            # 对话数据增强
            prompt = f"""请改进以下对话数据，使其更清晰、更有用：
{json.dumps(item, ensure_ascii=False)}

请返回改进后的 JSON 数据。"""
            
            response = self.provider.generate(prompt, max_tokens=1024)
            
            try:
                start_idx = response.find('{')
                end_idx = response.rfind('}') + 1
                if start_idx >= 0 and end_idx > start_idx:
                    return json.loads(response[start_idx:end_idx])
            except:
                pass
        
        elif format_type in ['openo1_sft', 'gsm8k_socratic', 'react']:
            # CoT 数据增强
            prompt = f"""请改进以下思维链数据，使推理过程更详细、更清晰：
{json.dumps(item, ensure_ascii=False)}

请返回改进后的 JSON 数据。"""
            
            response = self.provider.generate(prompt, max_tokens=2048)
            
            try:
                start_idx = response.find('{')
                end_idx = response.rfind('}') + 1
                if start_idx >= 0 and end_idx > start_idx:
                    return json.loads(response[start_idx:end_idx])
            except:
                pass
        
        return item
    
    def generate_variants(self, item: Dict, format_type: str, count: int = 3) -> List[Dict]:
        """
        生成数据变体（用于数据增强）
        
        Args:
            item: 原始数据
            format_type: 数据格式
            count: 生成变体数量
        
        Returns:
            变体数据列表
        """
        prompt = f"""请基于以下数据生成{count}个变体版本，保持核心意思但改变表达方式：
{json.dumps(item, ensure_ascii=False)}

请返回 JSON 数组。"""
        
        response = self.provider.generate(prompt, max_tokens=2048)
        
        try:
            start_idx = response.find('[')
            end_idx = response.rfind(']') + 1
            if start_idx >= 0 and end_idx > start_idx:
                json_str = response[start_idx:end_idx]
                data = json.loads(json_str)
                return data if isinstance(data, list) else [data]
        except:
            pass
        
        return [item]  # 如果失败，返回原数据
    
    def translate(self, text: str, target_lang: str = "en") -> str:
        """
        翻译文本
        
        Args:
            text: 待翻译文本
            target_lang: 目标语言
        
        Returns:
            翻译后的文本
        """
        prompt = f"请将以下文本翻译成{target_lang}，只返回翻译结果，不要其他说明：\n{text}"
        return self.provider.generate(prompt, max_tokens=1024)
    
    def validate_quality(self, item: Dict, format_type: str) -> Dict[str, Any]:
        """
        评估数据质量
        
        Args:
            item: 数据项
            format_type: 数据格式
        
        Returns:
            质量评估结果
        """
        prompt = f"""请评估以下{format_type}格式数据的质量，从以下维度评分（1-10 分）：
1. 清晰度：指令/问题是否清晰明确
2. 完整性：信息是否完整
3. 准确性：内容是否准确
4. 有用性：对训练是否有价值

数据：
{json.dumps(item, ensure_ascii=False)}

请以 JSON 格式返回评估结果：
{{
    "clarity_score": 分数，
    "completeness_score": 分数，
    "accuracy_score": 分数，
    "usefulness_score": 分数，
    "overall_score": 平均分，
    "comments": "评价意见"
}}"""
        
        response = self.provider.generate(prompt, max_tokens=512)
        
        try:
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            if start_idx >= 0 and end_idx > start_idx:
                return json.loads(response[start_idx:end_idx])
        except:
            pass
        
        return {
            "clarity_score": 5,
            "completeness_score": 5,
            "accuracy_score": 5,
            "usefulness_score": 5,
            "overall_score": 5,
            "comments": "Unable to evaluate"
        }


# 便捷函数
def create_ai_helper(provider_type: str = "mock", **kwargs) -> AIHelper:
    """创建 AI 助手的便捷函数"""
    return AIHelper(provider=provider_type, **kwargs)


if __name__ == "__main__":
    # 测试示例
    print("Testing AI Helper with Mock Provider...")
    
    ai = AIHelper(provider="mock")
    
    # 测试指令生成
    instructions = ai.generate_instruction("机器学习", count=2)
    print(f"\nGenerated {len(instructions)} instructions:")
    for inst in instructions:
        print(f"  - {inst.get('instruction', '')[:50]}...")
    
    # 测试 CoT 生成
    cot_data = ai.generate_cot("数学问题", count=2, style="openo1")
    print(f"\nGenerated {len(cot_data)} CoT samples:")
    for sample in cot_data:
        print(f"  - Q: {sample.get('question', '')[:50]}...")
