# Training Data Manager

一个用于训练模型的训练数据编辑管理工具，支持人工和 AI 生成、编辑、管理训练数据。

## ✨ 功能特性

### 支持的数据格式

#### 对话模式
- **Alpaca**: `instruction/input/output` 格式
- **ChatML**: `role/content` 格式 (system/user/assistant)
- **Llama 2 Chat**: `[INST]` 标记格式
- **ShareGPT**: `conversations` 列表格式

#### 思维链 (CoT) 模式
- **OpenO1-SFT**: `reasoning + answer` 格式
- **GSM8K (Socratic)**: 逐步推理对话格式
- **ReACT**: `Thought/Action/Observation` 格式

### 核心功能
- 📝 **数据创建与编辑** - 直观地添加、修改、删除训练数据
- 🔄 **格式转换** - 在不同数据格式之间轻松转换
- 🤖 **AI 辅助生成** - 使用本地模型或 API 自动生成数据
- 📊 **数据统计** - 查看数据集的统计信息和质量指标
- 💾 **批量处理** - 导入、导出、去重、采样等批量操作
- 🔍 **搜索过滤** - 快速查找特定内容的数据
- ✅ **质量验证** - 自动检查数据格式和质量问题

## 🚀 快速部署

### 安装依赖

```bash
cd train_data_manager
pip install -r requirements.txt
```

### 启动 Web 界面

```bash
python app.py
```

访问 `http://localhost:7860` 使用 Web 界面。

### 使用命令行

```bash
python cli.py --help
```

## 📖 使用指南

### 命令行示例

#### 1. 格式转换
```bash
# Alpaca 转 ChatML
python cli.py convert --input data.jsonl --from alpaca --to chatml --output converted.jsonl

# Alpaca 转 Llama2 Chat
python cli.py convert --input data.jsonl --from alpaca --to llama2_chat --output llama2_data.jsonl
```

#### 2. AI 生成数据
```bash
# 生成指令数据（使用 Mock 模式测试）
python cli.py generate --topic "机器学习" --count 10 --type instruction --output generated.jsonl

# 生成思维链数据
python cli.py generate --topic "数学问题" --count 5 --type cot --cot-style openo1 --output cot_data.jsonl

# 使用本地模型（需要运行 Ollama 等）
python cli.py generate --topic "历史知识" --count 10 --local --local-url http://localhost:11434 --model llama2

# 使用 OpenAI API
python cli.py generate --topic "科学知识" --count 10 --api-key YOUR_API_KEY --model gpt-4
```

#### 3. 数据验证
```bash
# 验证数据质量
python cli.py validate --file data.jsonl --format alpaca

# 显示详细问题
python cli.py validate --file data.jsonl --format alpaca --verbose

# 保存验证报告
python cli.py validate --file data.jsonl --format alpaca --output report.json
```

#### 4. 数据统计
```bash
python cli.py stats --file data.jsonl --format alpaca
```

#### 5. 搜索数据
```bash
python cli.py search --file data.jsonl --format alpaca --keyword "python"
```

#### 6. 去重
```bash
python cli.py dedup --input data.jsonl --output deduped.jsonl --format alpaca
```

#### 7. 采样
```bash
# 随机采样
python cli.py sample --input data.jsonl --count 100 --random --format alpaca --output sampled.jsonl

# 顺序采样
python cli.py sample --input data.jsonl --count 100 --format alpaca --output sampled.jsonl
```

### Python API 使用

```python
from core.formats import convert_format, load_jsonl, save_jsonl
from core.editor import DataEditor
from core.validator import DataValidator
from core.ai_helper import AIHelper

# 加载数据
data = load_jsonl("data.jsonl")

# 格式转换
converted = [convert_format(item, "alpaca", "chatml") for item in data]
save_jsonl(converted, "converted.jsonl")

# 使用编辑器
editor = DataEditor()
editor.load("data.jsonl", format_type="alpaca")

# 添加数据
editor.add({
    "instruction": "新指令",
    "input": "",
    "output": "新回答"
})

# 搜索
indices = editor.search("关键词")

# 去重
editor.deduplicate()

# 统计
stats = editor.statistics()
print(stats)

# 验证
validator = DataValidator("alpaca")
report = validator.validate_batch(editor.data)
print(f"通过率：{report['pass_rate']}%")

# AI 生成
ai = AIHelper(provider="local", api_url="http://localhost:11434", model="llama2")
instructions = ai.generate_instruction("机器学习", count=5)
```

## 📁 项目结构

```
train_data_manager/
├── app.py              # Web 应用入口 (Gradio)
├── cli.py              # 命令行工具
├── requirements.txt    # 依赖列表
├── README.md           # 本文件
├── core/
│   ├── __init__.py
│   ├── formats.py      # 数据格式定义与转换
│   ├── editor.py       # 数据编辑器
│   ├── ai_helper.py    # AI 辅助生成
│   └── validator.py    # 数据验证器
├── templates/          # Web 模板
├── static/             # 静态资源
└── examples/           # 示例数据
    ├── sample_alpaca.jsonl
    ├── sample_chatml.jsonl
    └── sample_cot.jsonl
```

## 🔧 AI 配置

### 本地模型 (推荐)

使用 [Ollama](https://ollama.ai/) 或 [LM Studio](https://lmstudio.ai/) 运行本地模型：

```bash
# 安装 Ollama (Linux/Mac)
curl -fsSL https://ollama.ai/install.sh | sh

# 拉取模型
ollama pull llama2

# 启动服务（默认端口 11434）
ollama serve
```

然后在工具中使用：
```bash
python cli.py generate --topic "主题" --local --local-url http://localhost:11434 --model llama2
```

### OpenAI 兼容 API

支持 Moonshot、DeepSeek 等兼容 OpenAI API 的服务：

```bash
python cli.py generate --topic "主题" \
  --api-key YOUR_API_KEY \
  --api-url https://api.moonshot.cn/v1 \
  --model moonshot-v1-8k
```

## 📊 数据格式示例

### Alpaca
```json
{
  "instruction": "解释什么是机器学习",
  "input": "",
  "output": "机器学习是人工智能的一个分支..."
}
```

### ChatML
```json
[
  {"role": "user", "content": "你好"},
  {"role": "assistant", "content": "你好！有什么可以帮助你的吗？"}
]
```

### OpenO1-SFT (CoT)
```json
{
  "question": "如果小明有 5 个苹果，给了小红 2 个，还剩几个？",
  "reasoning": "首先，小明开始有 5 个苹果。然后，他给了小红 2 个。因此，5 - 2 = 3。",
  "answer": "3 个"
}
```

## ⚠️ 注意事项

1. **格式转换限制**: 只能在同类格式间转换
   - 对话格式 ↔ 对话格式 (Alpaca, ChatML, Llama2, ShareGPT)
   - CoT 格式 ↔ CoT 格式 (OpenO1, GSM8K, ReACT)

2. **AI 生成**: 默认使用 Mock 模式（测试用），实际使用请配置真实 API

3. **大文件处理**: 对于大型数据集，建议使用命令行工具而非 Web 界面

## 📄 许可证

MIT License
