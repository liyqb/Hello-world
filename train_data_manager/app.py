#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Training Data Manager - Web Application
基于 Gradio 的 Web 界面，提供直观的数据编辑管理功能
"""

import json
import os
import tempfile
from datetime import datetime
from typing import List, Dict, Any

import gradio as gr

# 导入核心模块
from core.formats import (
    FormatType, get_format, convert_format, load_jsonl, save_jsonl,
    SUPPORTED_FORMATS_CONVERSATION, SUPPORTED_FORMATS_COT
)
from core.editor import DataEditor
from core.validator import DataValidator, ValidationLevel
from core.ai_helper import AIHelper


# 全局状态
current_editor = None
current_format = None


def create_new_dataset(name: str, format_type: str):
    """创建新数据集"""
    global current_editor, current_format
    
    try:
        current_editor = DataEditor(dataset_name=name)
        current_format = format_type
        return f"✓ 成功创建数据集 '{name}'，格式：{format_type}"
    except Exception as e:
        return f"✗ 创建失败：{str(e)}"


def load_dataset(file_path: str, format_type: str):
    """加载数据集"""
    global current_editor, current_format
    
    if not file_path:
        return "✗ 请选择文件", None
    
    try:
        current_editor = DataEditor()
        current_editor.load(file_path, format_type)
        current_format = format_type
        
        count = len(current_editor)
        stats = current_editor.statistics()
        
        info = f"✓ 成功加载 {count} 条数据\n"
        info += f"格式：{format_type}\n"
        info += f"平均轮数：{stats.get('avg_turns', 'N/A')}\n"
        info += f"预估 Token 数：{stats.get('estimated_total_tokens', 'N/A')}"
        
        # 显示前几条数据预览
        preview_data = current_editor.sample(min(5, count))
        preview_text = "\n\n--- 数据预览 ---\n"
        for i, item in enumerate(preview_data):
            preview_text += f"\n[样本 {i+1}]\n{json.dumps(item, ensure_ascii=False, indent=2)[:500]}...\n"
        
        return info + preview_text, gr.update(value=current_editor.data[:10])
    except Exception as e:
        return f"✗ 加载失败：{str(e)}", None


def save_dataset(file_path: str, format_type: str):
    """保存数据集"""
    global current_editor
    
    if not current_editor:
        return "✗ 请先加载或创建数据集"
    
    if not file_path:
        return "✗ 请指定保存路径"
    
    try:
        target_format = format_type if format_type else current_format
        current_editor.save(file_path, target_format)
        return f"✓ 成功保存 {len(current_editor)} 条数据到 {file_path}"
    except Exception as e:
        return f"✗ 保存失败：{str(e)}"


def add_sample(instruction: str, input_text: str, output: str, system: str = ""):
    """添加单条样本"""
    global current_editor, current_format
    
    if not current_editor:
        return "✗ 请先创建或加载数据集", None
    
    try:
        if current_format in ['alpaca']:
            item = {
                "instruction": instruction,
                "input": input_text,
                "output": output
            }
        elif current_format in ['chatml']:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.extend([
                {"role": "user", "content": instruction + (f"\n\nInput: {input_text}" if input_text else "")},
                {"role": "assistant", "content": output}
            ])
            item = messages
        else:
            # 通用格式
            item = {
                "instruction": instruction,
                "input": input_text,
                "output": output
            }
        
        current_editor.add(item)
        return f"✓ 成功添加样本（当前共 {len(current_editor)} 条）", gr.update(value=current_editor.data[-10:])
    except Exception as e:
        return f"✗ 添加失败：{str(e)}", None


def convert_dataset(target_format: str):
    """转换数据集格式"""
    global current_editor, current_format
    
    if not current_editor:
        return "✗ 请先加载或创建数据集"
    
    if current_format == target_format:
        return f"ℹ 数据已经是 {target_format} 格式"
    
    try:
        current_editor.convert_format(target_format)
        current_format = target_format
        return f"✓ 成功转换为 {target_format} 格式（共 {len(current_editor)} 条数据）"
    except Exception as e:
        return f"✗ 转换失败：{str(e)}"


def validate_dataset():
    """验证数据集质量"""
    global current_editor, current_format
    
    if not current_editor:
        return "✗ 请先加载或创建数据集", ""
    
    try:
        validator = DataValidator(current_format)
        report = validator.validate_batch(current_editor.data)
        
        result = f"=== 验证报告 ===\n"
        result += f"总样本数：{report['total']}\n"
        result += f"通过数：{report['passed']}\n"
        result += f"失败数：{report['failed']}\n"
        result += f"通过率：{report['pass_rate']}%\n\n"
        result += f"错误数：{report['error_count']}\n"
        result += f"警告数：{report['warning_count']}\n"
        result += f"提示数：{report['info_count']}\n"
        
        if report['failed_indices']:
            result += f"\n=== 失败的样本索引 ===\n"
            result += f"{report['failed_indices'][:20]}"  # 只显示前 20 个
            if len(report['failed_indices']) > 20:
                result += f"... 共{len(report['failed_indices'])}个"
        
        return f"✓ 验证完成", result
    except Exception as e:
        return f"✗ 验证失败：{str(e)}", ""


def ai_generate(topic: str, data_type: str, cot_style: str, count: int):
    """使用 AI 生成数据"""
    global current_editor, current_format
    
    if not current_editor:
        return "✗ 请先创建或加载数据集", None
    
    try:
        # 使用 Mock AI（实际使用时可配置真实 API）
        ai = AIHelper(provider="mock")
        
        if data_type == "instruction":
            items = ai.generate_instruction(topic, count)
        elif data_type == "cot":
            items = ai.generate_cot(topic, count, style=cot_style)
        else:
            return "✗ 未知数据类型", None
        
        current_editor.add_batch(items)
        return f"✓ 成功生成 {len(items)} 条数据（当前共 {len(current_editor)} 条）", gr.update(value=current_editor.data[-10:])
    except Exception as e:
        return f"✗ 生成失败：{str(e)}", None


def search_data(keyword: str):
    """搜索数据"""
    global current_editor
    
    if not current_editor:
        return "✗ 请先加载或创建数据集", None
    
    try:
        indices = current_editor.search(keyword)
        
        if not indices:
            return f"ℹ 未找到匹配 '{keyword}' 的数据", None
        
        results = [current_editor.data[i] for i in indices[:20]]  # 限制显示数量
        info = f"✓ 找到 {len(indices)} 条匹配数据（显示前{len(results)}条）"
        
        return info, gr.update(value=results)
    except Exception as e:
        return f"✗ 搜索失败：{str(e)}", None


def get_statistics():
    """获取统计信息"""
    global current_editor
    
    if not current_editor:
        return "✗ 请先加载或创建数据集"
    
    try:
        stats = current_editor.statistics()
        
        result = "=== 数据统计 ===\n\n"
        for key, value in stats.items():
            result += f"{key}: {value}\n"
        
        return result
    except Exception as e:
        return f"✗ 统计失败：{str(e)}"


def deduplicate_data():
    """去重"""
    global current_editor
    
    if not current_editor:
        return "✗ 请先加载或创建数据集"
    
    try:
        original_count = len(current_editor)
        current_editor.deduplicate()
        new_count = len(current_editor)
        removed = original_count - new_count
        
        return f"✓ 去重完成，移除 {removed} 条重复数据（剩余 {new_count} 条）"
    except Exception as e:
        return f"✗ 去重失败：{str(e)}"


# 创建 Gradio 界面
with gr.Blocks(title="Training Data Manager", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🎯 Training Data Manager
    训练数据编辑管理工具 - 支持多种对话和思维链格式
    
    **支持的格式**: Alpaca, ChatML, Llama 2 Chat, ShareGPT, OpenO1-SFT, GSM8K, ReACT
    """)
    
    with gr.Tab("📁 数据管理"):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 创建/加载数据集")
                new_name = gr.Textbox(label="数据集名称", value="my_dataset")
                new_format = gr.Dropdown(
                    choices=["alpaca", "chatml", "llama2_chat", "sharegpt", 
                             "openo1_sft", "gsm8k_socratic", "react"],
                    label="数据格式",
                    value="alpaca"
                )
                create_btn = gr.Button("创建新数据集", variant="primary")
                
                gr.Markdown("---")
                
                file_input = gr.File(label="加载现有文件")
                load_format = gr.Dropdown(
                    choices=["alpaca", "chatml", "llama2_chat", "sharegpt",
                             "openo1_sft", "gsm8k_socratic", "react"],
                    label="文件格式",
                    value="alpaca"
                )
                load_btn = gr.Button("加载数据集", variant="primary")
            
            with gr.Column(scale=2):
                load_info = gr.Textbox(label="加载信息", lines=10)
        
        with gr.Row():
            save_path = gr.Textbox(label="保存路径", placeholder="output.jsonl")
            save_format = gr.Dropdown(
                choices=["alpaca", "chatml", "llama2_chat", "sharegpt",
                         "openo1_sft", "gsm8k_socratic", "react"],
                label="保存格式",
                value="alpaca"
            )
            save_btn = gr.Button("💾 保存数据集", variant="primary")
            save_info = gr.Textbox(label="保存结果")
    
    with gr.Tab("✏️ 数据编辑"):
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 添加样本")
                system_input = gr.Textbox(label="System (可选)", lines=2, placeholder="系统指令")
                instruction_input = gr.Textbox(label="Instruction/User", lines=3, placeholder="用户指令或问题")
                input_field = gr.Textbox(label="Input (可选)", lines=2, placeholder="额外输入内容")
                output_input = gr.Textbox(label="Output/Assistant", lines=3, placeholder="期望的输出或回答")
                add_btn = gr.Button("➕ 添加样本", variant="primary")
                add_result = gr.Textbox(label="添加结果")
            
            with gr.Column():
                gr.Markdown("### 数据预览")
                data_preview = gr.JSON(label="最近添加的数据")
    
    with gr.Tab("🔄 格式转换"):
        with gr.Row():
            with gr.Column():
                target_format = gr.Dropdown(
                    choices=["alpaca", "chatml", "llama2_chat", "sharegpt",
                             "openo1_sft", "gsm8k_socratic", "react"],
                    label="目标格式",
                    value="chatml"
                )
                convert_btn = gr.Button("🔄 转换格式", variant="primary")
                convert_result = gr.Textbox(label="转换结果")
            
            with gr.Column():
                gr.Markdown("**注意**: 只能在同类格式间转换\n- 对话格式：Alpaca, ChatML, Llama2, ShareGPT\n- CoT 格式：OpenO1, GSM8K, ReACT")
    
    with gr.Tab("✅ 质量验证"):
        validate_btn = gr.Button("运行验证", variant="primary")
        with gr.Row():
            validate_result = gr.Textbox(label="验证状态")
            validate_report = gr.Textbox(label="详细报告", lines=20)
    
    with gr.Tab("🤖 AI 生成"):
        with gr.Row():
            with gr.Column():
                topic_input = gr.Textbox(label="主题", placeholder="例如：机器学习、数学问题、历史知识")
                gen_type = gr.Radio(choices=["instruction", "cot"], label="数据类型", value="instruction")
                cot_style = gr.Dropdown(
                    choices=["openo1", "gsm8k", "react"],
                    label="CoT 风格",
                    value="openo1"
                )
                gen_count = gr.Slider(minimum=1, maximum=20, value=5, step=1, label="生成数量")
                gen_btn = gr.Button("✨ AI 生成", variant="primary")
                gen_result = gr.Textbox(label="生成结果")
            
            with gr.Column():
                gen_preview = gr.JSON(label="生成的数据预览")
    
    with gr.Tab("🔍 搜索与处理"):
        with gr.Row():
            search_input = gr.Textbox(label="搜索关键词", placeholder="输入要搜索的内容")
            search_btn = gr.Button("🔍 搜索")
        
        with gr.Row():
            search_result = gr.Textbox(label="搜索结果")
            search_preview = gr.JSON(label="匹配的数据")
        
        gr.Markdown("---")
        
        with gr.Row():
            dedup_btn = gr.Button("🗑️ 去重", variant="secondary")
            dedup_result = gr.Textbox(label="去重结果")
        
        stats_btn = gr.Button("📊 查看统计")
        stats_output = gr.Textbox(label="统计信息", lines=15)
    
    # 绑定事件
    create_btn.click(create_new_dataset, inputs=[new_name, new_format], outputs=load_info)
    load_btn.click(load_dataset, inputs=[file_input, load_format], outputs=[load_info, data_preview])
    save_btn.click(save_dataset, inputs=[save_path, save_format], outputs=save_info)
    
    add_btn.click(add_sample, 
                  inputs=[instruction_input, input_field, output_input, system_input],
                  outputs=[add_result, data_preview])
    
    convert_btn.click(convert_dataset, inputs=[target_format], outputs=convert_result)
    
    validate_btn.click(validate_dataset, outputs=[validate_result, validate_report])
    
    gen_btn.click(ai_generate, 
                  inputs=[topic_input, gen_type, cot_style, gen_count],
                  outputs=[gen_result, gen_preview])
    
    search_btn.click(search_data, inputs=[search_input], outputs=[search_result, search_preview])
    dedup_btn.click(deduplicate_data, outputs=dedup_result)
    stats_btn.click(get_statistics, outputs=stats_output)


if __name__ == "__main__":
    print("Starting Training Data Manager Web Interface...")
    print("Access at: http://localhost:7860")
    demo.launch(server_name="0.0.0.0", server_port=7860)
