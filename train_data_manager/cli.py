#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Training Data Manager - Command Line Interface
命令行工具，提供便捷的数据管理功能
"""

import argparse
import json
import sys
from typing import List, Dict, Any

from core.formats import (
    FormatType, get_format, convert_format, load_jsonl, save_jsonl,
)
from core.editor import DataEditor
from core.validator import DataValidator, validate_file
from core.ai_helper import AIHelper


def cmd_create(args):
    """创建新数据集"""
    editor = DataEditor(dataset_name=args.name)
    print(f"✓ 创建数据集：{args.name}")
    print(f"  格式：{args.format}")
    print(f"  使用命令 'add' 添加数据")
    return 0


def cmd_add(args):
    """添加数据到文件"""
    try:
        # 加载现有数据或创建新编辑器
        editor = DataEditor()
        if args.file and args.output:
            # 从输入文件添加到输出文件
            editor.load(args.file, args.format)
        
        # 如果提供了要添加的文件
        if args.add_file:
            add_data = load_jsonl(args.add_file)
            editor.add_batch(add_data)
            print(f"✓ 添加了 {len(add_data)} 条数据")
        
        # 保存
        if args.output:
            editor.save(args.output, args.format)
            print(f"✓ 保存到：{args.output}")
            print(f"  总计：{len(editor)} 条数据")
        
        return 0
    except Exception as e:
        print(f"✗ 错误：{str(e)}")
        return 1


def cmd_convert(args):
    """转换数据格式"""
    try:
        data = load_jsonl(args.input)
        print(f"✓ 加载了 {len(data)} 条数据 from {args.input}")
        
        converted_data = []
        for i, item in enumerate(data):
            try:
                converted = convert_format(item, args.from_format, args.to_format)
                converted_data.append(converted)
            except Exception as e:
                print(f"  ⚠ 跳过第 {i} 条数据：{str(e)}")
        
        save_jsonl(converted_data, args.output)
        print(f"✓ 成功转换 {len(converted_data)} 条数据")
        print(f"  从：{args.from_format}")
        print(f"  到：{args.to_format}")
        print(f"  输出：{args.output}")
        
        return 0
    except Exception as e:
        print(f"✗ 转换失败：{str(e)}")
        return 1


def cmd_generate(args):
    """使用 AI 生成数据"""
    try:
        print(f"🤖 正在生成 {args.count} 条关于 '{args.topic}' 的数据...")
        
        # 根据 format 选择 provider
        if args.api_key:
            ai = AIHelper(provider="openai", api_key=args.api_key, model=args.model)
        elif args.local:
            ai = AIHelper(provider="local", api_url=args.local_url, model=args.model)
        else:
            ai = AIHelper(provider="mock")
            print("  ℹ 使用 Mock 模式（测试用）")
        
        if args.type == "instruction":
            items = ai.generate_instruction(args.topic, args.count)
            output_format = "alpaca"
        elif args.type == "cot":
            items = ai.generate_cot(args.topic, args.count, style=args.cot_style)
            output_format = "openo1_sft"
        else:
            print(f"✗ 未知类型：{args.type}")
            return 1
        
        if args.output:
            save_jsonl(items, args.output)
            print(f"✓ 生成并保存 {len(items)} 条数据到 {args.output}")
        else:
            print(f"\n✓ 生成了 {len(items)} 条数据:\n")
            for i, item in enumerate(items[:3]):  # 只显示前 3 条
                print(f"[{i+1}] {json.dumps(item, ensure_ascii=False, indent=2)}")
            if len(items) > 3:
                print(f"... 还有 {len(items) - 3} 条")
        
        return 0
    except Exception as e:
        print(f"✗ 生成失败：{str(e)}")
        return 1


def cmd_validate(args):
    """验证数据质量"""
    try:
        print(f"✅ 正在验证 {args.file} ({args.format})...")
        
        report = validate_file(args.file, args.format)
        
        print(f"\n=== 验证报告 ===")
        print(f"总样本数：{report['total']}")
        print(f"通过数：{report['passed']}")
        print(f"失败数：{report['failed']}")
        print(f"通过率：{report['pass_rate']}%")
        print(f"\n错误数：{report['error_count']}")
        print(f"警告数：{report['warning_count']}")
        print(f"提示数：{report['info_count']}")
        
        if report['failed'] > 0 and args.verbose:
            print(f"\n=== 详细问题 ===")
            for detail in report['details'][:10]:  # 只显示前 10 个
                idx = detail['index']
                results = detail['results']
                errors = [r for r in results if r['level'] == 'error']
                if errors:
                    print(f"\n样本 {idx}:")
                    for err in errors:
                        print(f"  - [{err['level']}] {err['message']}")
        
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            print(f"\n✓ 报告已保存到：{args.output}")
        
        return 0 if report['failed'] == 0 else 1
    except Exception as e:
        print(f"✗ 验证失败：{str(e)}")
        return 1


def cmd_stats(args):
    """显示数据统计"""
    try:
        editor = DataEditor()
        editor.load(args.file, args.format)
        
        stats = editor.statistics()
        
        print(f"\n=== 数据统计：{args.file} ===\n")
        for key, value in stats.items():
            print(f"{key}: {value}")
        
        return 0
    except Exception as e:
        print(f"✗ 统计失败：{str(e)}")
        return 1


def cmd_search(args):
    """搜索数据"""
    try:
        editor = DataEditor()
        editor.load(args.file, args.format)
        
        indices = editor.search(args.keyword)
        
        if not indices:
            print(f"ℹ 未找到匹配 '{args.keyword}' 的数据")
            return 0
        
        print(f"✓ 找到 {len(indices)} 条匹配数据:\n")
        
        limit = args.limit or 10
        for i, idx in enumerate(indices[:limit]):
            item = editor[idx]
            print(f"[{idx}] {json.dumps(item, ensure_ascii=False)[:200]}...")
        
        if len(indices) > limit:
            print(f"\n... 还有 {len(indices) - limit} 条结果")
        
        return 0
    except Exception as e:
        print(f"✗ 搜索失败：{str(e)}")
        return 1


def cmd_dedup(args):
    """去重"""
    try:
        editor = DataEditor()
        editor.load(args.input, args.format)
        
        original_count = len(editor)
        editor.deduplicate()
        new_count = len(editor)
        removed = original_count - new_count
        
        editor.save(args.output, args.format)
        
        print(f"✓ 去重完成")
        print(f"  原始：{original_count} 条")
        print(f"  移除：{removed} 条重复")
        print(f"  剩余：{new_count} 条")
        print(f"  输出：{args.output}")
        
        return 0
    except Exception as e:
        print(f"✗ 去重失败：{str(e)}")
        return 1


def cmd_sample(args):
    """采样数据"""
    try:
        editor = DataEditor()
        editor.load(args.input, args.format)
        
        samples = editor.sample(args.count, random=args.random)
        
        if args.output:
            save_jsonl(samples, args.output)
            print(f"✓ 采样 {len(samples)} 条数据到 {args.output}")
        else:
            print(f"\n=== 采样结果 ({len(samples)} 条) ===\n")
            for i, item in enumerate(samples):
                print(f"[{i+1}] {json.dumps(item, ensure_ascii=False, indent=2)}\n")
        
        return 0
    except Exception as e:
        print(f"✗ 采样失败：{str(e)}")
        return 1


def main():
    parser = argparse.ArgumentParser(
        description="Training Data Manager - 训练数据编辑管理工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 创建新数据集
  %(prog)s create --name my_dataset --format alpaca
  
  # 格式转换
  %(prog)s convert --input data.jsonl --from alpaca --to chatml --output converted.jsonl
  
  # AI 生成数据
  %(prog)s generate --topic "机器学习" --count 10 --type instruction --output generated.jsonl
  
  # 验证数据
  %(prog)s validate --file data.jsonl --format alpaca --verbose
  
  # 搜索数据
  %(prog)s search --file data.jsonl --format alpaca --keyword "python"
  
  # 去重
  %(prog)s dedup --input data.jsonl --output deduped.jsonl --format alpaca
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # create 命令
    p_create = subparsers.add_parser('create', help='创建新数据集')
    p_create.add_argument('--name', required=True, help='数据集名称')
    p_create.add_argument('--format', default='alpaca', 
                         choices=['alpaca', 'chatml', 'llama2_chat', 'sharegpt',
                                  'openo1_sft', 'gsm8k_socratic', 'react'],
                         help='数据格式')
    p_create.set_defaults(func=cmd_create)
    
    # add 命令
    p_add = subparsers.add_parser('add', help='添加数据')
    p_add.add_argument('--file', help='输入文件')
    p_add.add_argument('--add-file', help='要添加的数据文件')
    p_add.add_argument('--output', help='输出文件')
    p_add.add_argument('--format', default='alpaca', help='数据格式')
    p_add.set_defaults(func=cmd_add)
    
    # convert 命令
    p_convert = subparsers.add_parser('convert', help='转换数据格式')
    p_convert.add_argument('--input', required=True, help='输入文件')
    p_convert.add_argument('--from', dest='from_format', required=True, help='源格式')
    p_convert.add_argument('--to', dest='to_format', required=True, help='目标格式')
    p_convert.add_argument('--output', required=True, help='输出文件')
    p_convert.set_defaults(func=cmd_convert)
    
    # generate 命令
    p_generate = subparsers.add_parser('generate', help='AI 生成数据')
    p_generate.add_argument('--topic', required=True, help='生成主题')
    p_generate.add_argument('--count', type=int, default=5, help='生成数量')
    p_generate.add_argument('--type', choices=['instruction', 'cot'], default='instruction',
                           help='数据类型')
    p_generate.add_argument('--cot-style', choices=['openo1', 'gsm8k', 'react'],
                           default='openo1', help='CoT 风格')
    p_generate.add_argument('--output', help='输出文件')
    p_generate.add_argument('--api-key', help='API Key (OpenAI 等)')
    p_generate.add_argument('--model', default='gpt-3.5-turbo', help='模型名称')
    p_generate.add_argument('--local', action='store_true', help='使用本地模型')
    p_generate.add_argument('--local-url', default='http://localhost:11434',
                           help='本地模型 API 地址')
    p_generate.set_defaults(func=cmd_generate)
    
    # validate 命令
    p_validate = subparsers.add_parser('validate', help='验证数据质量')
    p_validate.add_argument('--file', required=True, help='数据文件')
    p_validate.add_argument('--format', required=True, help='数据格式')
    p_validate.add_argument('--output', help='输出报告文件')
    p_validate.add_argument('--verbose', '-v', action='store_true', help='显示详细信息')
    p_validate.set_defaults(func=cmd_validate)
    
    # stats 命令
    p_stats = subparsers.add_parser('stats', help='显示数据统计')
    p_stats.add_argument('--file', required=True, help='数据文件')
    p_stats.add_argument('--format', required=True, help='数据格式')
    p_stats.set_defaults(func=cmd_stats)
    
    # search 命令
    p_search = subparsers.add_parser('search', help='搜索数据')
    p_search.add_argument('--file', required=True, help='数据文件')
    p_search.add_argument('--format', required=True, help='数据格式')
    p_search.add_argument('--keyword', required=True, help='搜索关键词')
    p_search.add_argument('--limit', type=int, default=10, help='显示数量限制')
    p_search.set_defaults(func=cmd_search)
    
    # dedup 命令
    p_dedup = subparsers.add_parser('dedup', help='去重')
    p_dedup.add_argument('--input', required=True, help='输入文件')
    p_dedup.add_argument('--output', required=True, help='输出文件')
    p_dedup.add_argument('--format', required=True, help='数据格式')
    p_dedup.set_defaults(func=cmd_dedup)
    
    # sample 命令
    p_sample = subparsers.add_parser('sample', help='采样数据')
    p_sample.add_argument('--input', required=True, help='输入文件')
    p_sample.add_argument('--count', type=int, required=True, help='采样数量')
    p_sample.add_argument('--format', required=True, help='数据格式')
    p_sample.add_argument('--random', action='store_true', help='随机采样')
    p_sample.add_argument('--output', help='输出文件')
    p_sample.set_defaults(func=cmd_sample)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
