#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
路径转换脚本：在相对路径和绝对路径之间转换JSON文件中的路径
"""
import json
import os
from pathlib import Path


def convert_paths_in_json(json_file_path, base_path=None, to_absolute=True):
    """
    在JSON文件中的路径进行相对路径和绝对路径之间的转换
    
    参数:
    json_file_path: JSON文件的路径
    base_path: 基础路径，用于转换相对路径和绝对路径
    to_absolute: True表示转换为绝对路径，False表示转换为相对路径
    """
    # 读取JSON文件
    with open(json_file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    
    # 如果没有提供基础路径，则使用JSON文件所在目录作为基础路径
    if base_path is None:
        base_path = Path(json_file_path).parent.absolute()
    else:
        base_path = Path(base_path).absolute()
    
    def convert_path(path_str):
        """转换单个路径"""
        if not path_str or not isinstance(path_str, str):
            return path_str
        
        path_obj = Path(path_str)
        
        if to_absolute:
            # 转换为绝对路径
            if path_obj.is_absolute():
                return str(path_obj)
            else:
                # 如果是相对路径，则相对于base_path转换为绝对路径
                return str(Path(base_path) / path_obj)
        else:
            # 转换为相对路径
            if path_obj.is_absolute():
                # 如果是绝对路径，则相对于base_path转换为相对路径
                try:
                    return str(path_obj.relative_to(base_path))
                except ValueError:
                    # 如果路径不在base_path下，则保持原样或用不同方式处理
                    print(f"警告: 路径 {path_str} 不在基础路径 {base_path} 下，保持不变")
                    return path_str
            else:
                return str(path_obj)
    
    def convert_recursive(obj):
        """递归转换JSON结构中的所有路径"""
        if isinstance(obj, dict):
            for key, value in obj.items():
                # 检查是否为路径字段
                # 包含常见路径字段名：以_path或_paths结尾，或特定路径键名
                is_path_key = (key.endswith('_path') or 
                              key.endswith('_paths') or 
                              key == 'image_nifti_path' or
                              key in ['soft_tissue', 'wide', 'bone'])
                
                if is_path_key:
                    if isinstance(value, str):
                        obj[key] = convert_path(value)
                    elif isinstance(value, list):
                        # 如果是路径列表
                        obj[key] = [convert_path(path) for path in value]
                    elif isinstance(value, dict):
                        # 如果是包含路径的字典
                        convert_recursive(value)
                else:
                    convert_recursive(value)
        elif isinstance(obj, list):
            for item in obj:
                convert_recursive(item)
    
    # 执行路径转换
    convert_recursive(data)
    
    # 保存更新后的JSON文件
    output_path = json_file_path
    with open(output_path, 'w', encoding='utf-8') as file:
        json.dump(data, file, ensure_ascii=False, indent=4)
    
    print(f"路径转换完成! 文件已保存到: {output_path}")
    return data


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='在JSON文件中的路径进行相对路径和绝对路径之间的转换')
    parser.add_argument('json_file', help='要转换的JSON文件路径')
    parser.add_argument('--base-path', default=None, help='基础路径，用于转换相对路径和绝对路径')
    parser.add_argument('--to-relative', action='store_true', help='转换为相对路径（默认是转换为绝对路径）')
    
    args = parser.parse_args()
    
    json_file_path = args.json_file
    base_path = args.base_path
    to_absolute = not args.to_relative  # 如果指定了--to-relative，则转换为相对路径
    
    # 验证JSON文件是否存在
    if not os.path.exists(json_file_path):
        print(f"错误: 文件 {json_file_path} 不存在")
        return
    
    convert_paths_in_json(json_file_path, base_path, to_absolute)


if __name__ == "__main__":
    main()