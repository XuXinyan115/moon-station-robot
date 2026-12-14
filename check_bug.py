# -*- coding: utf-8 -*-
with open('src/vision/vision_api.py', 'r', encoding='utf-8') as f:
    for line_num, line in enumerate(f, 1):
        # 找出不是英文字母、数字、常见符号和中文的“幽灵字符”
        for char in line:
            if ord(char) > 127 and not ('\u4e00' <= char <= '\u9fa5') and char not in '，。：（）':
                print(f"发现幽灵字符! 行号: {line_num}, 字符: {repr(char)}, 十六进制: {hex(ord(char))}")
                print(f"出问题的代码: {line.strip()}")