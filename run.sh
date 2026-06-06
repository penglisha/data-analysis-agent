#!/bin/bash
# 直接双击或 bash run.sh 即可运行，无需手动激活 venv
set -e
cd "$(dirname "$0")"          # 切到脚本所在目录，无论从哪里执行都正确

# 如果 venv 不存在就自动创建
if [ ! -f ".venv/bin/python3" ]; then
    echo "📦 首次运行，创建虚拟环境..."
    python3 -m venv .venv
    .venv/bin/pip install -q -r requirements.txt
    echo "✅ 依赖安装完成"
fi

.venv/bin/python3 main.py
