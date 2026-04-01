#!/bin/bash
# 人像归档 Skill - 依赖检测与安装
# Usage: bash install-check.sh

set -e

echo "========================================"
echo "  人像归档 Skill - 依赖检测"
echo "========================================"

ERRORS=0

# 检查 Python3
echo ""
echo "[检查] Python3..."
if command -v python3 &>/dev/null; then
    PY_VER=$(python3 --version 2>&1)
    echo "  ✓ $PY_VER"
else
    echo "  ✗ 未找到 python3"
    echo "    请安装: brew install python3"
    ERRORS=$((ERRORS + 1))
fi

# 检查 pip3
echo ""
echo "[检查] pip3..."
if command -v pip3 &>/dev/null; then
    echo "  ✓ $(pip3 --version 2>&1 | head -1)"
else
    echo "  ✗ 未找到 pip3"
    echo "    请安装: python3 -m ensurepip"
    ERRORS=$((ERRORS + 1))
fi

# 检查 PyTorch
echo ""
echo "[检查] PyTorch..."
if python3 -c "import torch; print(f'  ✓ torch {torch.__version__}')" 2>/dev/null; then
    :
else
    echo "  ✗ 未安装 torch"
    echo "    安装命令: pip3 install torch"
    ERRORS=$((ERRORS + 1))
fi

# 检查 facenet-pytorch
echo ""
echo "[检查] facenet-pytorch..."
if python3 -c "from facenet_pytorch import MTCNN, InceptionResnetV1; print('  ✓ facenet-pytorch 已安装')" 2>/dev/null; then
    :
else
    echo "  ✗ 未安装 facenet-pytorch"
    echo "    安装命令: pip3 install facenet-pytorch"
    ERRORS=$((ERRORS + 1))
fi

# 检查 Pillow
echo ""
echo "[检查] Pillow..."
if python3 -c "from PIL import Image; import PIL; print(f'  ✓ Pillow {PIL.__version__}')" 2>/dev/null; then
    :
else
    echo "  ✗ 未安装 Pillow"
    echo "    安装命令: pip3 install Pillow"
    ERRORS=$((ERRORS + 1))
fi

# 检查模型是否已下载
echo ""
echo "[检查] 预训练模型缓存..."
MODEL_DIR="$HOME/.cache/torch/hub/checkpoints"
if [ -d "$MODEL_DIR" ] && ls "$MODEL_DIR"/*vggface2* 2>/dev/null | head -1 >/dev/null; then
    echo "  ✓ VGGFace2 模型已缓存"
else
    echo "  ⚠ VGGFace2 模型未缓存（首次运行时会自动下载约 100MB）"
fi

# 汇总
echo ""
echo "========================================"
if [ $ERRORS -eq 0 ]; then
    echo "  ✅ 所有依赖就绪！可以使用人像归档功能。"
else
    echo "  ❌ 有 $ERRORS 项依赖缺失。"
    echo ""
    echo "  一键安装所有依赖:"
    echo "    pip3 install facenet-pytorch Pillow torch"
fi
echo "========================================"
