---
name: face-archive
description: "人像归档工具。用户提供一张人脸参考照片，快速扫描整个电脑（或指定目录）中的所有图片，通过AI人脸识别筛选出包含该人脸的照片，统一拷贝归档到指定目录。使用场景：整理某人的所有照片、从海量图片中筛选特定人物、批量人脸比对归档。"
description_zh: "AI人脸识别批量照片归档 —— 提供参考人脸，全盘扫描匹配并归档"
description_en: "AI face recognition batch photo archiving — provide a reference face, scan and archive matching photos"
---

# 人像归档 Skill

基于 **facenet-pytorch**（MTCNN + InceptionResnetV1）的本地 AI 人脸识别归档工具。

**核心能力**：给一张人脸参考照片，从整个电脑（或指定目录）中扫描所有图片，识别出包含该人脸的照片，统一拷贝归档到指定目录。

## v3.0 升级（高精度引擎）

- **几何均值评分** —— centroid × individual 乘积评分，一低全低，假阳性暴跌
- **严格 AND 双重验证** —— 聚合中心 AND 最佳单特征都必须过门槛才算匹配
- **负样本排斥** —— 扫描中自动收集非目标人脸(200+)，与目标拉开距离，降低误匹配
- **4方向 TTA** —— 原图 + 水平翻转 + ±5° 微旋转，四方向特征加权融合
- **参考特征清洗** —— 自动剔除离群参考特征，提高中心质量
- **内部一致性评估** —— 评估参考特征间的一致性，为后续自适应阈值做准备
- **top-K 平均** —— 参考特征 ≥ 3 个时取 top-3 平均，更稳健
- **更高检测置信度** —— 0.92（v2 是 0.90），减少低质量检测干扰
- **检测分辨率 1400px** —— 比 v2 的 1200px 更高，集体照小脸更清晰

## 使用流程

### 1. 前置条件

运行安装检查脚本确认依赖就绪：

```bash
bash ~/.workbuddy/skills/face-archive/scripts/install-check.sh
```

需要的 Python 依赖：`facenet-pytorch`、`Pillow`、`torch`。脚本会自动检测并提示安装。

### 2. 核心参数

用户需要提供以下信息（Agent 应通过对话收集）：

| 参数 | 必需 | 说明 | 默认值 |
|------|------|------|--------|
| **参考照片** | ✅ | 一张或多张包含目标人脸的清晰照片路径 | 无 |
| **扫描目录** | ❌ | 要扫描的目录路径，多个用逗号分隔 | 全盘扫描（`~/`） |
| **归档目录** | ❌ | 匹配照片拷贝到的目标目录 | `~/Desktop/人像归档_{名称}_{日期}` |
| **人物名称** | ❌ | 用于报告和目录命名 | `target` |
| **相似度阈值** | ❌ | 几何均值阈值，越大越严格 | `0.60`（匹配）/ `0.72`（高置信） |
| **操作模式** | ❌ | `copy`（拷贝）或 `move`（移动） | `copy` |

### 3. 运行方式

Agent 通过 Python 脚本执行人脸识别归档：

```bash
python3 ~/.workbuddy/skills/face-archive/scripts/face_archive.py \
  --reference "/path/to/reference_face.jpg" \
  --scan-dirs "/Users/xxx/Pictures,/Users/xxx/Documents" \
  --output-dir "/Users/xxx/Desktop/人像归档_小明" \
  --name "小明" \
  --threshold 0.60 \
  --high-confidence 0.72 \
  --mode copy
```

**全盘扫描示例**（不指定 `--scan-dirs` 时默认扫描 `~/`）：

```bash
python3 ~/.workbuddy/skills/face-archive/scripts/face_archive.py \
  --reference "/path/to/face.jpg" \
  --output-dir "/Users/xxx/Desktop/归档_小红" \
  --name "小红"
```

**多张参考照片**（用逗号分隔）：

```bash
python3 ~/.workbuddy/skills/face-archive/scripts/face_archive.py \
  --reference "/path/to/face1.jpg,/path/to/face2.jpg,/path/to/face3.jpg" \
  --output-dir "/Users/xxx/Desktop/归档_张三" \
  --name "张三"
```

### 4. 输出

脚本运行完成后会：

1. **拷贝/移动匹配照片** 到归档目录
2. **生成归档报告** `_归档报告.md`，包含：
   - 扫描统计（总扫描数、匹配数、排除数等）
   - 每张匹配照片的文件名、距离值、匹配原因
   - 未检测到人脸的照片列表（保留参考）
3. **控制台输出** 实时进度和统计

### 5. Agent 工作流

当用户请求人像归档时，Agent 应按以下步骤操作：

1. **收集参数**：询问用户参考照片路径、扫描范围、归档目录、人物名称
2. **检查依赖**：运行 `install-check.sh` 确认环境就绪
3. **执行归档**：调用 `face_archive.py` 并传入参数
4. **展示结果**：打开 `_归档报告.md` 向用户展示结果
5. **后续建议**：提醒用户检查"未检测到人脸"的照片，可能包含侧脸/远景/模糊照片

### 6. 技术细节

- **人脸检测**：MTCNN（多任务级联卷积网络），支持多人脸检测
- **人脸识别**：InceptionResnetV1（VGGFace2 预训练），512 维特征向量
- **相似度计算**：v3.0 几何均值评分（centroid_sim × individual_sim 的几何平均）
  - ≥ 0.72：高置信度匹配
  - ≥ 0.60：普通匹配
  - < 0.60：不匹配
- **AND 双重验证**：聚合中心相似度和最佳单特征相似度都必须 ≥ threshold × 0.90
- **负样本排斥**：自动收集非目标人脸，若候选人脸与负样本过于接近则降分
- **4方向 TTA**：原图(0.4) + 水平翻转(0.3) + ±5°微旋转(0.15×2)
- **top-K 平均**：参考特征 ≥ 3 时取 top-3 平均，更稳健
- **支持格式**：jpg, jpeg, png, heic, bmp, webp, gif, tiff
- **性能**：每张图约 0.1-0.5 秒（CPU），大批量时会显示进度
- **安全**：默认拷贝模式，不修改源文件；全程本地运行，不上传任何数据

### 7. 常见问题

**Q: 全盘扫描很慢怎么办？**
A: 建议指定具体目录（如 `~/Pictures,~/Documents,~/Desktop`），避免扫描系统目录。

**Q: 识别不准怎么调？**
A: 提高阈值更严格（如 0.65 或 0.70）。v3.0 的几何均值评分 + 负样本排斥已大幅减少假阳性，一般不需要额外调参。提供更多不同角度的参考照片效果更好。

**Q: HEIC 格式支持吗？**
A: 支持。如果 Pillow 无法读取 HEIC，脚本会自动跳过并记录。

**Q: 检测不到人脸怎么办？**
A: 可能是照片太小、人脸太远或角度问题。这些照片会列在报告的"未检测到人脸"部分，建议人工确认。
