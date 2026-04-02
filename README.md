# 🧠 Face Archive — AI 人脸识别照片归档工具
> 详细使用说明及使用案例：https://mp.weixin.qq.com/s/CRDH92ZZeylJDTqIeViGmQ

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/AI-FaceNet-green.svg" alt="AI">
  <img src="https://img.shields.io/badge/Version-3.0-orange.svg" alt="Version">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License">
</p>

> **给一张脸，找遍全盘。** 基于 facenet-pytorch 的本地 AI 人脸识别归档工具，从海量照片中精准找出特定人物的所有照片，统一归档。


## ✨ 这是什么？

你的电脑用了好多年，孩子的照片散落在几十个文件夹里——有的在 `下载`，有的在 `文档`，有的在某个不知名的项目目录。文件名更是一塌糊涂：`IMG_3847.jpg`、`photo_2024.png`、`截屏2025-01-15.jpg`……

**Face Archive** 解决这个问题：

1. 📸 给一张（或多张）参考人脸照片
2. 🔍 自动扫描整个电脑（或指定目录）的所有图片
3. 🧠 AI 人脸识别，精准匹配目标人物
4. 📁 匹配的照片统一拷贝到归档目录
5. 📊 生成详细的归档报告

**全程本地运行，不上传任何数据。**

## 🚀 快速开始

### 1. 安装依赖

```bash
pip3 install facenet-pytorch Pillow torch
```

或运行依赖检测脚本：

```bash
bash scripts/install-check.sh
```

### 2. 基础用法

```bash
# 单张参考照片，扫描指定目录
python3 scripts/face_archive.py \
  --reference "/path/to/reference_face.jpg" \
  --scan-dirs "/Users/xxx/Pictures,/Users/xxx/Documents" \
  --output-dir "/Users/xxx/Desktop/归档_小明" \
  --name "小明"
```

### 3. 多张参考照片（推荐，更精准）

```bash
python3 scripts/face_archive.py \
  --reference "face1.jpg,face2.jpg,face3.jpg" \
  --scan-dirs "~/Pictures,~/Documents,~/Desktop" \
  --output-dir "~/Desktop/归档_张三" \
  --name "张三"
```

### 4. 全盘扫描

```bash
# 不指定 --scan-dirs 时默认扫描 ~/
python3 scripts/face_archive.py \
  --reference "reference.jpg" \
  --output-dir "~/Desktop/归档_目标" \
  --name "目标"
```

## 📋 完整参数

| 参数 | 必需 | 说明 | 默认值 |
|------|:----:|------|--------|
| `--reference`, `-r` | ✅ | 参考人脸照片路径，多张用逗号分隔 | — |
| `--scan-dirs`, `-s` | ❌ | 扫描目录，多个用逗号分隔 | `~/`（全盘） |
| `--output-dir`, `-o` | ❌ | 归档输出目录 | `~/Desktop/人像归档_{name}_{date}` |
| `--name`, `-n` | ❌ | 人物名称 | `target` |
| `--threshold`, `-t` | ❌ | 匹配阈值（越大越严格） | `0.60` |
| `--high-confidence` | ❌ | 高置信度阈值 | `0.72` |
| `--mode`, `-m` | ❌ | `copy`（拷贝）或 `move`（移动） | `copy` |
| `--detect-size` | ❌ | 人脸检测最大边长（px） | `1400` |
| `--min-face-size` | ❌ | 最小人脸检测像素 | `30` |
| `--min-face-area` | ❌ | 最小有效人脸面积 | `2000` |
| `--progress-interval` | ❌ | 进度显示间隔 | `50` |
| `--include-no-face` | ❌ | 是否归档无人脸的图片 | `False` |

## 🧠 v3.0 算法详解

### 核心架构

```
参考照片 ──→ MTCNN 人脸检测 ──→ InceptionResnetV1 特征提取
                                        │
                                   4方向 TTA 增强
                                   (原图+翻转+±5°旋转)
                                        │
                                   参考特征清洗
                                   (剔除离群点)
                                        │
                                    聚合中心计算
                                        │
                                        ▼
待识别照片 ──→ MTCNN 检测 ──→ 特征提取 ──→ 双重匹配评分
                                        │
                              ┌─────────┴─────────┐
                              │                   │
                         聚合中心相似度      最佳单特征相似度
                              │                   │
                              └─────────┬─────────┘
                                        │
                                  几何均值评分
                                  (√(a × b))
                                        │
                                  负样本排斥
                                  (降低假阳性)
                                        │
                                  AND 双重验证
                                  (两路都要过)
                                        │
                                   ✅ 匹配 / ❌ 不匹配
```

### 六大核心技术

#### 1. 几何均值评分
```
score = √(centroid_sim × individual_sim)
```
vs 传统加权平均：一个维度低分就能把总分拉下来，假阳性暴跌。

#### 2. 严格 AND 双重验证
聚合中心相似度 **AND** 最佳单特征相似度都必须 ≥ `threshold × 0.90`。
v2 用的是 OR 逻辑，容易放过假阳性。

#### 3. 负样本排斥
扫描过程中自动收集 200+ 个非目标人脸。如果候选人脸跟负样本太像，降分 0.02~0.05。有效抑制"长得有点像"的误匹配。

#### 4. 4方向 TTA（Test-Time Augmentation）
| 方向 | 权重 | 说明 |
|------|------|------|
| 原图 | 0.40 | 基准特征 |
| 水平翻转 | 0.30 | 左右对称增强 |
| +5° 旋转 | 0.15 | 模拟轻微头部偏转 |
| -5° 旋转 | 0.15 | 模拟轻微头部偏转 |

四个方向的特征加权融合，比单方向更鲁棒。

#### 5. 参考特征清洗
自动计算所有参考特征与中心的相似度，剔除 `mean - 1.5σ` 以外的离群点。避免一张低质量参考照片拖低整体精度。

#### 6. top-K 平均
参考特征 ≥ 3 个时，取与候选人脸最相似的 top-3 平均，比全部平均或取最大值更稳健。

### 算法演进

| 版本 | 评分方式 | 验证逻辑 | 负样本 | TTA | 阈值 |
|------|---------|---------|--------|-----|------|
| v1.0 | L2 距离 | 单阈值 | ❌ | ❌ | 1.0 |
| v2.0 | 加权平均 | OR | ❌ | 2方向 | 0.55 |
| **v3.0** | **几何均值** | **AND** | **✅ 200+** | **4方向** | **0.60** |

### 实测效果（乐天照片集）

| 指标 | v2.0 | v3.0 | 改善 |
|------|------|------|------|
| 匹配总数 | 133 | 131 | -2（减少假阳性） |
| 平均评分 | — | 0.735 | — |
| 最低评分 | 0.468 | 0.601 | +0.133 |
| 低分区(假阳性) | 68张 | 34张 | **-50%** |
| 地理获奖.jpg | 0.480 | 0.888 | **+0.408** |

## 📊 输出示例

运行完成后生成 `_归档报告.md`，包含：

- 📈 评分分布统计
- ✅ 每张匹配照片的详细评分（单特征/topK/中心/几何/负罚）
- ⚠️ 接近阈值的边缘照片（供人工确认）
- 🔍 未检测到人脸的照片列表
- 📊 扫描统计（总数/匹配/不匹配/无人脸/跳过/出错）

## 🖥️ 支持格式

jpg, jpeg, png, heic, bmp, webp, gif, tiff

## ⚡ 性能

- 每张图约 0.1~0.5 秒（CPU）
- 500 张照片约 2~4 分钟
- 实时进度显示，大批量不焦虑

## 🔒 隐私安全

- **全程本地运行**，不联网、不上传任何数据
- 默认拷贝模式，**不修改源文件**
- 基于 facenet-pytorch 开源模型，透明可信

## 🤖 CodeBuddy Skill

本工具也是一个 [CodeBuddy](https://www.codebuddy.cn/) Skill，安装到 `~/.workbuddy/skills/face-archive/` 后，可以直接在 CodeBuddy 中通过对话调用：

> "帮我把电脑里所有小明的照片找出来"

CodeBuddy 会自动收集参数、运行识别、展示归档报告。

## 📄 License

MIT License

## 🙏 致谢

- [facenet-pytorch](https://github.com/timesler/facenet-pytorch) — MTCNN + InceptionResnetV1 实现
- [PyTorch](https://pytorch.org/) — 深度学习框架
- [Pillow](https://pillow.readthedocs.io/) — 图像处理

---

**Made with ❤️ by 友哥 & AI**
