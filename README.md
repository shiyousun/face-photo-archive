# 🧠 Face Archive — AI 人脸识别照片归档工具 | AI Face Recognition Photo Archiver

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/AI-FaceNet-green.svg" alt="AI">
  <img src="https://img.shields.io/badge/Version-3.0-orange.svg" alt="Version">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License">
</p>

<p align="center"><b>📖 <a href="#中文">中文</a> | <a href="#english">English</a></b></p>

> 📖 详细使用说明及使用案例 / Detailed guide & use cases：[微信公众号文章](https://mp.weixin.qq.com/s/CRDH92ZZeylJDTqIeViGmQ)

---

<a name="中文"></a>

## 🇨🇳 中文

> **给一张脸，找遍全盘。** 基于 facenet-pytorch 的本地 AI 人脸识别归档工具，从海量照片中精准找出特定人物的所有照片，统一归档。**全程本地运行，不上传任何数据。**

### 💡 解决什么问题？

你的电脑用了好多年，孩子的照片散落在几十个文件夹里——有的在 `下载`，有的在 `文档`，有的在某个不知名的项目目录。文件名更是一塌糊涂：`IMG_3847.jpg`、`photo_2024.png`、`截屏2025-01-15.jpg`……

**Face Archive** 解决这个问题：

1. 📸 给一张（或多张）参考人脸照片
2. 🔍 自动扫描整个电脑（或指定目录）的所有图片
3. 🧠 AI 人脸识别，精准匹配目标人物
4. 📁 匹配的照片统一拷贝到归档目录
5. 📊 生成详细的归档报告

### ✨ 核心功能

- 🧠 **FaceNet 深度识别**：基于 facenet-pytorch 的深度学习人脸特征提取，高精准度匹配
- 📸 **多参考照片**：支持多张参考照片取平均特征，显著提高识别准确率
- 🖥️ **全盘扫描**：可扫描整个用户目录或指定多个目录
- ⚡ **多线程并行**：可配置 worker 数量加速扫描
- 🎚️ **可调阈值**：相似度阈值可调，平衡精确率和召回率
- 📊 **归档报告**：输出匹配数量、相似度分布、扫描统计等详细报告
- 🔒 **100% 本地**：全程离线运行，不上传任何照片数据

### 🚀 快速开始

#### 安装依赖

```bash
pip3 install facenet-pytorch Pillow torch
```

或运行依赖检测脚本：
```bash
bash scripts/install-check.sh
```

#### 基础用法

```bash
# 单张参考照片，扫描指定目录
python3 scripts/face_archive.py \
  --reference "reference_face.jpg" \
  --scan-dirs "~/Pictures,~/Documents" \
  --output-dir "~/Desktop/归档_小明" \
  --name "小明"
```

#### 多张参考照片（推荐，更精准）

```bash
python3 scripts/face_archive.py \
  --reference "face1.jpg,face2.jpg,face3.jpg" \
  --scan-dirs "~/Pictures,~/Documents,~/Desktop" \
  --output-dir "~/Desktop/归档_张三" \
  --name "张三"
```

#### 全盘扫描

```bash
# 不指定 --scan-dirs 时默认扫描 ~/
python3 scripts/face_archive.py \
  --reference "reference.jpg" \
  --output-dir "~/Desktop/归档_目标" \
  --name "目标"
```

### 📋 完整参数

| 参数 | 必需 | 默认值 | 说明 |
|------|:----:|--------|------|
| `--reference`, `-r` | ✅ | — | 参考人脸照片路径，多张用逗号分隔 |
| `--scan-dirs`, `-s` | ❌ | `~/` | 扫描目录，多个用逗号分隔 |
| `--output-dir`, `-o` | ❌ | `~/Desktop/人像归档_{name}_{date}` | 归档输出目录 |
| `--name`, `-n` | ❌ | `target` | 人物名称（用于命名） |
| `--threshold`, `-t` | ❌ | `0.7` | 相似度阈值（0-1，越高越严格） |
| `--workers`, `-w` | ❌ | `4` | 并行处理线程数 |

### 📁 项目结构

```
face-photo-archive/
├── SKILL.md                  # AI Skill 定义
├── README.md                 # 本文件
├── LICENSE                   # MIT License
├── _skillhub_meta.json       # Skill 元数据
└── scripts/
    ├── face_archive.py       # 核心脚本（人脸检测+特征提取+匹配+归档）
    └── install-check.sh      # 依赖检测与安装脚本
```

### 🔧 技术原理

1. **人脸检测**：MTCNN 多任务级联卷积网络检测图片中的人脸区域
2. **特征提取**：InceptionResnetV1 (FaceNet) 将人脸映射到 512 维特征向量
3. **相似度计算**：计算参考照片特征与候选人脸特征的余弦相似度
4. **阈值判定**：超过设定阈值的照片判定为匹配，拷贝至归档目录
5. **多参考融合**：多张参考照片取特征平均值，提高鲁棒性

---

<a name="english"></a>

## 🇬🇧 English

> **Give a face, scan the entire disk.** A local AI face recognition archival tool based on facenet-pytorch. Accurately finds all photos of a specific person from massive photo collections and archives them. **100% local processing, no data uploads.**

### 💡 Problem Solved

After years of computer use, your child's photos are scattered across dozens of folders — some in `Downloads`, some in `Documents`, some in obscure project directories. Filenames are chaotic: `IMG_3847.jpg`, `photo_2024.png`, `Screenshot 2025-01-15.jpg`...

**Face Archive** solves this:

1. 📸 Provide one or more reference face photos
2. 🔍 Auto-scan the entire computer (or specified directories) for all images
3. 🧠 AI face recognition accurately matches the target person
4. 📁 Copy matched photos to a unified archive directory
5. 📊 Generate a detailed archive report

### ✨ Key Features

- 🧠 **FaceNet Deep Recognition**: Deep learning facial feature extraction via facenet-pytorch for high-accuracy matching
- 📸 **Multi-Reference Photos**: Use multiple reference photos to average features, significantly improving accuracy
- 🖥️ **Full Disk Scan**: Scan the entire user directory or specify multiple directories
- ⚡ **Multi-Threaded**: Configurable worker count for accelerated scanning
- 🎚️ **Adjustable Threshold**: Similarity threshold tuning to balance precision and recall
- 📊 **Archive Report**: Detailed output including match count, similarity distribution, scan statistics
- 🔒 **100% Local**: Fully offline operation, no photo data uploaded anywhere

### 🚀 Quick Start

#### Install Dependencies

```bash
pip3 install facenet-pytorch Pillow torch
```

Or run the dependency check script:
```bash
bash scripts/install-check.sh
```

#### Basic Usage

```bash
# Single reference photo, scan specified directories
python3 scripts/face_archive.py \
  --reference "reference_face.jpg" \
  --scan-dirs "~/Pictures,~/Documents" \
  --output-dir "~/Desktop/archive_john" \
  --name "John"
```

#### Multiple Reference Photos (Recommended)

```bash
python3 scripts/face_archive.py \
  --reference "face1.jpg,face2.jpg,face3.jpg" \
  --scan-dirs "~/Pictures,~/Documents,~/Desktop" \
  --output-dir "~/Desktop/archive_john" \
  --name "John"
```

#### Full Disk Scan

```bash
# Without --scan-dirs, defaults to ~/
python3 scripts/face_archive.py \
  --reference "reference.jpg" \
  --output-dir "~/Desktop/archive_target" \
  --name "target"
```

### 📋 Full Parameters

| Parameter | Required | Default | Description |
|-----------|:--------:|---------|-------------|
| `--reference`, `-r` | ✅ | — | Reference face photo path(s), comma-separated |
| `--scan-dirs`, `-s` | ❌ | `~/` | Directories to scan, comma-separated |
| `--output-dir`, `-o` | ❌ | `~/Desktop/archive_{name}_{date}` | Archive output directory |
| `--name`, `-n` | ❌ | `target` | Person name (for naming) |
| `--threshold`, `-t` | ❌ | `0.7` | Similarity threshold (0-1, higher = stricter) |
| `--workers`, `-w` | ❌ | `4` | Parallel processing threads |

### 📁 Project Structure

```
face-photo-archive/
├── SKILL.md                  # AI Skill definition
├── README.md                 # This file
├── LICENSE                   # MIT License
├── _skillhub_meta.json       # Skill metadata
└── scripts/
    ├── face_archive.py       # Core script (detect + extract + match + archive)
    └── install-check.sh      # Dependency check & install script
```

### 🔧 How It Works

1. **Face Detection**: MTCNN (Multi-task Cascaded Convolutional Networks) detects face regions in images
2. **Feature Extraction**: InceptionResnetV1 (FaceNet) maps faces to 512-dimensional feature vectors
3. **Similarity Calculation**: Computes cosine similarity between reference and candidate face features
4. **Threshold Decision**: Photos exceeding the threshold are classified as matches and copied to archive
5. **Multi-Reference Fusion**: Multiple reference photos are averaged for improved robustness

---

## 📄 License

MIT License - 自由使用 | Free to use

## 👨‍💻 Author / 作者

**友哥 (YooGe)** · 友哥 & AI 创造 | Created by YooGe & AI
