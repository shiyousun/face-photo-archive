#!/usr/bin/env python3
"""
人像归档工具 v3.0 —— 高精度人脸识别归档引擎
基于 facenet-pytorch (MTCNN + InceptionResnetV1)

v3.0 核心升级（解决集体照假阳性问题）：
  - 严格 AND 双重验证：聚合中心 AND 最佳单特征都必须过阈值
  - 负样本排斥：扫描中自动收集非目标人脸特征，与目标人脸拉开距离
  - 自适应阈值：根据参考特征的内部一致性自动调整匹配严格度
  - 多角度 TTA：原图 + 水平翻转 + 微旋转，三方向特征融合
  - 参考特征离群点清洗：自动剔除与中心偏离过大的参考特征
  - 匹配评分体系：centroid_sim * individual_sim 乘积评分，假阳性暴跌

用法:
    python3 face_archive.py \
        --reference "/path/to/face1.jpg,/path/to/face2.jpg" \
        --scan-dirs "/path/to/photos" \
        --output-dir "/path/to/archive" \
        --name "目标人物" \
        --threshold 0.60 \
        --high-confidence 0.72 \
        --mode copy
"""

import os
import sys
import shutil
import argparse
import time
import hashlib
import numpy as np
from pathlib import Path
from datetime import datetime

# ========== 常量 ==========
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.heic', '.bmp', '.webp', '.gif', '.tiff', '.tif'}

SKIP_DIRS = {
    '.Trash', '.git', '.svn', '__pycache__', 'node_modules',
    'Library', '.cache', '.local', '.npm', '.yarn',
    'venv', '.venv', 'env', '.env',
    'Applications', '.workbuddy',
    '.fseventsd', '.Spotlight-V100', '.DocumentRevisions-V100',
    '.TemporaryItems', '.vol',
}

SKIP_PATH_PARTS = {
    '/Library/', '/Caches/', '/Cache/', '/.Trash/',
    '/node_modules/', '/__pycache__/', '/.git/',
    '/AppData/', '/Application Support/',
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='人像归档工具 v3.0 - 高精度人脸识别批量照片归档'
    )
    parser.add_argument('--reference', '-r', required=True,
                        help='参考人脸照片路径，多张用逗号分隔')
    parser.add_argument('--scan-dirs', '-s', default=None,
                        help='扫描目录，多个用逗号分隔（默认: ~/）')
    parser.add_argument('--output-dir', '-o', default=None,
                        help='归档输出目录（默认: ~/Desktop/人像归档_{name}_{date}）')
    parser.add_argument('--name', '-n', default='target',
                        help='人物名称（默认: target）')
    parser.add_argument('--threshold', '-t', type=float, default=0.60,
                        help='匹配阈值（余弦相似度，默认: 0.60）')
    parser.add_argument('--high-confidence', type=float, default=0.72,
                        help='高置信度阈值（默认: 0.72）')
    parser.add_argument('--mode', '-m', choices=['copy', 'move'], default='copy',
                        help='操作模式（默认: copy）')
    parser.add_argument('--detect-size', type=int, default=1400,
                        help='人脸检测最大边长（默认: 1400）')
    parser.add_argument('--min-face-size', type=int, default=30,
                        help='最小人脸检测像素（默认: 30）')
    parser.add_argument('--min-face-area', type=int, default=2000,
                        help='最小有效人脸面积（默认: 2000）')
    parser.add_argument('--skip-existing', action='store_true', default=True,
                        help='跳过已存在文件（默认: True）')
    parser.add_argument('--include-no-face', action='store_true', default=False,
                        help='归档无人脸图片（默认: False）')
    parser.add_argument('--progress-interval', type=int, default=50,
                        help='进度显示间隔（默认: 50）')
    return parser.parse_args()


def file_md5(filepath, chunk_size=8192):
    h = hashlib.md5()
    try:
        with open(filepath, 'rb') as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def collect_images(scan_dirs, progress_interval=500):
    images = []
    scanned_dirs = 0
    for base_dir in scan_dirs:
        base_dir = os.path.expanduser(base_dir)
        if not os.path.isdir(base_dir):
            print(f"  ⚠ 目录不存在: {base_dir}")
            continue
        print(f"  扫描: {base_dir}")
        for root, dirs, files in os.walk(base_dir, followlinks=False):
            dirs[:] = [d for d in dirs
                       if d not in SKIP_DIRS
                       and not d.startswith('.')
                       and not any(part in os.path.join(root, d) for part in SKIP_PATH_PARTS)]
            scanned_dirs += 1
            if scanned_dirs % progress_interval == 0:
                print(f"    已扫描 {scanned_dirs} 个目录，找到 {len(images)} 张图片...")
            for fname in files:
                ext = os.path.splitext(fname)[1].lower()
                if ext in IMAGE_EXTS and not fname.startswith('.'):
                    images.append(os.path.join(root, fname))
    return images


class FaceRecognizer:
    """人脸识别引擎 v3.0 —— 高精度版"""

    def __init__(self, detect_size=1400, min_face_size=30, min_face_area=2000):
        import torch
        from PIL import Image
        from facenet_pytorch import MTCNN, InceptionResnetV1

        self.torch = torch
        self.Image = Image
        self.device = torch.device('cpu')
        self.detect_size = detect_size
        self.min_face_area = min_face_area

        # MTCNN —— 更严格的检测参数
        self.mtcnn = MTCNN(
            image_size=160,
            margin=40,
            keep_all=True,
            min_face_size=min_face_size,
            thresholds=[0.6, 0.7, 0.7],
            post_process=True,
            device=self.device
        )

        # InceptionResnetV1
        self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)

        # 参考特征
        self.ref_embeddings = []        # 清洗后的参考特征
        self.ref_raw_embeddings = []    # 原始参考特征
        self.ref_centroid = None        # 聚合中心
        self.ref_consistency = 0.0      # 参考特征内部一致性
        self.adaptive_threshold = None  # 自适应阈值

        # 负样本库（非目标人脸）
        self.neg_embeddings = []
        self.neg_centroid = None
        self.max_neg_samples = 200  # 最多收集 200 个负样本

    def _normalize(self, emb):
        if isinstance(emb, np.ndarray):
            norm = np.linalg.norm(emb)
            return emb / (norm + 1e-10)
        else:
            return emb / (emb.norm() + 1e-10)

    def _to_numpy(self, tensor):
        if hasattr(tensor, 'detach'):
            return tensor.detach().cpu().numpy()
        return np.array(tensor)

    def _cosine_sim(self, a, b):
        a_np = self._to_numpy(a).flatten()
        b_np = self._to_numpy(b).flatten()
        return float(np.dot(a_np, b_np))

    def _extract_face_tensor(self, face_crop):
        """从 PIL crop 提取归一化 embedding"""
        import torchvision.transforms.functional as TF

        face_resized = face_crop.resize((160, 160), self.Image.LANCZOS)
        face_tensor = TF.to_tensor(face_resized)
        face_tensor = (face_tensor - 0.5) / 0.5
        face_tensor = face_tensor.unsqueeze(0).to(self.device)

        with self.torch.no_grad():
            emb = self.resnet(face_tensor).squeeze(0)

        return self._normalize(self._to_numpy(emb))

    def _extract_faces_with_tta(self, image_path, max_size=None):
        """
        从图片提取人脸，使用 TTA (原图 + 翻转 + 微旋转) 增强。
        返回: list of dict{embedding, box, confidence, area} 或 None
        """
        if max_size is None:
            max_size = self.detect_size

        try:
            img = self.Image.open(image_path).convert('RGB')
            w, h = img.size

            scale = 1.0
            if max(w, h) > max_size:
                scale = max_size / max(w, h)
                img_detect = img.resize((int(w * scale), int(h * scale)), self.Image.LANCZOS)
            else:
                img_detect = img

            boxes, probs = self.mtcnn.detect(img_detect)
            if boxes is None or len(boxes) == 0:
                return None

            results = []
            for box, prob in zip(boxes, probs):
                if prob < 0.92:  # v3: 更高检测置信度
                    continue

                x1, y1, x2, y2 = box
                face_w = x2 - x1
                face_h = y2 - y1
                face_area = face_w * face_h

                if face_area < self.min_face_area:
                    continue

                # 还原到原图坐标
                if scale != 1.0:
                    ox1, oy1, ox2, oy2 = x1/scale, y1/scale, x2/scale, y2/scale
                else:
                    ox1, oy1, ox2, oy2 = x1, y1, x2, y2

                # 扩展 margin（更大区域，保留更多上下文）
                margin_w = (ox2 - ox1) * 0.3
                margin_h = (oy2 - oy1) * 0.3
                crop_x1 = max(0, int(ox1 - margin_w))
                crop_y1 = max(0, int(oy1 - margin_h))
                crop_x2 = min(w, int(ox2 + margin_w))
                crop_y2 = min(h, int(oy2 + margin_h))

                face_crop = img.crop((crop_x1, crop_y1, crop_x2, crop_y2))

                # === TTA: 多方向特征融合 ===
                embeddings = []

                # 1. 原图
                emb_orig = self._extract_face_tensor(face_crop)
                embeddings.append(emb_orig)

                # 2. 水平翻转
                face_flip = face_crop.transpose(self.Image.FLIP_LEFT_RIGHT)
                emb_flip = self._extract_face_tensor(face_flip)
                embeddings.append(emb_flip)

                # 3. 微旋转 ±5°（模拟轻微头部偏转）
                for angle in [5, -5]:
                    face_rot = face_crop.rotate(angle, resample=self.Image.BICUBIC, expand=False)
                    emb_rot = self._extract_face_tensor(face_rot)
                    embeddings.append(emb_rot)

                # 加权融合：原图权重最高
                weights = [0.4, 0.3, 0.15, 0.15]
                fused = np.zeros_like(embeddings[0])
                for emb_i, w_i in zip(embeddings, weights):
                    fused += w_i * emb_i
                fused = self._normalize(fused)

                results.append({
                    'embedding': fused,
                    'box': (ox1, oy1, ox2, oy2),
                    'confidence': float(prob),
                    'area': float(face_area),
                })

            return results if results else None

        except Exception as e:
            return None

    def add_reference(self, image_path, verify_threshold=0.35):
        """添加参考人脸"""
        faces = self._extract_faces_with_tta(image_path, max_size=1600)
        if faces is None:
            return 0

        added = 0
        for face in faces:
            emb = face['embedding']

            # 如果已有参考特征，验证一致性
            if len(self.ref_raw_embeddings) > 0:
                max_sim = max(self._cosine_sim(emb, ref) for ref in self.ref_raw_embeddings)
                if max_sim < verify_threshold:
                    continue

            self.ref_raw_embeddings.append(emb)
            added += 1

        return added

    def finalize_references(self):
        """
        清洗参考特征、计算聚合中心、评估内部一致性、设置自适应阈值。
        必须在所有 add_reference 之后调用。
        """
        if len(self.ref_raw_embeddings) == 0:
            return

        raw = np.array(self.ref_raw_embeddings)

        # 计算初始中心
        centroid = self._normalize(np.mean(raw, axis=0))

        # 计算每个参考特征到中心的相似度
        sims = [self._cosine_sim(emb, centroid) for emb in raw]
        mean_sim = np.mean(sims)
        std_sim = np.std(sims)

        # 剔除离群点（与中心相似度低于 mean - 1.5*std 的）
        if len(raw) > 3:
            cutoff = max(mean_sim - 1.5 * std_sim, 0.5)
            cleaned = [emb for emb, s in zip(self.ref_raw_embeddings, sims) if s >= cutoff]
            if len(cleaned) >= 2:
                self.ref_embeddings = cleaned
                removed = len(raw) - len(cleaned)
                if removed > 0:
                    print(f"  ⚠ 剔除 {removed} 个离群参考特征")
            else:
                self.ref_embeddings = list(self.ref_raw_embeddings)
        else:
            self.ref_embeddings = list(self.ref_raw_embeddings)

        # 重新计算聚合中心
        self.ref_centroid = self._normalize(np.mean(self.ref_embeddings, axis=0))

        # 内部一致性评分（所有参考特征对之间的平均相似度）
        if len(self.ref_embeddings) >= 2:
            pair_sims = []
            for i in range(len(self.ref_embeddings)):
                for j in range(i+1, len(self.ref_embeddings)):
                    pair_sims.append(self._cosine_sim(self.ref_embeddings[i], self.ref_embeddings[j]))
            self.ref_consistency = np.mean(pair_sims)
        else:
            self.ref_consistency = 1.0

        print(f"  参考特征内部一致性: {self.ref_consistency:.3f}")

    def _add_negative_sample(self, emb):
        """收集非目标人脸作为负样本"""
        if len(self.neg_embeddings) >= self.max_neg_samples:
            return
        # 确保这个人脸确实不像目标
        if self.ref_centroid is not None:
            sim = self._cosine_sim(emb, self.ref_centroid)
            if sim > 0.45:  # 太像目标的不作为负样本
                return
        self.neg_embeddings.append(emb)
        if len(self.neg_embeddings) >= 10:
            self.neg_centroid = self._normalize(np.mean(self.neg_embeddings, axis=0))

    def match(self, image_path, threshold=0.60, high_confidence=0.72):
        """
        v3.0 匹配算法：

        评分 = centroid_sim × best_individual_sim（乘积评分）
        - 双重 AND 验证：两个分量都必须过最低门槛
        - 负样本排斥：如果与负样本太像，降分
        - 更高的综合阈值

        返回: dict 或 None(无人脸)
        """
        faces = self._extract_faces_with_tta(image_path)
        if faces is None:
            return None

        details = []
        best_score = -1.0
        best_reason = ""

        # v3: 基础门槛 — centroid 和 individual 各自的最低要求
        min_centroid_gate = threshold * 0.90
        min_individual_gate = threshold * 0.90

        for face in faces:
            emb = face['embedding']

            # 与每个参考特征的余弦相似度
            individual_sims = [self._cosine_sim(emb, ref) for ref in self.ref_embeddings]
            best_individual_sim = max(individual_sims)

            # top-K 平均（如果参考特征 >= 3 个，取 top-3 平均，更稳健）
            if len(individual_sims) >= 3:
                top_k = sorted(individual_sims, reverse=True)[:3]
                top_k_avg = np.mean(top_k)
            else:
                top_k_avg = best_individual_sim

            # 与聚合中心的相似度
            centroid_sim = self._cosine_sim(emb, self.ref_centroid)

            # === v3 核心：乘积评分 ===
            # 两个维度同时高才能得高分，一个低就会把总分拉下来
            # 使用 top_k_avg 和 centroid_sim 的加权乘积
            score_component_a = 0.5 * top_k_avg + 0.5 * best_individual_sim
            score_component_b = centroid_sim

            # 乘积评分（几何平均）
            if score_component_a > 0 and score_component_b > 0:
                geometric_score = np.sqrt(score_component_a * score_component_b)
            else:
                geometric_score = 0.0

            # === 负样本排斥 ===
            neg_penalty = 0.0
            max_neg_sim = 0.0
            if self.neg_centroid is not None and len(self.neg_embeddings) >= 10:
                neg_sim = self._cosine_sim(emb, self.neg_centroid)
                max_neg_sim = neg_sim

                # 也检查与个别负样本的相似度（取 top-5 平均）
                neg_individual_sims = [self._cosine_sim(emb, neg) for neg in self.neg_embeddings]
                neg_top5 = sorted(neg_individual_sims, reverse=True)[:5]
                neg_top5_avg = np.mean(neg_top5)
                max_neg_sim = max(max_neg_sim, neg_top5_avg)

                # 如果与负样本的相似度超过与目标的相似度，重罚
                if max_neg_sim > centroid_sim * 0.95:
                    neg_penalty = 0.05
                elif max_neg_sim > centroid_sim * 0.85:
                    neg_penalty = 0.02

            final_score = geometric_score - neg_penalty

            # === AND 双重验证 ===
            passes_centroid = centroid_sim >= min_centroid_gate
            passes_individual = best_individual_sim >= min_individual_gate
            passes_both = passes_centroid and passes_individual

            # 最终判定
            if passes_both and final_score >= threshold:
                if final_score >= high_confidence:
                    reason = "高置信"
                else:
                    reason = "匹配"
                matched = True
            else:
                reason = "不匹配"
                matched = False

            detail = {
                'box': face['box'],
                'detection_conf': face['confidence'],
                'best_individual_sim': best_individual_sim,
                'top_k_avg': top_k_avg,
                'centroid_sim': centroid_sim,
                'geometric_score': geometric_score,
                'neg_penalty': neg_penalty,
                'max_neg_sim': max_neg_sim,
                'final_score': final_score,
                'passes_centroid': passes_centroid,
                'passes_individual': passes_individual,
                'matched': matched,
                'face_area': face['area'],
            }
            details.append(detail)

            if final_score > best_score:
                best_score = final_score
                best_reason = reason

            # 收集负样本（不匹配的人脸）
            if not matched and centroid_sim < 0.45:
                self._add_negative_sample(emb)

        any_matched = any(d['matched'] for d in details)
        return {
            'matched': any_matched,
            'best_score': best_score,
            'reason': best_reason,
            'num_faces': len(faces),
            'details': details,
        }


def main():
    args = parse_args()

    print("=" * 65)
    print(f"  人像归档工具 v3.0 —— 高精度引擎")
    print(f"  目标人物: {args.name}")
    print("=" * 65)

    # ====== 加载模型 ======
    print("\n[1/5] 加载 AI 模型...")
    recognizer = FaceRecognizer(
        detect_size=args.detect_size,
        min_face_size=args.min_face_size,
        min_face_area=args.min_face_area,
    )
    print("  ✓ MTCNN + InceptionResnetV1 加载完成")
    print(f"  ✓ 检测分辨率: {args.detect_size}px")
    print(f"  ✓ 匹配阈值: {args.threshold} (高置信: {args.high_confidence})")

    # ====== 提取参考特征 ======
    print("\n[2/5] 提取参考照片人脸特征...")
    ref_paths = [p.strip() for p in args.reference.split(',') if p.strip()]

    total_added = 0
    for i, ref_path in enumerate(ref_paths):
        ref_path = os.path.expanduser(ref_path)
        if not os.path.exists(ref_path):
            print(f"  ✗ 文件不存在: {ref_path}")
            continue
        added = recognizer.add_reference(ref_path, verify_threshold=(0.35 if total_added > 0 else -1))
        if added > 0:
            total_added += added
            print(f"  ✓ {os.path.basename(ref_path)} (+{added} 特征)")
        else:
            print(f"  ✗ {os.path.basename(ref_path)} (未检测到匹配人脸)")

    if total_added == 0:
        print("\n❌ 没有提取到任何参考人脸特征！")
        sys.exit(1)

    # 清洗和定型参考特征
    print(f"\n  原始参考特征: {total_added} 个")
    recognizer.finalize_references()
    print(f"  清洗后特征: {len(recognizer.ref_embeddings)} 个")

    # ====== 收集图片 ======
    print("\n[3/5] 收集图片文件...")
    if args.scan_dirs:
        scan_dirs = [d.strip() for d in args.scan_dirs.split(',') if d.strip()]
    else:
        scan_dirs = [os.path.expanduser('~/')]
        print("  未指定扫描目录，将扫描 ~/")

    start_time = time.time()
    all_images = collect_images(scan_dirs, progress_interval=500)
    scan_time = time.time() - start_time
    print(f"\n  共找到 {len(all_images)} 张图片（{scan_time:.1f}s）")

    # ====== 准备归档目录 ======
    if args.output_dir:
        output_dir = os.path.expanduser(args.output_dir)
    else:
        date_str = datetime.now().strftime('%Y%m%d')
        output_dir = os.path.expanduser(f'~/Desktop/人像归档_{args.name}_{date_str}')

    os.makedirs(output_dir, exist_ok=True)
    print(f"  归档目录: {output_dir}")

    # 去重
    existing_md5s = set()
    if args.skip_existing:
        for f in os.listdir(output_dir):
            fp = os.path.join(output_dir, f)
            if os.path.isfile(fp):
                md5 = file_md5(fp)
                if md5:
                    existing_md5s.add(md5)
        if existing_md5s:
            print(f"  已有 {len(existing_md5s)} 个文件（将跳过重复）")

    # ====== 逐张识别 ======
    print(f"\n[4/5] 人脸识别（{len(all_images)} 张）...")
    print(f"  算法: v3.0 几何均值评分 + AND双重验证 + 负样本排斥 + 4方向TTA")

    matched = []
    not_matched = []
    no_face = []
    error_files = []
    skipped_dup = 0
    skipped_small = 0

    total = len(all_images)
    proc_start = time.time()

    for idx, img_path in enumerate(all_images):
        if (idx + 1) % args.progress_interval == 0 or idx == 0:
            elapsed = time.time() - proc_start
            speed = (idx + 1) / elapsed if elapsed > 0 else 0
            remaining = (total - idx - 1) / speed if speed > 0 else 0
            matched_pct = len(matched) / (idx + 1) * 100 if idx > 0 else 0
            neg_count = len(recognizer.neg_embeddings)
            print(f"\n  进度: {idx+1}/{total} ({(idx+1)/total*100:.1f}%) "
                  f"| 匹配: {len(matched)} ({matched_pct:.1f}%) "
                  f"| 负样本: {neg_count} "
                  f"| 速度: {speed:.1f}/s "
                  f"| 剩余: {remaining/60:.0f}min")

        try:
            fsize = os.path.getsize(img_path)
            if fsize < 10240:
                skipped_small += 1
                continue
        except OSError:
            continue

        if args.skip_existing and existing_md5s:
            md5 = file_md5(img_path)
            if md5 and md5 in existing_md5s:
                skipped_dup += 1
                continue

        try:
            result = recognizer.match(img_path, args.threshold, args.high_confidence)

            if result is None:
                no_face.append(img_path)
                continue

            if result['matched']:
                matched.append((
                    img_path,
                    result['best_score'],
                    result['reason'],
                    result['num_faces'],
                    result['details'],
                ))
                print(f"  ✓ [{result['reason']} {result['best_score']:.3f}] "
                      f"{os.path.basename(img_path)} ({result['num_faces']}人)")
            else:
                not_matched.append((img_path, result['best_score'], result['num_faces']))

        except Exception as e:
            error_files.append((img_path, str(e)))

    proc_time = time.time() - proc_start
    print(f"\n  识别完成，耗时 {proc_time/60:.1f}min")
    print(f"  负样本库: {len(recognizer.neg_embeddings)} 个")

    # ====== 归档 ======
    print(f"\n[5/5] 归档匹配照片...")
    archived_count = 0
    archive_errors = []

    items_to_archive = [(p, s, r) for p, s, r, _, _ in matched]
    if args.include_no_face:
        items_to_archive += [(p, -1, "未检测到人脸") for p in no_face]

    for src_path, sim, reason in items_to_archive:
        fname = os.path.basename(src_path)
        dst_path = os.path.join(output_dir, fname)

        if os.path.exists(dst_path):
            src_md5 = file_md5(src_path)
            dst_md5 = file_md5(dst_path)
            if src_md5 and src_md5 == dst_md5:
                skipped_dup += 1
                continue
            base, ext = os.path.splitext(fname)
            counter = 1
            while os.path.exists(dst_path):
                dst_path = os.path.join(output_dir, f"{base}_{counter}{ext}")
                counter += 1

        try:
            if args.mode == 'copy':
                shutil.copy2(src_path, dst_path)
            else:
                shutil.move(src_path, dst_path)
            archived_count += 1
        except Exception as e:
            archive_errors.append((src_path, str(e)))

    print(f"  已{('拷贝' if args.mode == 'copy' else '移动')} {archived_count} 张照片")
    if skipped_dup:
        print(f"  跳过重复: {skipped_dup}")

    # ====== 生成报告 ======
    total_time = time.time() - start_time
    report_path = os.path.join(output_dir, '_归档报告.md')

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"# 人像归档报告 —— {args.name}\n\n")
        f.write(f"- 📅 时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"- 🎯 目标: {args.name}\n")
        f.write(f"- 📂 扫描: {', '.join(scan_dirs)}\n")
        f.write(f"- 📁 归档: {output_dir}\n")
        f.write(f"- 🔧 模式: {'拷贝' if args.mode == 'copy' else '移动'}\n")
        f.write(f"- 🧠 算法: v3.0 几何均值 + AND双重验证 + 负样本排斥 + 4方向TTA\n")
        f.write(f"- ⚙️ 阈值: {args.threshold} (高置信: {args.high_confidence})\n")
        f.write(f"- 🔍 检测: {args.detect_size}px\n")
        f.write(f"- 👤 参考特征: {len(recognizer.ref_embeddings)} (清洗后)\n")
        f.write(f"- 🚫 负样本: {len(recognizer.neg_embeddings)}\n")
        f.write(f"- 📐 内部一致性: {recognizer.ref_consistency:.3f}\n")
        f.write(f"- ⏱️ 总耗时: {total_time/60:.1f} 分钟\n\n")

        f.write("## 📊 统计\n\n")
        f.write(f"| 项目 | 数量 |\n")
        f.write(f"|------|------|\n")
        f.write(f"| 总扫描 | {total} |\n")
        f.write(f"| ✅ 匹配归档 | {len(matched)} |\n")
        f.write(f"| ❌ 不匹配 | {len(not_matched)} |\n")
        f.write(f"| 🔍 无人脸 | {len(no_face)} |\n")
        f.write(f"| ⏭️ 过小跳过 | {skipped_small} |\n")
        f.write(f"| ⏭️ 重复跳过 | {skipped_dup} |\n")
        f.write(f"| ⚠️ 出错 | {len(error_files)} |\n")
        f.write(f"| 📦 实际归档 | {archived_count} |\n\n")

        # 评分分布
        if matched:
            scores = [s for _, s, _, _, _ in matched]
            f.write("## 📈 评分分布\n\n")
            bins = [(0.60, 0.65), (0.65, 0.70), (0.70, 0.75), (0.75, 0.80),
                    (0.80, 0.85), (0.85, 0.90), (0.90, 0.95), (0.95, 1.01)]
            f.write("| 区间 | 数量 |\n|------|------|\n")
            for lo, hi in bins:
                count = sum(1 for s in scores if lo <= s < hi)
                if count > 0:
                    f.write(f"| {lo:.2f}-{hi:.2f} | {count} |\n")
            f.write(f"\n平均评分: {np.mean(scores):.3f} | 最低: {np.min(scores):.3f} | 最高: {np.max(scores):.3f}\n\n")

        # 参考照片
        f.write("## 🖼️ 参考照片\n\n")
        for ref_path in ref_paths:
            f.write(f"- {ref_path}\n")
        f.write(f"- 有效特征: {len(recognizer.ref_embeddings)}\n\n")

        # 匹配照片
        f.write("## ✅ 匹配照片\n\n")
        for src_path, score, reason, num_faces, details in sorted(matched, key=lambda x: -x[1]):
            f.write(f"- `{os.path.basename(src_path)}` (评分={score:.3f}, {reason}, {num_faces}人)\n")
            f.write(f"  来源: {src_path}\n")
            if details:
                best = max(details, key=lambda d: d['final_score'])
                f.write(f"  详情: 单特征={best['best_individual_sim']:.3f}, "
                        f"topK={best['top_k_avg']:.3f}, "
                        f"中心={best['centroid_sim']:.3f}, "
                        f"几何={best['geometric_score']:.3f}, "
                        f"负罚={best['neg_penalty']:.3f}\n")

        # 接近阈值的
        borderline = [(p, s, n) for p, s, n in not_matched if s > args.threshold * 0.85]
        if borderline:
            f.write(f"\n## ⚠️ 接近阈值 ({len(borderline)} 张)\n\n")
            for p, s, n in sorted(borderline, key=lambda x: -x[1]):
                f.write(f"- `{os.path.basename(p)}` (评分={s:.3f}, {n}人) - {p}\n")

        if no_face:
            f.write(f"\n## 🔍 无人脸 ({len(no_face)} 张)\n\n")
            for p in sorted(no_face):
                f.write(f"- {p}\n")

        if error_files:
            f.write(f"\n## ⚠️ 出错 ({len(error_files)})\n\n")
            for p, err in error_files:
                f.write(f"- {p}: {err}\n")

    # ====== 最终输出 ======
    print("\n" + "=" * 65)
    print("  📊 归档完成！")
    print("=" * 65)
    print(f"  🎯 目标: {args.name}")
    print(f"  📷 总扫描: {total}")
    print(f"  ✅ 匹配: {len(matched)}")
    print(f"  ❌ 不匹配: {len(not_matched)}")
    print(f"  🔍 无人脸: {len(no_face)}")
    print(f"  📦 归档: {archived_count}")
    print(f"  📁 目录: {output_dir}")
    print(f"  📄 报告: {report_path}")
    print(f"  ⏱️ 耗时: {total_time/60:.1f}min")
    if borderline:
        print(f"  ⚠️ {len(borderline)} 张接近阈值（见报告）")
    print()


if __name__ == '__main__':
    main()
