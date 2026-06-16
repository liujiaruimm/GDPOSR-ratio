#!/usr/bin/env python3
"""
古画数据集质量筛选脚本
基于以下标准筛选高质量图片：
1. 分辨率：宽高至少512像素
2. 文件大小：至少100KB（排除内容过于简单的图片）
3. 清晰度：拉普拉斯方差（检测模糊程度）
4. 内容复杂度：边缘密度和图像方差
"""

import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import shutil
import json

def calculate_laplacian_variance(image):
    """计算拉普拉斯方差，评估图像清晰度"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var

def calculate_edge_density(image):
    """计算边缘密度，评估内容复杂度"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
    return edge_density

def calculate_image_variance(image):
    """计算图像方差，评估内容丰富度"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.var(gray)

def evaluate_image_quality(image_path):
    """
    综合评估图像质量
    返回: (is_good, metrics_dict)
    """
    # 检查文件大小（KB）
    file_size_kb = os.path.getsize(image_path) / 1024
    
    # 读取图像
    image = cv2.imread(str(image_path))
    if image is None:
        return False, {"error": "Cannot read image"}
    
    height, width = image.shape[:2]
    
    # 计算各项指标
    laplacian_var = calculate_laplacian_variance(image)
    edge_density = calculate_edge_density(image)
    image_var = calculate_image_variance(image)
    
    metrics = {
        "width": width,
        "height": height,
        "file_size_kb": file_size_kb,
        "laplacian_variance": laplacian_var,
        "edge_density": edge_density,
        "image_variance": image_var,
    }
    
    # 质量判定标准
    is_good = True
    reasons = []
    
    # 1. 分辨率检查
    if width < 512 or height < 512:
        is_good = False
        reasons.append(f"分辨率过低 ({width}x{height})")
    
    # 2. 文件大小检查（排除内容过简单的）
    if file_size_kb < 100:
        is_good = False
        reasons.append(f"文件过小 ({file_size_kb:.1f}KB)")
    
    # 3. 清晰度检查（拉普拉斯方差）
    if laplacian_var < 50:
        is_good = False
        reasons.append(f"图像模糊 (清晰度={laplacian_var:.1f})")
    
    # 4. 内容复杂度检查
    if edge_density < 0.02:
        is_good = False
        reasons.append(f"内容过于简单 (边缘密度={edge_density:.4f})")
    
    # 5. 图像方差检查（排除对比度过低的图片）
    if image_var < 200:
        is_good = False
        reasons.append(f"对比度过低 (方差={image_var:.1f})")
    
    metrics["is_good"] = is_good
    metrics["reasons"] = reasons
    
    return is_good, metrics

def filter_dataset(source_dir, output_dir, report_path):
    """
    筛选数据集
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 获取所有图片
    image_files = sorted(source_path.glob("*.png"))
    print(f"找到 {len(image_files)} 张图片")
    
    good_images = []
    bad_images = []
    all_metrics = {}
    
    # 评估每张图片
    for img_path in tqdm(image_files, desc="评估图片质量"):
        is_good, metrics = evaluate_image_quality(img_path)
        all_metrics[img_path.name] = metrics
        
        if is_good:
            good_images.append(img_path)
        else:
            bad_images.append((img_path, metrics["reasons"]))
    
    print(f"\n筛选结果:")
    print(f"  高质量图片: {len(good_images)}")
    print(f"  低质量图片: {len(bad_images)}")
    print(f"  保留比例: {len(good_images)/len(image_files)*100:.1f}%")
    
    # 复制高质量图片
    print(f"\n正在复制高质量图片到 {output_dir}...")
    for img_path in tqdm(good_images, desc="复制图片"):
        shutil.copy2(img_path, output_path / img_path.name)
    
    # 生成详细报告
    report = {
        "total_images": len(image_files),
        "good_images": len(good_images),
        "bad_images": len(bad_images),
        "retention_rate": len(good_images) / len(image_files),
        "bad_image_examples": [
            {
                "filename": str(path.name),
                "reasons": reasons
            }
            for path, reasons in bad_images[:50]  # 只保存前50个示例
        ],
        "quality_statistics": {
            "laplacian_variance": {
                "min": min(m["laplacian_variance"] for m in all_metrics.values() if "laplacian_variance" in m),
                "max": max(m["laplacian_variance"] for m in all_metrics.values() if "laplacian_variance" in m),
                "mean": np.mean([m["laplacian_variance"] for m in all_metrics.values() if "laplacian_variance" in m]),
            },
            "edge_density": {
                "min": min(m["edge_density"] for m in all_metrics.values() if "edge_density" in m),
                "max": max(m["edge_density"] for m in all_metrics.values() if "edge_density" in m),
                "mean": np.mean([m["edge_density"] for m in all_metrics.values() if "edge_density" in m]),
            },
            "file_size_kb": {
                "min": min(m["file_size_kb"] for m in all_metrics.values() if "file_size_kb" in m),
                "max": max(m["file_size_kb"] for m in all_metrics.values() if "file_size_kb" in m),
                "mean": np.mean([m["file_size_kb"] for m in all_metrics.values() if "file_size_kb" in m]),
            }
        }
    }
    
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n详细报告已保存到: {report_path}")
    
    # 打印一些被过滤图片的示例
    print(f"\n被过滤图片示例（前10个）:")
    for i, (path, reasons) in enumerate(bad_images[:10], 1):
        print(f"  {i}. {path.name}: {', '.join(reasons)}")
    
    return len(good_images), len(bad_images)

if __name__ == "__main__":
    # 配置路径
    source_dir = "/root/ljr/GDPO-original/ancient_painting_train_filtered/gt"
    output_dir = "/root/ljr/GDPO-original/ancient_painting_train_high_quality/gt"
    report_path = "/root/ljr/GDPO-original/quality_filter_report.json"
    
    print("=" * 60)
    print("古画数据集质量筛选")
    print("=" * 60)
    print(f"\n源目录: {source_dir}")
    print(f"输出目录: {output_dir}")
    print(f"\n筛选标准:")
    print("  - 分辨率: >= 512x512")
    print("  - 文件大小: >= 100KB")
    print("  - 清晰度(拉普拉斯方差): >= 50")
    print("  - 边缘密度: >= 0.02")
    print("  - 图像方差: >= 200")
    print("=" * 60)
    print()
    
    good_count, bad_count = filter_dataset(source_dir, output_dir, report_path)
    
    print("\n" + "=" * 60)
    print("筛选完成!")
    print(f"高质量图片已保存到: {output_dir}")
    print("=" * 60)
