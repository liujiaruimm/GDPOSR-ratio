import os
import shutil
from PIL import Image
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm

def calculate_sharpness(image):
    """Calculate image sharpness using Laplacian variance - fast version"""
    gray = np.array(image.convert('L')).astype(np.float32)
    
    # Fast Laplacian using array operations
    laplacian = np.abs(
        4 * gray[1:-1, 1:-1] - 
        gray[:-2, 1:-1] - gray[2:, 1:-1] - 
        gray[1:-1, :-2] - gray[1:-1, 2:]
    )
    variance = np.var(laplacian)
    return variance

def calculate_brightness_std(image):
    """Calculate brightness standard deviation"""
    gray = np.array(image.convert('L'))
    return np.std(gray)

def calculate_color_richness(image):
    """Calculate color richness (number of unique colors)"""
    img_array = np.array(image)
    if len(img_array.shape) == 2:
        return 0
    
    pixels = img_array.reshape(-1, img_array.shape[-1])
    unique_colors = len(np.unique(pixels, axis=0))
    return unique_colors

def check_painting_content_ratio(image):
    """Estimate ratio of actual painting content vs border/blank space"""
    gray = np.array(image.convert('L'))
    h, w = gray.shape
    
    center_region = gray[h//4:3*h//4, w//4:3*w//4]
    edge_regions = [
        gray[0:h//8, :],
        gray[-h//8:, :],
        gray[:, 0:w//8],
        gray[:, -w//8:]
    ]
    
    center_std = np.std(center_region)
    edge_std = np.mean([np.std(region) for region in edge_regions])
    
    if edge_std < 10:
        content_ratio = 1.0
    else:
        content_ratio = center_std / (center_std + edge_std)
    
    return content_ratio

def analyze_image_quality(image_path):
    """Analyze image quality and return metrics"""
    try:
        img = Image.open(image_path)
        width, height = img.size
        
        metrics = {
            'path': str(image_path),
            'filename': os.path.basename(image_path),
            'width': width,
            'height': height,
            'resolution': width * height,
            'aspect_ratio': width / height if height > 0 else 0,
        }
        
        if width < 256 or height < 256:
            metrics['sharpness'] = 0
            metrics['brightness_std'] = 0
            metrics['color_richness'] = 0
            metrics['content_ratio'] = 0
        else:
            resize_factor = min(1.0, 512 / max(width, height))
            if resize_factor < 1.0:
                img_resized = img.resize(
                    (int(width * resize_factor), int(height * resize_factor)),
                    Image.LANCZOS
                )
            else:
                img_resized = img
            
            metrics['sharpness'] = calculate_sharpness(img_resized)
            metrics['brightness_std'] = calculate_brightness_std(img_resized)
            metrics['color_richness'] = calculate_color_richness(img_resized)
            metrics['content_ratio'] = check_painting_content_ratio(img_resized)
        
        return metrics
    
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

def filter_dataset(input_dir, output_dir, 
                   min_resolution=512*512,
                   min_dimension=512,
                   min_sharpness=50,
                   min_brightness_std=20,
                   min_content_ratio=0.6,
                   max_aspect_ratio=3.0):
    """
    Filter dataset based on quality criteria
    
    Args:
        input_dir: Input directory containing gt subfolder
        output_dir: Output directory for filtered dataset
        min_resolution: Minimum total pixels (width * height)
        min_dimension: Minimum width or height
        min_sharpness: Minimum sharpness score
        min_brightness_std: Minimum brightness variation
        min_content_ratio: Minimum ratio of painting content
        max_aspect_ratio: Maximum aspect ratio (to filter extreme panoramas)
    """
    
    input_gt_dir = Path(input_dir) / 'gt'
    output_gt_dir = Path(output_dir) / 'gt'
    rejected_dir = Path(output_dir) / 'rejected'
    
    output_gt_dir.mkdir(parents=True, exist_ok=True)
    rejected_dir.mkdir(parents=True, exist_ok=True)
    
    image_files = sorted(list(input_gt_dir.glob('*.png')) + list(input_gt_dir.glob('*.jpg')))
    
    print(f"Found {len(image_files)} images in {input_gt_dir}")
    
    # Check if there's a cached analysis
    cache_file = Path(output_dir) / 'analysis_cache.json'
    if cache_file.exists():
        print(f"\nLoading cached analysis from {cache_file}")
        with open(cache_file, 'r') as f:
            metrics_list = json.load(f)
        print(f"Loaded {len(metrics_list)} cached metrics")
    else:
        print("\nAnalyzing images...")
        metrics_list = []
        for idx, img_path in enumerate(tqdm(image_files)):
            metrics = analyze_image_quality(img_path)
            if metrics:
                metrics_list.append(metrics)
            
            # Save cache every 1000 images
            if (idx + 1) % 1000 == 0:
                with open(cache_file, 'w') as f:
                    json.dump(metrics_list, f)
        
        # Final cache save
        with open(cache_file, 'w') as f:
            json.dump(metrics_list, f)
        print(f"Analysis cached to {cache_file}")
    
    print(f"\nSuccessfully analyzed {len(metrics_list)} images")
    
    accepted = []
    rejected = []
    rejection_reasons = []
    
    for metrics in metrics_list:
        reasons = []
        
        if metrics['resolution'] < min_resolution:
            reasons.append(f"Low resolution: {metrics['resolution']} < {min_resolution}")
        
        if metrics['width'] < min_dimension or metrics['height'] < min_dimension:
            reasons.append(f"Small dimension: {metrics['width']}x{metrics['height']} < {min_dimension}")
        
        if metrics['sharpness'] < min_sharpness:
            reasons.append(f"Low sharpness: {metrics['sharpness']:.1f} < {min_sharpness}")
        
        if metrics['brightness_std'] < min_brightness_std:
            reasons.append(f"Low contrast: {metrics['brightness_std']:.1f} < {min_brightness_std}")
        
        if metrics['content_ratio'] < min_content_ratio:
            reasons.append(f"Low content ratio: {metrics['content_ratio']:.2f} < {min_content_ratio}")
        
        aspect_ratio = max(metrics['aspect_ratio'], 1/metrics['aspect_ratio'])
        if aspect_ratio > max_aspect_ratio:
            reasons.append(f"Extreme aspect ratio: {aspect_ratio:.2f} > {max_aspect_ratio}")
        
        if reasons:
            rejected.append(metrics)
            rejection_reasons.append(reasons)
        else:
            accepted.append(metrics)
    
    print(f"\n{'='*60}")
    print(f"Filtering Results:")
    print(f"{'='*60}")
    print(f"Total images analyzed: {len(metrics_list)}")
    print(f"Accepted: {len(accepted)} ({len(accepted)/len(metrics_list)*100:.1f}%)")
    print(f"Rejected: {len(rejected)} ({len(rejected)/len(metrics_list)*100:.1f}%)")
    
    print(f"\n{'='*60}")
    print(f"Rejection Reasons:")
    print(f"{'='*60}")
    reason_counts = {}
    for reasons in rejection_reasons:
        for reason in reasons:
            key = reason.split(':')[0]
            reason_counts[key] = reason_counts.get(key, 0) + 1
    
    for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
        print(f"  {reason}: {count}")
    
    print(f"\n{'='*60}")
    print(f"Copying accepted images...")
    print(f"{'='*60}")
    
    for idx, metrics in enumerate(tqdm(accepted)):
        src_path = Path(metrics['path'])
        ext = src_path.suffix
        dst_path = output_gt_dir / f"{idx:06d}{ext}"
        shutil.copy2(src_path, dst_path)
    
    print(f"\n{'='*60}")
    print(f"Saving rejected images (for review)...")
    print(f"{'='*60}")
    
    rejected_report = []
    for idx, (metrics, reasons) in enumerate(zip(rejected, rejection_reasons)):
        src_path = Path(metrics['path'])
        ext = src_path.suffix
        dst_path = rejected_dir / f"rejected_{idx:06d}_{src_path.stem}{ext}"
        shutil.copy2(src_path, dst_path)
        
        rejected_report.append({
            'original_name': metrics['filename'],
            'rejected_name': dst_path.name,
            'reasons': reasons,
            'metrics': metrics
        })
    
    stats = {
        'total_images': len(metrics_list),
        'accepted': len(accepted),
        'rejected': len(rejected),
        'acceptance_rate': len(accepted) / len(metrics_list),
        'filtering_criteria': {
            'min_resolution': min_resolution,
            'min_dimension': min_dimension,
            'min_sharpness': min_sharpness,
            'min_brightness_std': min_brightness_std,
            'min_content_ratio': min_content_ratio,
            'max_aspect_ratio': max_aspect_ratio
        },
        'rejection_reasons': reason_counts,
        'accepted_images': accepted,
        'rejected_images': rejected_report
    }
    
    stats_path = Path(output_dir) / 'filtering_report.json'
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print(f"Filtering complete!")
    print(f"{'='*60}")
    print(f"Accepted images saved to: {output_gt_dir}")
    print(f"Rejected images saved to: {rejected_dir}")
    print(f"Detailed report saved to: {stats_path}")
    
    return stats

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Filter ancient painting dataset by quality')
    parser.add_argument('--input_dir', type=str, default='ancient_painting_train',
                        help='Input directory containing gt subfolder')
    parser.add_argument('--output_dir', type=str, default='ancient_painting_train_filtered',
                        help='Output directory for filtered dataset')
    parser.add_argument('--min_resolution', type=int, default=512*512,
                        help='Minimum resolution (width * height)')
    parser.add_argument('--min_dimension', type=int, default=512,
                        help='Minimum width or height')
    parser.add_argument('--min_sharpness', type=float, default=50,
                        help='Minimum sharpness score')
    parser.add_argument('--min_brightness_std', type=float, default=20,
                        help='Minimum brightness standard deviation')
    parser.add_argument('--min_content_ratio', type=float, default=0.6,
                        help='Minimum painting content ratio (0-1)')
    parser.add_argument('--max_aspect_ratio', type=float, default=3.0,
                        help='Maximum aspect ratio')
    
    args = parser.parse_args()
    
    filter_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        min_resolution=args.min_resolution,
        min_dimension=args.min_dimension,
        min_sharpness=args.min_sharpness,
        min_brightness_std=args.min_brightness_std,
        min_content_ratio=args.min_content_ratio,
        max_aspect_ratio=args.max_aspect_ratio
    )
