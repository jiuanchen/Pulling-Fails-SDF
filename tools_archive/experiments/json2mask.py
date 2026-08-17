import json
import numpy as np
import os
from pathlib import Path
from PIL import Image
import argparse
import labelme.utils

def mask_from_labelme(jpath: Path, labels: list[str]) -> np.ndarray:
    try:
        data = json.load(open(jpath, encoding='utf-8'))
        shapes = data.get("shapes", [])
        img_shape = (data.get('imageHeight'), data.get('imageWidth'))
        if not shapes:
            return None
        if labels and not {s["label"] for s in shapes}.intersection(labels):
            return None
        mask = np.zeros(img_shape, np.uint8)
        for s in shapes:
            if labels and s["label"] not in labels:
                continue
            m = labelme.utils.shape_to_mask(img_shape, s["points"], s.get("shape_type", "polygon"))
            mask[m] = 1
        return mask if mask.any() else None
    except Exception as e:
        print(f"处理 {jpath} 时出错: {e}")
        return None



def process_directory(input_dir: Path, output_dir: Path, labels: list[str]):
    if not output_dir.exists():
        output_dir.mkdir(parents=True)
    
    for json_file in input_dir.glob('*.json'):
        mask = mask_from_labelme(json_file, labels)
        if mask is not None:
            # 将掩码转换为0-255的灰度图像
            mask_img = (mask * 255).astype(np.uint8)
            # 创建PIL图像对象
            img = Image.fromarray(mask_img, mode='L')
            # 保存到输出文件夹，使用与JSON文件相同的文件名但扩展名为.png
            output_file = output_dir / json_file.with_suffix('.png').name
            img.save(output_file)
            print(f"已为 {json_file} 生成掩码并保存到 {output_file}")
        else:
            print(f"无法为 {json_file} 生成掩码")

def main():
    parser = argparse.ArgumentParser(description="将LabelMe JSON文件转换为PNG掩码图像。")
    parser.add_argument("--input_dir", type=str, default= './data/usvessel/slices/images', help="包含JSON文件的输入文件夹")
    parser.add_argument("--output_dir", type=str, default = './data/usvessel/slices/masks',help="保存PNG掩码图像的输出文件夹")
    parser.add_argument("--labels", type=str, nargs='+', default=["vessel"], help="要处理的标签列表")
    
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    labels = args.labels
    
    # 检查输入文件夹是否有效
    if not input_dir.is_dir():
        print(f"错误：输入文件夹 {input_dir} 不存在或不是文件夹。")
        return
    
    # 处理文件夹中的JSON文件
    process_directory(input_dir, output_dir, labels)

if __name__ == "__main__":
    main()