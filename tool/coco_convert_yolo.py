import os
import shutil
import random
import json
from tqdm import tqdm

# COCO数据集路径
default_coco_data_path = r'D:\EageDownload\coco2017'
default_yolo_data_path = r'/COCO2017_YOLO'

# 类别映射 - COCO数据集有80个类别
coco_classes = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
    'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

class_mapping = {cls: i for i, cls in enumerate(coco_classes)}

# 创建目录函数
def create_directory(directory):
    os.makedirs(directory, exist_ok=True)

# COCO到YOLO格式转换函数
def convert_coco_to_yolo(coco_json_path, images_dir, yolo_images_dir, yolo_labels_dir, dataset_type='train'):
    # 加载COCO JSON文件
    with open(coco_json_path, 'r', encoding='utf-8') as f:
        coco_data = json.load(f)
    
    # 创建图像ID到文件名的映射
    img_id_to_file = {img['id']: img['file_name'] for img in coco_data['images']}
    
    # 创建图像ID到标注的映射
    img_id_to_annotations = {}
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        if img_id not in img_id_to_annotations:
            img_id_to_annotations[img_id] = []
        img_id_to_annotations[img_id].append(ann)
    
    # 处理每个图像
    print(f"开始将COCO {dataset_type} 数据集转换为YOLO格式...")
    total_images = len(coco_data['images'])
    
    for img_info in tqdm(coco_data['images'], total=total_images, desc=f"处理{dataset_type}集"):
        img_id = img_info['id']
        img_file_name = img_info['file_name']
        img_width = img_info['width']
        img_height = img_info['height']
        
        # 源图像路径
        src_img_path = os.path.join(images_dir, img_file_name)
        
        # 目标图像路径
        dst_img_path = os.path.join(yolo_images_dir, img_file_name)
        
        # 目标标签路径
        label_file_name = os.path.splitext(img_file_name)[0] + '.txt'
        dst_label_path = os.path.join(yolo_labels_dir, label_file_name)
        
        # 复制图像文件
        if os.path.exists(src_img_path):
            shutil.copy(src_img_path, dst_img_path)
        else:
            print(f"警告: 找不到图像文件 {src_img_path}")
            continue
        
        # 处理标注
        with open(dst_label_path, 'w', encoding='utf-8') as f:
            if img_id in img_id_to_annotations:
                for ann in img_id_to_annotations[img_id]:
                    category_id = ann['category_id'] - 1  # COCO类别ID从1开始，YOLO从0开始
                    
                    # 确保类别ID有效
                    if category_id < 0 or category_id >= len(coco_classes):
                        continue
                    
                    # 获取边界框信息
                    bbox = ann['bbox']  # [x, y, width, height]
                    x = bbox[0]
                    y = bbox[1]
                    width = bbox[2]
                    height = bbox[3]
                    
                    # 转换为YOLO格式 (归一化的中心点坐标和宽高)
                    x_center = (x + width / 2) / img_width
                    y_center = (y + height / 2) / img_height
                    width_norm = width / img_width
                    height_norm = height / img_height
                    
                    # 写入标签文件
                    f.write(f"{category_id} {x_center} {y_center} {width_norm} {height_norm}\n")
    
    print(f"COCO {dataset_type} 数据集到YOLO格式转换完成！")

# 生成文件列表
def generate_file_list(images_dir, output_file, base_path):
    image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for img_file in image_files:
            img_path = os.path.join(images_dir, img_file)
            relative_path = os.path.relpath(img_path, base_path)
            # 在路径前添加数据集目录名
            dataset_dir = os.path.basename(base_path)
            f.write(f"{dataset_dir}/{relative_path}\n")

# 主函数
def main(coco_data_path=default_coco_data_path, yolo_data_path=default_yolo_data_path):
    # 创建YOLO格式数据集主目录
    create_directory(yolo_data_path)
    
    # 为训练集、验证集和测试集创建目录结构
    for dataset_type in ['train', 'val', 'test']:
        images_dir = os.path.join(yolo_data_path, dataset_type, 'images')
        labels_dir = os.path.join(yolo_data_path, dataset_type, 'labels')
        create_directory(images_dir)
        create_directory(labels_dir)
    
    # 转换训练集
    train_coco_json = os.path.join(coco_data_path, 'annotations', 'instances_train2017.json')
    train_images_dir = os.path.join(coco_data_path, 'train2017')
    yolo_train_images_dir = os.path.join(yolo_data_path, 'train', 'images')
    yolo_train_labels_dir = os.path.join(yolo_data_path, 'train', 'labels')
    
    if os.path.exists(train_coco_json) and os.path.exists(train_images_dir):
        convert_coco_to_yolo(train_coco_json, train_images_dir, yolo_train_images_dir, yolo_train_labels_dir, 'train')
    else:
        print(f"警告: 训练集文件不存在，请检查路径: {train_coco_json} 或 {train_images_dir}")
    
    # 转换验证集
    val_coco_json = os.path.join(coco_data_path, 'annotations', 'instances_val2017.json')
    val_images_dir = os.path.join(coco_data_path, 'val2017')
    yolo_val_images_dir = os.path.join(yolo_data_path, 'val', 'images')
    yolo_val_labels_dir = os.path.join(yolo_data_path, 'val', 'labels')
    
    if os.path.exists(val_coco_json) and os.path.exists(val_images_dir):
        convert_coco_to_yolo(val_coco_json, val_images_dir, yolo_val_images_dir, yolo_val_labels_dir, 'val')
    else:
        print(f"警告: 验证集文件不存在，请检查路径: {val_coco_json} 或 {val_images_dir}")
    
    # 注意：COCO数据集没有官方的测试集标注
    # 这里我们可以选择从验证集中划分一部分作为测试集
    # 或者如果用户有自己的测试集标注，可以取消下面的注释并修改路径
    
    # 划分测试集 (从验证集中随机选择10%作为测试集)
    print("从验证集中划分测试集...")
    
    # 获取所有验证集图像文件
    val_images = [f for f in os.listdir(yolo_val_images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(val_images)
    
    # 计算测试集大小 (10%)
    test_ratio = 0.1
    test_count = int(len(val_images) * test_ratio)
    test_images = val_images[:test_count]
    
    # 移动测试集文件
    yolo_test_images_dir = os.path.join(yolo_data_path, 'test', 'images')
    yolo_test_labels_dir = os.path.join(yolo_data_path, 'test', 'labels')
    
    for img_file in tqdm(test_images, desc="移动测试集文件"):
        # 移动图像
        src_img = os.path.join(yolo_val_images_dir, img_file)
        dst_img = os.path.join(yolo_test_images_dir, img_file)
        if os.path.exists(src_img):
            shutil.move(src_img, dst_img)
        
        # 移动标签
        label_file = os.path.splitext(img_file)[0] + '.txt'
        src_label = os.path.join(yolo_val_labels_dir, label_file)
        dst_label = os.path.join(yolo_test_labels_dir, label_file)
        if os.path.exists(src_label):
            shutil.move(src_label, dst_label)
    
    # 生成文件列表
    print("生成数据集文件列表...")
    generate_file_list(yolo_train_images_dir, os.path.join(yolo_data_path, 'train.txt'), yolo_data_path)
    generate_file_list(yolo_val_images_dir, os.path.join(yolo_data_path, 'val.txt'), yolo_data_path)
    generate_file_list(yolo_test_images_dir, os.path.join(yolo_data_path, 'test.txt'), yolo_data_path)
    
    # 创建COCO数据集的YAML配置文件
    create_coco_yaml_config(yolo_data_path)
    
    print("COCO数据集转换为YOLO格式完成！")

# 创建COCO数据集的YAML配置文件
def create_coco_yaml_config(yolo_data_path):
    yaml_path = os.path.join(os.path.dirname(yolo_data_path), 'data', 'coco.yaml')
    
    # 确保data目录存在
    create_directory(os.path.dirname(yaml_path))
    
    # 生成类别名称字符串
    classes_str = '\n'.join([f'  {i}: {cls}' for i, cls in enumerate(coco_classes)])
    
    # YAML内容
    yaml_content = f"""# COCO 2017 dataset
train: {os.path.basename(yolo_data_path)}/train.txt
val: {os.path.basename(yolo_data_path)}/val.txt
test: {os.path.basename(yolo_data_path)}/test.txt

# Classes
nc: {len(coco_classes)}  # number of classes
names: [
{classes_str}
]"""
    
    # 写入YAML文件
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    
    print(f"COCO YAML配置文件已创建: {yaml_path}")

if __name__ == '__main__':
    # 可以在这里修改路径
    # coco_data_path = r'你的COCO数据集路径'
    # yolo_data_path = r'你想要保存YOLO格式数据集的路径'
    # main(coco_data_path, yolo_data_path)
    main()