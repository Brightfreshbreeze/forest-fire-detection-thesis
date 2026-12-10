import shutil, random, os
from pathlib import Path

ROOT   = Path(r"C:\Users\86188\Desktop\任务\毕业论文\data")
OUTPUT = Path(r"C:\Users\86188\Desktop\任务\毕业论文\dataset")
for split in ['train', 'val', 'test']:
    (OUTPUT / split / 'images').mkdir(parents=True, exist_ok=True)
    (OUTPUT / split / 'labels').mkdir(parents=True, exist_ok=True)

imgs = []
for split_dir in ['train', 'validation']:
    for cls_name, cls_id in [('Fire', 1), ('No Fire', 0)]:
        folder = ROOT / split_dir / cls_name
        if folder.exists():
            for ext in ('*.jpg', '*.png', '*.jpeg'):
                imgs.extend([(f, cls_id) for f in folder.glob(ext)])

random.shuffle(imgs)
n = len(imgs)
train = imgs[:int(n*0.8)]
val   = imgs[int(n*0.8):int(n*0.9)]
test  = imgs[int(n*0.9):]

def copy_and_label(file_list, split_name):
    for img_path, cls_id in file_list:
        dst_img = OUTPUT / split_name / 'images' / img_path.name
        dst_lbl = OUTPUT / split_name / 'labels' / (img_path.stem + '.txt')
        shutil.copy(img_path, dst_img)
        dst_lbl.write_text(f'{cls_id} 0.5 0.5 1.0 1.0\n')

copy_and_label(train, 'train')
copy_and_label(val,   'val')
copy_and_label(test,  'test')

(OUTPUT / 'data.yaml').write_text("""
path: C:/Users/86188/Desktop/任务/毕业论文/dataset
train: train/images
val: val/images
test: test/images
nc: 2
names: ['NoFire', 'Fire']
""")
print(' YOLO 数据集已生成，目录：', OUTPUT)