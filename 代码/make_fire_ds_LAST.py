import shutil, random, os
from pathlib import Path

ROOT   = Path(r"C:\fire_ds")
OUTPUT = Path(r"C:\fire_ds\dataset")
for split in ['train', 'val', 'test']:
    (OUTPUT / split / 'images').mkdir(parents=True, exist_ok=True)
    (OUTPUT / split / 'labels').mkdir(parents=True, exist_ok=True)

imgs = []
for split_dir, folder_name in [('train', 'train'), ('val', 'val')]:
    for cls_name, cls_id in [('Fire', 1), ('NoFire', 0)]:
        folder = ROOT / split_dir / cls_name
        for ext in ('*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG'):
            for f in folder.glob(ext):
                imgs.append((f, cls_id))

random.shuffle(imgs)
n = len(imgs)
train = imgs[:int(n*0.8)]
val   = imgs[int(n*0.8):int(n*0.9)]
test  = imgs[int(n*0.9):]

def copy_and_label(file_list, split_name):
    for img_path, cls_id in file_list:
        dst_img = OUTPUT / split_name / 'images' / img_path.name
        dst_lbl = OUTPUT / split_name / 'labels' / (img_path.stem + '.txt')
        shutil.copy2(img_path, dst_img)
        dst_lbl.write_text(f'{cls_id} 0.5 0.5 1.0 1.0\n')

copy_and_label(train, 'train')
copy_and_label(val,   'val')
copy_and_label(test,  'test')

(OUTPUT / 'data.yaml').write_text("""
path: C:/fire_ds/dataset
train: train/images
val: val/images
test: test/images
nc: 2
names: ['NoFire', 'Fire']
""")
print('✅ 数据集生成完成，总量：', len(imgs))