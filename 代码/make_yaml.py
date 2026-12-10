import ultralytics
from pathlib import Path

# 让 ultralytics 自动释放默认 yaml
ultralytics.YOLO('yolov8s.pt')   # 会顺带释放 yolov8s.yaml

# 找到释放路径
src = Path(ultralytics.__file__).parent / 'cfg' / 'models' / 'v8' / 'yolov8s.yaml'
dst = Path(r'C:\fire_ds\yolov8s-cbam.yaml')

# 复制并插入 CBAM
txt = src.read_text()
# 在每层 Conv 后面插 CBAM
import re
txt = re.sub(
    r'(\[-1, 1, Conv, \[[^]]+\]\])',
    r'\1\n  - [-1, 1, CBAM, []]',
    txt
)
dst.write_text(txt)
print('✅ yolov8s-cbam.yaml 已生成：', dst)