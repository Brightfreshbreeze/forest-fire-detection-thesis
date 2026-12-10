from flask import Flask, request, render_template_string
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import base64

app = Flask(__name__)
# 加载模型（你之前用的是 torchscript，现在建议换最终模型）
model = YOLO(r'C:\fire_ds\runs\detect\sparse-distill\weights\best.pt')

HTML = '''
<!doctype html>
<title>森林火灾检测</title>
<h2>上传图片，点击检测</h2>
<form method="post" enctype="multipart/form-data">
  <input type="file" name="file" accept="image/*" required>
  <input type="submit" value="检测">
</form>
{% if img_orig and img_result %}
  <h3>原图</h3>
  <img src="data:image/jpeg;base64,{{ img_orig }}" width="600">
  <h3>检测结果</h3>
  <img src="data:image/jpeg;base64,{{ img_result }}" width="600">
  <p>推理耗时: {{ inference_time }} ms</p>
{% endif %}
'''


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files['file']
        img = Image.open(file.stream).convert("RGB")

        # 记录推理时间
        import time
        t0 = time.time()
        results = model(img, imgsz=640)
        inference_time = int((time.time() - t0) * 1000)  # ms

        # 原图
        orig = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        _, buf_orig = cv2.imencode('.jpg', orig)
        img_orig = base64.b64encode(buf_orig).decode()

        # 检测结果
        annotated = results[0].plot()
        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        _, buf_result = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        img_result = base64.b64encode(buf_result).decode()

        return render_template_string(HTML, img_orig=img_orig, img_result=img_result,
                                      inference_time=inference_time)
    return render_template_string(HTML)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)