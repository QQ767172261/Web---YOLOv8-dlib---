智慧交通巡检-基于YOLOv8与dlib的驾驶员疲劳检测系统
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/82254923ea6c4a24a06f6ab6b676e2cb.png)

基于计算机视觉和深度学习技术的智能监测系统，能够实时检测驾驶员的疲劳状态，通过分析眼睛、嘴部等面部特征，及时发出疲劳预警，有效预防疲劳驾驶带来的安全隐患![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a4243d137d8d466597e7a290c34998c4.png)


 核心特性

- 实时检测：支持摄像头实时监测和视频文件分析
- 多维度分析：眼睛闭合、打哈欠、点头、眨眼频率等多指标综合评估
- 行为识别（精度非常低，暂无解决办法）：检测抽烟、打电话、喝水等危险驾驶行为
- 数据可视化：实时显示疲劳指标和历史趋势分析
- 报告生成：支持导出PDF和Excel格式的检测报告
- 参数可调：灵活的检测参数配置，适应不同场景

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/38a146a0b15648488727d820a4753e5d.png)

主要功能：

- 摄像头检测：使用电脑摄像头进行实时监测
- 视频上传：上传预录制的视频文件进行分析
- 实时指标显示：
- EAR（眼睛纵横比）：评估眼睛睁闭程度
- MAR（嘴部纵横比）：检测打哈欠
- PERCLOS：眼睛闭合时间百分比
- 眨眼频率：每分钟眨眼次数
- 疲劳等级评估：
- 清醒（0-30分）
- 轻度疲劳（30-60分）
- 重度疲劳（60-100分）
- 行为检测：识别抽烟、打电话、喝水等危险行为
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cba958f83ae445d385d1efaf885c81b3.png)

软件环境：
①Pycharm + Anaconda （或 VSCode + Anaconda）
②Python 3.9, OpenCV, PyQt5, ultralytics, torch1.9等
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0b066f88a09e4e2cbd8964a29d72215a.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/01acc6d4f4a04733944965375ea70af9.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ad564a873cae4bbaa311d65ebf92448c.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c6ef8a4481794a438c4589a93dae807f.png)
这是一套基于 **YOLOv8**（行为检测）和 **Dlib**（面部关键点检测）的驾驶员疲劳检测系统。从你的截图来看，这是一个 **Flask Web 应用**，具备实时视频流分析、多维度疲劳指标计算（EAR、MAR、PERCLOS）以及数据持久化功能。

以下是构建该系统的详细核心代码，涵盖了从后端算法到前端可视化的完整流程。

### 1. 项目环境配置

首先，你需要安装核心依赖库。`requirements.txt` 如下：

```text
flask==2.3.3
ultralytics==8.0.146
dlib==19.24.2
opencv-python==4.8.0.74
numpy==1.24.3
pandas==2.0.3
scipy==1.11.1
matplotlib==3.7.2
SQLAlchemy==2.0.20
```

### 2. 核心算法模块 (`fatigue_detector.py`)

这个模块负责计算疲劳指标（EAR、MAR、PERCLOS）并判断疲劳状态。

```python
import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist

# 面部关键点索引 (dlib 68点模型)
FACIAL_LANDMARKS_68_IDXS = {
    "mouth": (48, 68),
    "right_eye": (36, 42),
    "left_eye": (42, 48),
    "nose": (27, 35),
}

def eye_aspect_ratio(eye):
    # 计算垂直距离
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    # 计算水平距离
    C = dist.euclidean(eye[0], eye[3])
    # EAR公式
    ear = (A + B) / (2.0 * C)
    return ear

def mouth_aspect_ratio(mouth):
    # 计算嘴部纵横比
    A = dist.euclidean(mouth[13], mouth[19]) 
    B = dist.euclidean(mouth[14], mouth[18]) 
    C = dist.euclidean(mouth[15], mouth[17]) 
    D = dist.euclidean(mouth[12], mouth[16])
    mar = (A + B + C) / (3.0 * D)
    return mar

class FatigueDetector:
    def __init__(self, ear_threshold=0.21, mar_threshold=0.60, consecutive_frames=3):
        self.EAR_THRESHOLD = ear_threshold
        self.MAR_THRESHOLD = mar_threshold
        self.CONSECUTIVE_FRAMES = consecutive_frames
        
        self.eye_counter = 0
        self.mouth_counter = 0
        self.total_blinks = 0
        self.fatigue_score = 0
        
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = self.detector(gray, 0)
        
        status = "Awake"
        color = (0, 255, 0) # Green
        
        for rect in rects:
            shape = self.predictor(gray, rect)
            shape = self.shape_to_np(shape)
            
            # 提取眼睛和嘴巴区域
            (lStart, lEnd) = FACIAL_LANDMARKS_68_IDXS["left_eye"]
            (rStart, rEnd) = FACIAL_LANDMARKS_68_IDXS["right_eye"]
            (mStart, mEnd) = FACIAL_LANDMARKS_68_IDXS["mouth"]
            
            leftEye = shape[lStart:lEnd]
            rightEye = shape[rStart:rEnd]
            mouth = shape[mStart:mEnd]
            
            leftEAR = eye_aspect_ratio(leftEye)
            rightEAR = eye_aspect_ratio(rightEye)
            ear = (leftEAR + rightEAR) / 2.0
            mar = mouth_aspect_ratio(mouth)
            
            # 绘制轮廓
            leftEyeHull = cv2.convexHull(leftEye)
            rightEyeHull = cv2.convexHull(rightEye)
            mouthHull = cv2.convexHull(mouth)
            cv2.drawContours(frame, [leftEyeHull], -1, color, 1)
            cv2.drawContours(frame, [rightEyeHull], -1, color, 1)
            cv2.drawContours(frame, [mouthHull], -1, color, 1)
            
            # --- 疲劳逻辑判断 ---
            
            # 1. 闭眼检测 (EAR)
            if ear < self.EAR_THRESHOLD:
                self.eye_counter += 1
            else:
                if self.eye_counter >= self.CONSECUTIVE_FRAMES:
                    self.total_blinks += 1
                self.eye_counter = 0
                
            # 2. 打哈欠检测 (MAR)
            if mar > self.MAR_THRESHOLD:
                self.mouth_counter += 1
            else:
                self.mouth_counter = 0
                
            # 3. 综合评分逻辑
            if self.eye_counter >= self.CONSECUTIVE_FRAMES or self.mouth_counter >= self.CONSECUTIVE_FRAMES:
                status = "Fatigue"
                color = (0, 0, 255) # Red
                self.fatigue_score += 5 # 简单累加分数
            else:
                self.fatigue_score = max(0, self.fatigue_score - 1) # 恢复
                
        return frame, status, ear, mar, self.fatigue_score

    def shape_to_np(self, shape, dtype="int"):
        coords = np.zeros((68, 2), dtype=dtype)
        for i in range(0, 68):
            coords[i] = (shape.part(i).x, shape.part(i).y)
        return coords
```

### 3. 视频处理与行为检测 (`video_processor.py`)

该模块负责调用 YOLOv8 进行行为识别（抽烟、打电话），并整合疲劳检测。

```python
import cv2
from ultralytics import YOLO
from fatigue_detector import FatigueDetector

# 加载YOLOv8模型 (需自行训练或下载预训练权重)
# 假设类别: 0:phone, 1:smoke, 2:drink
yolo_model = YOLO('yolov8n.pt') 
fatigue_detector = FatigueDetector()

def process_video(source):
    cap = cv2.VideoCapture(source)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # 1. YOLOv8 行为检测
        results = yolo_model(frame, verbose=False)
        annotated_frame = results[0].plot() # 绘制检测框
        
        # 解析YOLO结果 (示例)
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = box.conf[0]
            # 这里可以添加逻辑：如果检测到phone，增加疲劳分
            
        # 2. Dlib 疲劳检测
        annotated_frame, status, ear, mar, score = fatigue_detector.detect(annotated_frame)
        
        # 3. 绘制UI信息 (模拟截图中的浮窗)
        cv2.putText(annotated_frame, f"Status: {status}", (30, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(annotated_frame, f"Score: {score}", (30, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    
        yield annotated_frame
        
    cap.release()
```

### 4. Web 后端主程序 (`app.py`)

这是整个系统的核心，处理路由、视频流生成、数据库交互和参数设置。

```python
from flask import Flask, render_template, Response, request, jsonify, redirect, url_for
import cv2
from video_processor import process_video
import threading

app = Flask(__name__)

# 全局配置 (对应设置页面)
config = {
    "ear_threshold": 0.21,
    "mar_threshold": 0.60,
    "conf_threshold": 0.50
}

current_source = 0 # 默认摄像头
is_detecting = False

def gen_frames():
    """视频流生成器"""
    global is_detecting, current_source
    if not is_detecting:
        # 返回一张静态的 "等待开始" 图片
        img = cv2.imread("static/waiting.png") 
        ret, buffer = cv2.imencode('.jpg', img)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        return

    for frame in process_video(current_source):
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# --- 路由 ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/control', methods=['POST'])
def control():
    global is_detecting, current_source
    action = request.json.get('action')
    if action == 'start':
        is_detecting = True
        source_type = request.json.get('source_type')
        if source_type == 'camera':
            current_source = 0
        else:
            current_source = request.json.get('video_path')
    elif action == 'stop':
        is_detecting = False
    return jsonify({"status": "success"})

@app.route('/history')
def history():
    # 这里应从数据库读取历史记录
    records = [
        {"id": "3a5b...", "type": "视频文件", "time": "2025/12/05 23:26", "score": 46.8, "alert": 140},
        {"id": "96a7...", "type": "摄像头", "time": "2025/12/05 11:03", "score": 30.35, "alert": 12},
    ]
    return render_template('history.html', records=records)

@app.route('/analysis')
def analysis():
    # 模拟图表数据
    chart_data = {
        "labels": ["11-29", "12-01", "12-03", "12-05"],
        "scores": [20, 45, 30, 46.8]
    }
    return render_template('analysis.html', data=chart_data)

@app.route('/settings', methods=['GET', 'POST'])
def settings():
    global config
    if request.method == 'POST':
        config['ear_threshold'] = float(request.form.get('ear_threshold'))
        config['mar_threshold'] = float(request.form.get('mar_threshold'))
        # 更新疲劳检测器的参数
        # fatigue_detector.update_config(config) 
        return redirect(url_for('settings'))
    return render_template('settings.html', config=config)

if __name__ == '__main__':
    app.run(debug=True, threaded=True)
```

### 5. 前端界面实现 (Jinja2 模板示例)

`templates/index.html` (对应检测主界面)

```html
<!DOCTYPE html>
<html lang="zh">
<head>
    <meta charset="UTF-8">
    <title>驾驶员疲劳检测系统</title>
    <link href="https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css" rel="stylesheet">
    <script src="https://cdn.jsdelivr.net/npm/axios/dist/axios.min.js"></script>
</head>
<body class="bg-gray-100 font-sans">
    <div class="flex h-screen">
        <!-- 左侧控制栏 -->
        <div class="w-1/4 bg-white p-6 shadow-lg flex flex-col justify-between">
            <div>
                <h1 class="text-2xl font-bold text-blue-600 mb-6">🚗 驾驶员疲劳检测</h1>
                
                <div class="mb-6">
                    <label class="block text-gray-700 font-bold mb-2">输入源类型</label>
                    <div class="flex gap-4">
                        <label class="inline-flex items-center"><input type="radio" name="source" value="video" checked class="form-radio"> 视频文件</label>
                        <label class="inline-flex items-center"><input type="radio" name="source" value="camera" class="form-radio"> 实时摄像头</label>
                    </div>
                </div>

                <button onclick="startDetection()" class="w-full bg-blue-500 hover:bg-blue-700 text-white font-bold py-2 px-4 rounded mb-2">
                    ▶ 开始检测
                </button>
                <button onclick="stopDetection()" class="w-full bg-red-500 hover:bg-red-700 text-white font-bold py-2 px-4 rounded">
                    ■ 停止检测
                </button>
            </div>

            <!-- 状态卡片 -->
            <div id="status-card" class="bg-orange-500 text-white p-4 rounded-lg text-center">
                <h3 class="text-lg">轻度疲劳</h3>
                <p class="text-4xl font-bold mt-2">30</p>
            </div>
        </div>

        <!-- 右侧视频流 -->
        <div class="w-3/4 p-6 flex flex-col">
            <div class="flex-1 bg-black rounded-lg overflow-hidden relative flex items-center justify-center">
                <img src="{{ url_for('video_feed') }}" class="h-full w-auto" alt="Video Stream">
                <!-- 浮窗警告示例 -->
                <div class="absolute top-4 left-1/2 transform -translate-x-1/2 bg-white px-4 py-2 rounded shadow-lg border-l-4 border-red-500 hidden" id="alert-box">
                    ⚠️ <span class="font-bold text-red-600">检测到疲劳！请注意休息！</span>
                </div>
            </div>
            
            <div class="mt-6 grid grid-cols-3 gap-4">
                <div class="bg-white p-4 rounded shadow text-center">
                    <p class="text-gray-500">EAR (眼睛)</p>
                    <p class="text-xl font-mono">0.295</p>
                </div>
                <div class="bg-white p-4 rounded shadow text-center">
                    <p class="text-gray-500">PERCLOS</p>
                    <p class="text-xl font-mono">0.0%</p>
                </div>
            </div>
        </div>
    </div>

    <script>
        function startDetection() {
            const source = document.querySelector('input[name="source"]:checked').value;
            axios.post('/control', {action: 'start', source_type: source})
                 .then(() => location.reload());
        }
        function stopDetection() {
            axios.post('/control', {action: 'stop'})
                 .then(() => location.reload());
        }
    </script>
</body>
</html>
```

### 6. 运行指南

1.  **准备模型文件**：下载 `shape_predictor_68_face_landmarks.dat` 并放在项目根目录。
2.  **准备视频**：准备一个名为 `test.mp4` 的驾驶视频放在根目录。
3.  **启动服务**：
    ```bash
    python app.py
    ```
4.  **访问系统**：打开浏览器访问 `http://127.0.0.1:5000`。

核心逻辑：Web化界面、实时流处理、疲劳算法计算以及前后端交互。
