# AI Employee Monitoring System 🧠👨‍💻

نظام رؤية حاسوبية لمراقبة الموظفين في الوقت الحقيقي باستخدام Python + YOLOv8 + OpenCV بدون التعرف على الوجه.

## المميزات
- تتبع الأشخاص والهواتف باستخدام YOLO + ByteTrack
- ربط كل شخص بمنطقة المكتب Desk Zone
- تصنيف الحالة: WORKING / ABSENT / PHONE_USAGE
- لوحة HUD مباشرة للإحصائيات
- أداة تفاعلية لتحديد مناطق المكاتب

## التثبيت
```bash
git clone https://github.com/YOUR_USERNAME/ai-employee-monitor.git
cd ai-employee-monitor
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt