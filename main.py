from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
from fastapi.responses import FileResponse

app = FastAPI()

@app.get("/")
async def home():
    return FileResponse("index.html")

# เปิดทางให้หน้าเว็บในเครื่อง (Frontend) สามารถส่งข้อมูลข้ามมาหา Python ได้ (ป้องกันการโดนบล็อก CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    try:
        # 1. แปลงไฟล์รูปภาพที่ได้มาจากหน้าเว็บ ให้กลายเป็นอาร์เรย์ของรูปภาพที่ OpenCV เข้าใจ
        file_bytes = await file.read()
        nparr = np.frombuffer(file_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return {"status": "error", "message": "ไฟล์ภาพไม่ถูกต้องหรือชำรุด"}

        # 2. แปลงระบบสีของภาพจาก BGR (ที่กล้องถ่ายมา) ให้เป็นระบบ HSV เพื่อให้ตรวจจับสีเขียวได้แม่นยำ
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # 3. กำหนดช่วงของสีเขียวที่เราต้องการจับ (ในระบบ HSV)
        # เฉดสีเขียว (Hue) จะอยู่ช่วงประมาณ 35 ถึง 85
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])

        # 4. สร้างแผ่นกรอง (Mask) เอาเฉพาะส่วนที่เป็นสีเขียว ส่วนที่ไม่ใช่สีเขียวจะกลายเป็นสีดำ
        mask = cv2.inRange(hsv, lower_green, upper_green)

        # 5. ดึงค่าพิกเซลที่เป็นสีเขียวทั้งหมดออกมาคำนวณ
        green_pixels = hsv[mask > 0]

        if len(green_pixels) == 0:
            return {"status": "error", "message": "ไม่พบส่วนที่เป็นสีเขียวในรูปภาพนี้เลย"}

        # 6. หาค่าเฉลี่ยของ Saturation (ความอิ่มตัว/ความสดของสีเขียว) ยิ่งเขียวสด ค่ายิ่งมาก (เต็ม 255)
        avg_saturation = float(np.mean(green_pixels[:, 1]))

        # 7. เข้าสูตรคำนวณวิตามินเค (สมการนี้เป็นตัวอย่างการคำนวณเชิงสัดส่วน)
        # สมมติว่า ผักเคลที่เขียวสุดๆ (ค่า 255) มีวิตามินเคสูงสุดประมาณ 0.8 mg ต่อ 100g 
        vitamin_k = (avg_saturation / 255) * 0.8

        return {
            "status": "success",
            "green_score": round(avg_saturation, 2), # คะแนนความเขียว
            "vitamin_k": round(vitamin_k, 4)         # ค่าวิตามินเคที่คำนวณได้
        }
        
    except Exception as e:
        return {"status": "error", "message": str(e)}
