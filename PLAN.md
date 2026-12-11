# แผนงาน bkk-traffic-index

เป้าหมาย: ดัชนีกิจกรรมจราจรกรุงเทพฯ จากภาพ CCTV (แบบ ONS busyness index) + error budget + dashboard
ประมาณ 5–7 สัปดาห์ (ทำคนเดียว ไม่เต็มเวลา)

| ระยะ | งาน | เวลา | ส่วนของโจทย์วิชา |
|---|---|---|---|
| 0 | ตั้ง repo + โหลดข้อมูล | 1–2 วัน | — |
| 1 | สำรวจข้อมูลภาพ | 2–3 วัน | DE (cleansing) |
| 2 | pipeline bronze → silver → gold | 3–5 วัน | DE |
| 3 | นับรถด้วย YOLO | 3–5 วัน | DE + DS |
| 4 | ติดป้ายมือ + error budget | 4–6 วัน | DS |
| 5 | ดัชนี + วิเคราะห์ | 4–6 วัน | DS + insight |
| 6 | scrape ≥3 แหล่ง (ทำคู่ขนาน) | 3–4 วัน | scraping |
| 7 | dashboard | 3–4 วัน | BI |
| 8 | README, วิดีโอ, deploy | 2–3 วัน | ส่งงาน / resume |

## ระยะ 1: สำรวจข้อมูล

- inventory: `camera_id, timestamp, path, bytes, width, height`
- ความครอบคลุม: ช่วงวันที่จริง (ฤดูฝนไหม), distribution ของช่วงห่างระหว่างภาพ, กล้องหายช่วงไหน
- ภาพเสีย: ซ้ำเป๊ะ (MD5), เกือบซ้ำ / กล้องค้าง (dHash), ภาพตัวแทนกล้องเสีย (เทียบ pixel กับตัวอย่าง), ภาพดำ/เทา/เปิดไม่ได้
- grid ภาพกลางวัน/กลางคืนต่อกล้อง
- พิกัดกล้อง (dataset หรือ scrape bmatraffic.com)
- output: รายงานคุณภาพข้อมูล 1 หน้า

## ระยะ 2: pipeline

- bronze = บัญชีภาพดิบ · silver = ธงคุณภาพ + กลางวัน/กลางคืน (มุมดวงอาทิตย์จาก `astral`) + detection รายกล่อง · gold = นับต่อภาพ → รายชั่วโมง → ดัชนี
- parquet + DuckDB · Prefect flow: ingest → quality → detect → aggregate → index (idempotent, incremental)
- data quality checks อัตโนมัติ

## ระยะ 3: YOLO

- YOLO11 / YOLOv8 (COCO): car, motorcycle, bus, truck, person, bicycle · เทียบรุ่น n/s/m กับป้ายมือ · จับเวลาจริง (CPU vs Colab GPU)
- ROI polygon ถนนต่อกล้อง (`config/`)
- ตัดรถจอดแบบ ONS: ภาพพื้นหลัง (median) + SSIM ของกล่องที่อยู่ที่เดิมหลายภาพ
- มอไซค์เล็ก → ลอง SAHI เฉพาะกล้องที่จำเป็น
- เก็บทุกกล่อง + confidence

## ระยะ 4: error budget

- สุ่มแบบแบ่งกลุ่ม ~400–800 ภาพ: แสง (กลางวัน/โพล้เพล้/กลางคืน) × ถนน (แห้ง/เปียก, คัดด้วย CLIP แล้วตรวจตา) × ความหนาแน่น × กล้อง
- ป้าย: นับจำนวนทุกภาพ + วาดกล่อง ~100 ภาพ
- ชุดจูน 60% / ชุดทดสอบ 40% (ไม่แตะจนจบ)
- ต่อกลุ่ม: recall, MAE, bias → ตัวคูณปรับ → bootstrap CI ข้ามกล้อง → ยืนยันบนชุดทดสอบ
- แหล่ง error: ① detector ② ภาพนิ่งทุก 17 นาที ③ กล้องหาย ④ รถจอด

## ระยะ 5: ดัชนี + วิเคราะห์

- `I[k,t] = 100 × c[k,t] / b[k,h]` (ค่าฐานรายกล้องรายชั่วโมงจากช่วงอ้างอิงเท่านั้น) · รวมรายเขตเฉพาะกล้องที่ทำงานทั้งสองช่วง
- รูปแบบรายชั่วโมง, จัดกลุ่มกล้องด้วยโปรไฟล์ 24 ชม. (k-means) เทียบ POI, สัดส่วนมอไซค์, วันธรรมดา vs เสาร์อาทิตย์ (เชิงพรรณนา), จำลองสุ่มภาพครึ่งหนึ่ง, แยกส่วน error
- cluster SE ตามกล้อง, Benjamini–Hochberg ถ้าทดสอบรายกล้อง

## ระยะ 6: scraping

| แหล่ง | ใช้ทำ | วิธี |
|---|---|---|
| Open-Meteo | ฝน/อุณหภูมิรายชั่วโมง | API |
| Traffy Fondue | เรื่องร้องเรียนตามพิกัด/เวลา | CSV/JSON |
| BEM IR | ปริมาณรถทางด่วนรายเดือน | scrape |
| bmatraffic.com | รายชื่อกล้อง + พิกัด + ภาพสด | Playwright (interactive) |
| OpenStreetMap | POI, สถานี BTS/MRT | Overpass API |

- **เก็บภาพเพิ่มจาก bmatraffic ให้เร็วที่สุด** (ถ้าเงื่อนไขเว็บอนุญาต, ทุก ~15 นาที) → ได้หลายสัปดาห์ ทำ weekly seasonality ได้

## ระยะ 7: dashboard (Streamlit + pydeck)

ภาพรวม (แผนที่ + slider ชั่วโมง) · สำรวจกล้อง (ภาพเบลอ + กล่อง + กราฟ) · ดัชนีรายเขต + CI + ฝน · คุณภาพข้อมูล · error budget — อ่านจาก gold เท่านั้น, deploy Streamlit Cloud

## ระยะ 8: ส่งงาน

README (ปัญหา → pipeline → ผล → error budget → insight → ข้อจำกัด → วิธีรัน → demo), methodology, วิดีโอ 10–15 นาที, deploy

## อ้างอิงหลัก

- ONS methodology: https://www.ons.gov.uk/economy/economicoutputandproductivity/output/methodologies/usingtrafficcameraimagestoderiveanindicatorofbusynessexperimentalresearch
- Chen et al., Sensors 2021: https://pmc.ncbi.nlm.nih.gov/articles/PMC8271938
- chrono_lens: https://github.com/datasciencecampus/chrono_lens
- Statistics Canada: https://www150.statcan.gc.ca/n1/pub/18-001-x/18-001-x2022001-eng.htm
- Katona et al., JFQA 2025 (satellite car counts): https://www.cambridge.org/core/services/aop-cambridge-core/content/view/2F5F99D68D1F8940F61578F198D6C005/S0022109023001448a.pdf/on-the-capital-market-consequences-of-big-data-evidence-from-outer-space.pdf
