from pdf2image import convert_from_path
import cv2
import numpy as np
from img2table.ocr import PaddleOCR
from img2table.document import Image
from io import BytesIO

pdf_path = "<enter_pdf_path>"
pages = convert_from_path(pdf_path, dpi=200)

ocr = PaddleOCR(lang='en')
results = []

for page_num, pil_page in enumerate(pages):
    # Convert PIL image to OpenCV image (numpy array)
    input_img = np.array(pil_page)
    if input_img.shape[2] == 4:
        input_img = cv2.cvtColor(input_img, cv2.COLOR_RGBA2RGB)
    input_img = cv2.cvtColor(input_img, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(input_img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 2))
    morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for idx, cnt in enumerate(contours):
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h > 20000 and w > h:
            table_img = input_img[y:y+h, x:x+w]
            # Encode cropped image to bytes in memory for img2table
            is_success, buffer = cv2.imencode(".jpg", table_img)
            if not is_success:
                continue
            table_img_bytes = BytesIO(buffer.tobytes())

            # Pass in-memory image to img2table
            doc = Image(src=table_img_bytes)
            tables = doc.extract_tables(
                ocr=ocr,
                implicit_rows=False,
                implicit_columns=False,
                borderless_tables=True,
                min_confidence=50
            )
            for t in tables:
                results.append((page_num+1, t.df))

# Print or use results
for page_num, df in results:
    print(f"Page {page_num} Table:\n{df}\n")
