    from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image, pts):
    rect = order_points(pts)
    # Wrap image to a fixed A4 proportion size for consistent grid reading
    maxWidth = 800
    maxHeight = 1130
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped

def read_grid(thresh_img, cols, rows):
    """
    Image ke ek hisse ko grid me baant-kar sabse kaale (darkest) bubble ko dhoondhta hai
    """
    h, w = thresh_img.shape
    step_x = w // cols
    step_y = h // rows
    
    results = []
    for r in range(rows):
        max_pixels = 0
        marked_index = -1
        for c in range(cols):
            x1, y1 = c * step_x, r * step_y
            x2, y2 = (c + 1) * step_x, (r + 1) * step_y
            
            cell = thresh_img[y1:y2, x1:x2]
            # Binarization ke baad ink WHITE hoti hai, toh hum white pixels ginte hain
            pixel_count = cv2.countNonZero(cell)
            
            if pixel_count > max_pixels and pixel_count > (step_x * step_y * 0.15): # Minimum 15% ink honi chahiye
                max_pixels = pixel_count
                marked_index = c
        results.append(marked_index)
    return results

@app.post("/scan-omr/")
async def scan_omr(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # 1. Binarize to find the 4 corner blocks
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 75, 200)

        contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        docCnt = None
        
        # Find largest 4-point contour (The main outline connecting the 4 blocks)
        if len(contours) > 0:
            contours = sorted(contours, key=cv2.contourArea, reverse=True)
            for c in contours:
                peri = cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, 0.02 * peri, True)
                if len(approx) == 4:
                    docCnt = approx
                    break
        
        if docCnt is None:
            # Fallback agar border na mile (direct photo ko warp karo)
            h, w = img.shape[:2]
            docCnt = np.array([[0,0], [w,0], [w,h], [0,h]])

        # 2. Warp image to standard 800x1130 size
        warped_gray = four_point_transform(gray, docCnt.reshape(4, 2))
        
        # 3. Adaptive Threshold (Shadows hatane aur pixels pakadne ke liye)
        thresh = cv2.threshold(warped_gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

        # ========================================================
        # 4. REGION OF INTEREST (ROI) SLICING
        # Tumhari OMR sheet ke hisaab se anumanit (approximate) dabbe.
        # (Yahan coordinates ko future me hit-and-trial se adjust karna pad sakta hai)
        # format: thresh[y_start:y_end, x_start:x_end]
        # ========================================================
        
        # Roll No (Approx Top Right)
        roll_roi = thresh[160:410, 520:630]
        roll_data = read_grid(roll_roi, cols=5, rows=10)
        roll_no = "".join([str(r) if r != -1 else "X" for r in roll_data])
        
        # Sub Code (Next to Roll No)
        sub_roi = thresh[160:410, 650:730]
        sub_data = read_grid(sub_roi, cols=3, rows=10)
        sub_code = "".join([str(s) if s != -1 else "X" for s in sub_data])
        
        # Responses Col 1 (Questions 1-10)
        ans1_roi = thresh[700:1020, 150:350]
        ans1_data = read_grid(ans1_roi, cols=4, rows=10)
        
        # Responses Col 2 (Questions 11-20)
        ans2_roi = thresh[700:1020, 510:710]
        ans2_data = read_grid(ans2_roi, cols=4, rows=10)
        
        all_answers = ans1_data + ans2_data # Final 20 answers list [0, 1, 2, -1, 3...]
        
        # Temporary fallback for class detection until grid is perfectly aligned
        detected_class = "10" 

        return {
            "status": "success",
            "data": {
                "roll_no": roll_no,
                "class": detected_class,
                "sub_code": sub_code,
                "marked_answers": all_answers
            }
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}
