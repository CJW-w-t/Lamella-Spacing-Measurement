import cv2
import numpy as np
from matplotlib import pyplot as plt
from tkinter import Tk
from tkinter.filedialog import askopenfilename, asksaveasfilename
import pytesseract
from scipy.spatial import distance
from tqdm import tqdm
import pandas as pd

# Tkinter 창 숨기기
Tk().withdraw()

# 한글 폰트 설정 (matplotlib 경고 해결용)
plt.rcParams['font.family'] = 'Malgun Gothic'  # Windows의 경우
plt.rcParams['axes.unicode_minus'] = False  # 마이너스 폰트 깨짐 방지

# 스케일 바 인식 함수 (수동 ROI 선택)
def get_scale_bar_length_from_roi(image):
    roi = cv2.selectROI("이미지에서 스케일 바 영역을 선택하세요", image)
    cv2.destroyWindow("이미지에서 스케일 바 영역을 선택하세요")
    
    x, y, w, h = roi
    scale_bar_region = image[y:y+h, x:x+w]
    
    gray = cv2.cvtColor(scale_bar_region, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
    horizontal_sum = np.sum(thresh, axis=1)
    max_black_bar_index = np.argmax(horizontal_sum)
    scale_bar_row = thresh[max_black_bar_index, :]

    bar_start = np.argmax(scale_bar_row)
    bar_end = len(scale_bar_row) - np.argmax(scale_bar_row[::-1])
    scale_bar_length_in_pixels = bar_end - bar_start

    if scale_bar_length_in_pixels > 0:
        text = pytesseract.image_to_string(gray, config='--psm 6')
        try:
            text = text.replace("pm", "μm").replace("um", "μm")
            actual_scale_length = float(text.split()[0])
            return actual_scale_length, scale_bar_length_in_pixels, scale_bar_region, roi
        except:
            print("스케일 바 텍스트 인식 실패.")
            return None, scale_bar_length_in_pixels, scale_bar_region, roi
    else:
        print("스케일 바를 찾을 수 없습니다.")
        return None, None, scale_bar_region, roi

# 라멜라 스페이싱 측정 함수 (흰색 부분 측정)
def measure_lamellar_spacing(point, processed_image, width, cut_off_height):
    spacings = []
    line_segments = []
    angles = np.arange(0, 360, 3)
    x, y = point
    for angle in angles:
        rad = np.deg2rad(angle)
        dx = np.cos(rad)
        dy = np.sin(rad)
        current_point = np.array([x, y], dtype=float)
        previous_color = 0
        segment_start = None
        steps = 0
        while 0 <= current_point[0] < width and 0 <= current_point[1] < cut_off_height:
            next_point = current_point + np.array([dx, dy])
            if not (0 <= next_point[0] < width and 0 <= next_point[1] < cut_off_height):
                break
            current_color = processed_image[int(next_point[1]), int(next_point[0])]
            if current_color == 255 and previous_color == 0:
                segment_start = current_point.copy()
            elif current_color == 0 and previous_color == 255 and segment_start is not None:
                spacing = distance.euclidean(segment_start, next_point)
                if spacing > 1:
                    spacings.append(spacing)
                    line_segments.append((segment_start, next_point.copy()))
                segment_start = None
            current_point = next_point
            previous_color = current_color
            steps += 1
            if steps > 1000:
                break
    return spacings, line_segments

# 메인 함수
def main():
    # 파일 선택 대화 상자 열기
    image_path = askopenfilename(title="이미지 파일을 선택하세요", 
                                 filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp")])

    if not image_path:
        print("이미지가 선택되지 않았습니다.")
        return

    # 이미지 불러오기
    image = cv2.imread(image_path)

    if image is None:
        print("이미지를 불러올 수 없습니다. 경로를 확인하세요.")
        return

    # 사용자가 직접 선택한 스케일 바 영역에서 길이 추출
    actual_scale_length, scale_bar_length_in_pixels, selected_region, roi = get_scale_bar_length_from_roi(image)

    if actual_scale_length is not None and scale_bar_length_in_pixels is not None:
        # 픽셀당 실제 길이 계산
        microns_per_pixel = actual_scale_length / scale_bar_length_in_pixels
        print(f"스케일 바의 실제 길이: {actual_scale_length} μm")
        print(f"스케일 바의 픽셀 길이: {scale_bar_length_in_pixels} pixels")
        print(f"픽셀당 실제 길이: {microns_per_pixel:.4f} μm/pixel")

        # 전처리: 대비 조정, 노이즈 제거
        image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred_image = cv2.GaussianBlur(image_gray, (5, 5), 0)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        equalized_image = clahe.apply(blurred_image)
        _, binary_image = cv2.threshold(equalized_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        processed_image = binary_image

        height, width = processed_image.shape
        cut_off_height = int(height * 0.9)
        processed_image = processed_image[:cut_off_height, :]

        # 일정 간격으로 이미지 전체에 점 찍기 (오른쪽과 아래쪽 포함)
        num_points_x = 20
        num_points_y = 15
        x_positions = np.linspace(0, width - 1, num_points_x, endpoint=True, dtype=int)
        y_positions = np.linspace(0, cut_off_height - 1, num_points_y, endpoint=True, dtype=int)
        points = [(x, y) for x in x_positions for y in y_positions]

        # 점이 추가된 이미지를 준비 (컬러 이미지로 변환)
        points_image = cv2.cvtColor(processed_image, cv2.COLOR_GRAY2BGR)
        for point in points:
            cv2.circle(points_image, point, 5, (0, 255, 255), -1)  # 점 색상: 하늘색

        all_spacings = []
        all_segments = []
        lines_image = points_image.copy()

        # 점 배열을 순회하며 라멜라 스페이싱 측정
        for point in tqdm(points, desc="Measuring Lamellar Spacing"):
            spacings, line_segments = measure_lamellar_spacing(point, processed_image, width, cut_off_height)
            all_spacings.extend(spacings)
            all_segments.extend(line_segments)
            for segment in line_segments:
                start_point, end_point = segment
                cv2.line(lines_image, (int(start_point[0]), int(start_point[1])),
                         (int(end_point[0]), int(end_point[1])), (255, 0, 0), 1)

        # 점을 다시 그려서 선 위로 표시
        for point in points:
            cv2.circle(lines_image, point, 5, (0, 255, 255), -1)  # 점 유지 (하늘색)

        # 전체 스페이싱을 실제 길이(μm)로 변환
        all_spacings_microns = [spacing * microns_per_pixel for spacing in all_spacings]

        # Q1 ~ Q3 구간의 데이터만 사용하여 평균 계산
        q1, q3 = np.percentile(all_spacings_microns, [25, 75])
        filtered_spacings = [spacing for spacing in all_spacings_microns if q1 <= spacing <= q3]
        average_spacing_q1_q3 = np.mean(filtered_spacings)
        print(f"Average Lamellar Spacing (Q1-Q3): {average_spacing_q1_q3:.2f} μm")

        # 결과 시각화
        fig, axs = plt.subplots(2, 2, figsize=(14, 12), dpi=100)
        axs[0, 0].imshow(processed_image, cmap='gray')
        axs[0, 0].set_title('Processed Image with Bottom 10% Removed')
        axs[0, 0].axis('off')

        axs[0, 1].imshow(points_image)
        axs[0, 1].set_title('Image with Yellow Dots')
        axs[0, 1].axis('off')

        axs[1, 0].imshow(lines_image)
        axs[1, 0].set_title('Final Image with Yellow Dots and Blue Lines')
        axs[1, 0].axis('off')

        # 히스토그램의 가로축 범위를 Q1-Q3 구간으로 제한
        axs[1, 1].hist(filtered_spacings, bins=30, color='blue', alpha=0.7)
        axs[1, 1].axvline(x=average_spacing_q1_q3, color='red', linestyle='--', label=f'Average Spacing: {average_spacing_q1_q3:.2f} μm')
        axs[1, 1].set_title('Lamellar Spacing Distribution (Q1-Q3)')
        axs[1, 1].set_xlabel('Spacing (μm)')
        axs[1, 1].set_ylabel('Frequency')
        axs[1, 1].legend()
        axs[1, 1].set_xlim(q1, q3)  # Q1-Q3 범위로 x축 제한
        axs[1, 1].grid(True)

        plt.tight_layout()
        plt.show()

        # 추출한 데이터를 Excel 파일로 저장
        df = pd.DataFrame({'Lamellar Spacing (μm)': filtered_spacings})
        excel_path = asksaveasfilename(title="저장할 Excel 파일을 선택하세요", 
                                       defaultextension=".xlsx", 
                                       filetypes=[("Excel files", "*.xlsx"),
                                                  ("All files", "*.*")])

        if excel_path:
            df.to_excel(excel_path, index=False)
            print(f"데이터가 Excel 파일로 저장되었습니다: {excel_path}")
        else:
            print("스페이싱 데이터를 추출할 수 없습니다.")
    else:
        print("스케일 바 인식에 실패했습니다.")

if __name__ == "__main__":
    main()
