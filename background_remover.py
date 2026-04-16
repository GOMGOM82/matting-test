import cv2
import numpy as np
import os
import glob
import argparse


def process_image(img_path, output_dir, method='hsv', max_dim=800):
    """
    단일 이미지의 배경을 제거하고 투명한 PNG로 저장합니다.

    :param img_path: 원본 이미지 경로
    :param output_dir: 저장할 폴더 경로
    :param method: 'rect' (중앙 박스 기반) 또는 'hsv' (색상 기반 마스크)
    :param max_dim: 연산 속도 최적화를 위한 축소 해상도 기준
    """
    file_name = os.path.splitext(os.path.basename(img_path))[0]
    img_hr = cv2.imread(img_path, cv2.IMREAD_COLOR)

    if img_hr is None:
        print(f"  -> [에러] 이미지를 읽을 수 없습니다: {file_name}")
        return False

    h_orig, w_orig = img_hr.shape[:2]

    # [1] 이미지 축소 (Downscale) - 연산 속도 극대화
    scale = max_dim / max(h_orig, w_orig)
    if scale < 1.0:
        w_small, h_small = int(w_orig * scale), int(h_orig * scale)
        img_small = cv2.resize(img_hr, (w_small, h_small), interpolation=cv2.INTER_AREA)
    else:
        img_small = img_hr.copy()
        w_small, h_small = w_orig, h_orig

    labels_small = np.zeros(img_small.shape[:2], np.uint8)
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)

    # [2] 방식에 따른 GrabCut 실행
    if method == 'rect':
        # 방법 A: 중앙 집중형 Bounding Box 생성 (테두리 15% 여백)
        margin_x, margin_y = int(w_small * 0.15), int(h_small * 0.15)
        rect_small = (margin_x, margin_y, w_small - 2 * margin_x, h_small - 2 * margin_y)

        cv2.grabCut(img_small, labels_small, rect_small, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)

    elif method == 'hsv':
        # 방법 B: HSV 색상 기반 마스크 생성
        hsv = cv2.cvtColor(img_small, cv2.COLOR_BGR2HSV)

        # 전경(코끼리 등 노란색/갈색 계열) 추출
        lower_color, upper_color = np.array([10, 50, 50]), np.array([45, 255, 255])
        fg_mask = cv2.inRange(hsv, lower_color, upper_color)

        # 배경(회전판, 눈금자 등 무채색 계열) 추출
        lower_gray, upper_gray = np.array([0, 0, 0]), np.array([180, 40, 255])
        bg_mask = cv2.inRange(hsv, lower_gray, upper_gray)

        # 초기 라벨링 및 힌트 부여
        labels_small = np.full(img_small.shape[:2], cv2.GC_PR_BGD, dtype=np.uint8)
        labels_small[fg_mask == 255] = cv2.GC_FGD  # 확실한 전경
        labels_small[bg_mask == 255] = cv2.GC_BGD  # 확실한 배경

        cv2.grabCut(img_small, labels_small, None, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_MASK)
    else:
        print("  -> [에러] 지원하지 않는 방식입니다. 'rect' 또는 'hsv'를 선택하세요.")
        return False

    # 전경 마스크 추출 (확실한 배경=0, 아마도 배경=2 -> 0으로 처리)
    mask_small = np.where((labels_small == cv2.GC_PR_BGD) | (labels_small == cv2.GC_BGD), 0, 1).astype('uint8')

    # [3] 마스크 원본 크기로 확대 및 후처리 (Upscale & Smooth)
    if scale < 1.0:
        mask_hr = cv2.resize(mask_small, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
    else:
        mask_hr = mask_small

    # 외곽선 계단현상(Aliasing) 완화를 위한 가우시안 블러
    mask_hr_smooth = cv2.GaussianBlur(mask_hr.astype(np.float32), (15, 15), 0)

    # [4] 원본 이미지에 마스크 적용 및 투명화 (BGRA)
    img_fg_hr = img_hr * mask_hr_smooth[:, :, np.newaxis]
    b, g, r = cv2.split(img_fg_hr.astype(np.uint8))
    alpha_hr = (mask_hr_smooth * 255).astype(np.uint8)
    img_transparent_hr = cv2.merge([b, g, r, alpha_hr])

    # [5] 결과물 저장
    suffix = "_bg_removed" if method == 'rect' else "_t"
    output_path = os.path.join(output_dir, f"{file_name}{suffix}.png")
    cv2.imwrite(output_path, img_transparent_hr)

    return True


def main():
    # ==========================================
    # 1. 환경 설정 (사용자가 수정하는 영역)
    # ==========================================
    INPUT_DIR = r"D:\matting\raw"
    OUTPUT_DIR = r"D:\matting\out"

    # 'rect' (중앙 박스) 또는 'hsv' (특정 색상) 중 선택
    METHOD = 'hsv'
    MAX_DIM = 800

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    file_paths = [f for f in glob.glob(os.path.join(INPUT_DIR, "*.*")) if f.lower().endswith(valid_extensions)]

    print("=" * 50)
    print(f"배경 제거 작업을 시작합니다. (모드: {METHOD.upper()})")
    print(f"대상 파일: 총 {len(file_paths)}개")
    print("=" * 50)

    # ==========================================
    # 2. 일괄 처리 루프
    # ==========================================
    success_count = 0
    for idx, img_path in enumerate(file_paths, 1):
        file_name = os.path.basename(img_path)
        print(f"[{idx}/{len(file_paths)}] 처리 중: {file_name} ...", end=" ", flush=True)

        if process_image(img_path, OUTPUT_DIR, method=METHOD, max_dim=MAX_DIM):
            print("완료!")
            success_count += 1

    print("-" * 50)
    print(f"작업 종료! (성공: {success_count}/{len(file_paths)})")
    print(f"저장 경로: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()