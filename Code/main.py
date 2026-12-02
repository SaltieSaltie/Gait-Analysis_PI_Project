import cv2
import os
import argparse
import datetime as dt

import config
from pose_detector import PoseDetector
from gait_analyzer import SingleVideoProcessor, MultiViewEVGSAnalyzer

EXPECTED_VIDEOS = ["dreapta.mp4", "stanga.mp4", "fata.mp4", "spate.mp4"]


def draw_status_overlay(frame, status, subtitle=""):
    color = config.STATUS_COLORS.get(status, (255, 255, 255))
    cv2.rectangle(frame, (10, 10), (540, 75), (0, 0, 0), -1)
    cv2.rectangle(frame, (10, 10), (540, 75), color, 2)
    cv2.putText(frame, f"STATUS: {status}", (22, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(frame, subtitle, (22, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)


def process_single_video(video_path, detector, show_gui=True):
    if not os.path.exists(video_path):
        print(f"[WARN] Fisierul nu exista (omis): {video_path}")
        return None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[EROARE] Nu s-a putut deschide videoclipul: {video_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    video_name = os.path.basename(video_path)

    detector.reset_video_state()
    processor = SingleVideoProcessor(video_name=video_name, fps=fps, frame_height=frame_h)
    print(f"[INFO] Procesare video: {video_name} (FPS: {fps:.1f}, Height: {frame_h}px, Model: {detector.model_name})")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            detected, kpts_33, display_frame = detector.process_frame(frame, fps=fps, draw=show_gui)

            if detected:
                processor.add_frame(kpts_33)
                if show_gui:
                    draw_status_overlay(display_frame, "CAPTURING", f"File: {video_name} | Model: {detector.model_name}")
            elif show_gui:
                draw_status_overlay(display_frame, "READY", f"File: {video_name} | Model: {detector.model_name}")

            if show_gui:
                cv2.imshow("Multi-View EVGS Gait Analysis", display_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()

    result = processor.analyze()
    if result:
        print(
            f"[OK] {video_name} -> Plan: {result['view'].upper()} | "
            f"Directie: {result['direction'].upper()} | "
            f"Pasi (strides): {result['strides_count']}"
        )
    else:
        print(f"[WARN] Prea putine cadre detectate in: {video_name}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Automated Multi-View EVGS Gait Analysis (MediaPipe + Ramesh et al. 2023)"
    )
    parser.add_argument(
        "-v", "--video",
        type=str,
        required=True,
        help="Calea catre folderul care contine dreapta.mp4, stanga.mp4, fata.mp4, spate.mp4"
    )
    parser.add_argument(
        "-m", "--model",
        type=str,
        default=config.DEFAULT_MODEL_NAME,
        choices=list(config.AVAILABLE_MODELS.keys()),
        help=f"Modelul MediaPipe folosit (implicit: {config.DEFAULT_MODEL_NAME})"
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Ruleaza procesarea fara fereastra de previzualizare video"
    )
    args = parser.parse_args()

    folder_path = os.path.abspath(args.video)
    if not os.path.isdir(folder_path):
        print(f"[EROARE] Folderul specificat nu exista: {folder_path}")
        return

    folder_name = os.path.basename(folder_path)
    video_paths = [os.path.join(folder_path, fname) for fname in EXPECTED_VIDEOS]
    show_gui = not args.no_gui

    detector = PoseDetector(
        model_name=args.model,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    multi_analyzer = MultiViewEVGSAnalyzer(model_name=args.model)

    try:
        for vp in video_paths:
            res = process_single_video(vp, detector, show_gui=show_gui)
            multi_analyzer.add_video_result(res)
    finally:
        if show_gui:
            cv2.destroyAllWindows()
        detector.close()

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_suffix = config.AVAILABLE_MODELS[args.model]["suffix"]
    output_csv_path = os.path.join(config.DATA_DIR, f"evgs_{folder_name}_{timestamp}_{model_suffix}.csv")
    multi_analyzer.export_csv(output_csv_path)


if __name__ == "__main__":
    main()