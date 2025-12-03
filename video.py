import cv2
import os

def video_to_frames(video_path, output_dir, prefix='frame', format='png'):
    """
    将视频逐帧保存为图片
    :param video_path: 输入视频路径（如：'input.mp4'）
    :param output_dir: 图片保存目录（如：'frames/'）
    :param prefix: 图片名前缀（如：'frame' → 输出为 frame_0001.jpg）
    :param format: 图片格式（如：'jpg', 'png'）
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: 无法打开视频文件")
        return

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break  # 视频结束
        
        # 生成图片路径（按顺序编号）
        frame_name = f"{prefix}_{frame_count * 2:04d}.{format}"
        output_path = os.path.join(output_dir, frame_name)
        
        # 保存帧为图片
        cv2.imwrite(output_path, frame)
        frame_count += 1

        if frame_count > 3973:
            break

    cap.release()
    print(f"完成！共保存 {frame_count} 帧图片到 {output_dir}")

# 示例调用
video_to_frames('./video/input.mp4', 'output_frames', prefix='frame', format='png')
