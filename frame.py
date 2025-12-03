import cv2
import os
import glob

def frames_to_video(seq_num, input_dir, output_dir, prefix, fps, format='png'):
    """
    将图片序列合成为视频
    :param input_dir: 图片目录（如：'frames/'）
    :param output_path: 输出视频路径（如：'output.mp4'）
    :param fps: 输出视频帧率（默认30）
    :param format: 图片格式（如：'jpg', 'png'）
    """
    # 获取所有图片并按文件名排序
    img_files = sorted(glob.glob(os.path.join(input_dir, f'*.{format}')))
    if not img_files:
        print("Error: 未找到图片文件")
        return

    # 读取第一张图片获取尺寸
    frame = cv2.imread(img_files[0])
    if frame is None:
        print("Error: 无法读取图片")
        return
    height, width, _ = frame.shape

    output_path = os.path.join(output_dir, f"{prefix}_{seq_num:04d}.mp4")

    # 初始化视频写入器（使用MP4编码）
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # 逐帧写入视频
    for img_file in img_files:
        frame = cv2.imread(img_file)
        if frame is not None:
            video_writer.write(frame)
        else:
            print(f"警告: 跳过无法读取的图片 {img_file}")

    video_writer.release()
    print(f"完成！视频已保存到 {output_path}, fps {fps}")

# 示例调用
# frames_to_video('./image/steg', './video/output1.mp4', fps=30, format='png')