import cv2
import os
import shutil
import test
import frame
from torch.utils.data import Dataset, DataLoader

secret_dir = "/opt/data/private/mmaction2/datasets/hy-tmp/AVEC2013/test"

class VideoDataset(Dataset):
    def __init__(self, secret_dir):
        self.secret_files = sorted(os.listdir(secret_dir))
        self.secret_files = [os.path.join(secret_dir, f) for f in self.secret_files]
        # self.cover_files = sorted(os.listdir(cover_dir))
        # self.cover_files = [os.path.join(cover_dir, f) for f in self.cover_files if f.endswith('.mp4')]
        self.cover_files = "/opt/data/private/HiNet/video/video_20250418_14135358.mp4"
    def __len__(self):
        return len(self.secret_files)

    def __getitem__(self, idx):
        secret_path = self.secret_files[idx]
        cover_path = self.cover_files
        return secret_path, cover_path
    
video_dataset = VideoDataset(secret_dir)
video_dataloader = DataLoader(video_dataset, batch_size=1, shuffle=False)

secret_fps = 30
cover_fps = 30

# def secret_to_frames(video_path, output_dir, prefix='frame', format='png'):
#     video_name = os.path.splitext(os.path.basename(video_path))[0]

#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         print(f"Error: 无法打开视频文件 {video_path}")
#         return
    
#     global secret_fps
#     secret_fps = cap.get(cv2.CAP_PROP_FPS)

#     frame_count = 0
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
        
#         frame_name = f"{prefix}_{frame_count * 2:04d}.{format}"
#         output_path = os.path.join(output_dir, frame_name)
#         cv2.imwrite(output_path, frame)
#         frame_count += 1

#     cap.release()
#     print(f"{video_name}: 共保存 {frame_count} 帧到 {output_dir}")
#     return frame_count


def secret_to_frames(video_path, output_dir, prefix='frame', format='jpg'):
    video_name = video_path.split("/")[-1]

    frame_count = len(os.listdir(video_path))

    print(f"{video_name}: 共保存 {frame_count} 帧到 {output_dir}")
    return video_name, frame_count


def cover_to_frames(maxframe, video_path, output_dir, prefix='frame', format='jpg'):
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: 无法打开视频文件 {video_path}")
        return
    
    global cover_fps
    cover_fps = cap.get(cv2.CAP_PROP_FPS)

    frame_count = 0
    while maxframe > frame_count:
        ret, frame = cap.read()
        if not ret:
            break
        # AVEC 2013
        frame_name = f"{frame_count:04d}.{format}"
        # AVEC 2014
        # frame_name = f"{frame_count * 2 + 1:04d}.{format}"
        output_path = os.path.join(output_dir, frame_name)
        cv2.imwrite(output_path, frame)
        frame_count += 1

    cap.release()
    print(f"{video_name}: 共保存 {frame_count} 帧到 {output_dir}")

for i, (secret_path, cover_path) in enumerate(video_dataloader):
    if os.path.exists('input_frames'):
        shutil.rmtree('input_frames')  # 删除整个目录及其所有内容
    os.makedirs('input_frames')
    secret_path = secret_path[0]  # 因为 batch_size=1，这里是 ['xxx.mp4']
    video_name, maxframe = secret_to_frames(secret_path, 'input_frames', prefix='frame', format='jpg')
    cover_path = cover_path[0]
    cover_to_frames(maxframe, cover_path, 'input_frames', prefix='frame', format='jpg')
    # if os.path.exists('image/steg'):
    #     shutil.rmtree('image/steg')  # 删除整个目录及其所有内容
    os.makedirs('image/steg/'+video_name, exist_ok=True)
    # if os.path.exists('image/secret-rev'):
    #     shutil.rmtree('image/secret-rev')  # 删除整个目录及其所有内容
    os.makedirs('image/secret-rev/'+video_name, exist_ok=True)

    test.Hinet_test(video_name)
    # frame.frames_to_video(i, './image/steg', './video/steg', 'steg', cover_fps, format='png')
    # frame.frames_to_video(i, './image/secret-rev', './video/secret-rev', 'secret-rev', secret_fps, format='png')

