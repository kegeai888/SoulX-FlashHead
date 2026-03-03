# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import argparse
import os
import numpy as np
import time
import torch
import torch.distributed as dist
import subprocess
import imageio
import librosa
import numpy as np
from loguru import logger
from collections import deque
from datetime import datetime

from flash_head.inference import get_pipeline, get_base_data, get_infer_params, get_audio_embedding, run_pipeline

def _validate_args(args):
    # Basic check
    assert args.ckpt_dir is not None, "Please specify FlashHead model checkpoint directory."
    assert args.wav2vec_dir is not None, "Please specify the wav2vec checkpoint directory."
    assert args.model_type=="pro" or args.model_type=="lite", "Please specify the model name (pro, lite)."
    assert args.cond_image_dir is not None or args.cond_image is not None, "Please specify the condition image or directory."
    assert args.audio_path is not None, "Please specify the audio path."

    args.base_seed = args.base_seed if args.base_seed >= 0 else 42

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Generate video from one image using FlashHead"
    )
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default=None,
        help="The path to FlashHead model checkpoint directory.")
    parser.add_argument(
        "--wav2vec_dir",
        type=str,
        default=None,
        help="The path to the wav2vec checkpoint directory.")
    parser.add_argument(
        "--model_type",
        type=str,
        default=None,
        help="Choose from pro or lite.")
    parser.add_argument(
        "--save_file",
        type=str,
        default=None,
        help="The file to save the generated video to.")
    parser.add_argument(
        "--base_seed",
        type=int,
        default=42,
        help="The seed to use for generating the video.")
    parser.add_argument(
        "--cond_image",
        type=str,
        default=None,
        help="[meta file] The condition image path to generate the video.")
    parser.add_argument(
        "--cond_image_dir",
        type=str,
        default=None,
        help="[meta directory] The directory of condition images.")
    parser.add_argument(
        "--audio_path",
        type=str,
        default=None,
        help="[meta file] The audio path to generate the video.")
    parser.add_argument(
        "--audio_encode_mode",
        type=str,
        default="stream",
        choices=['stream', 'once'],
        help="stream: encode audio chunk before every generation; once: encode audio together")
    parser.add_argument(
        "--use_face_crop",
        type=bool,
        default=False,
        help="Enable face detection and crop for condition image")
    parser.add_argument(
        "--sample_steps",
        type=int,
        default=None,
        help="Sampling steps (2: aggressive, 4: stable)")
    parser.add_argument(
        "--performance_mode",
        type=str,
        default="aggressive",
        choices=['stable', 'aggressive', 'extreme'],
        help="Performance mode: stable/aggressive/extreme")
    args = parser.parse_args()
    args = parser.parse_args()

    _validate_args(args)

    return args

def save_video(frames_list, video_path, audio_path, fps):
    temp_video_path = video_path.replace('.mp4', '_tmp.mp4')
    with imageio.get_writer(temp_video_path, format='mp4', mode='I',
                            fps=fps , codec='h264', ffmpeg_params=['-bf', '0']) as writer:
        for frames in frames_list:
            frames = frames.numpy().astype(np.uint8)
            for i in range(frames.shape[0]):
                frame = frames[i, :, :, :]
                writer.append_data(frame)
    
    # merge video and audio
    cmd = ['ffmpeg', '-i', temp_video_path, '-i', audio_path, '-c:v', 'copy', '-c:a', 'aac', '-shortest', video_path, '-y']
    subprocess.run(cmd)
    os.remove(temp_video_path)


def generate(args):
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))

    # 基线统计：重置显存计数器
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    total_start = time.time()

    # 多卡模式检测
    performance_mode = getattr(args, 'performance_mode', 'aggressive')
    sample_steps = getattr(args, 'sample_steps', None)

    pipeline = get_pipeline(
        world_size=world_size,
        ckpt_dir=args.ckpt_dir,
        wav2vec_dir=args.wav2vec_dir,
        model_type=args.model_type,
        sample_steps=sample_steps,
        performance_mode=performance_mode
    )

    if rank == 0 and world_size > 1:
        logger.info(f"[MULTI-GPU] Using {world_size} GPUs with USP parallel")

    get_base_data(pipeline, cond_image_path_or_dir=args.cond_image_dir if args.cond_image_dir is not None else args.cond_image, base_seed=args.base_seed, use_face_crop=args.use_face_crop)
    infer_params = get_infer_params()

    sample_rate = infer_params['sample_rate']
    tgt_fps = infer_params['tgt_fps']
    cached_audio_duration = infer_params['cached_audio_duration']
    frame_num = infer_params['frame_num']
    motion_frames_num = infer_params['motion_frames_num']
    slice_len = frame_num - motion_frames_num

    human_speech_array_all, _ = librosa.load(args.audio_path, sr=infer_params['sample_rate'], mono=True)

    if rank == 0:
        logger.info("Data preparation done. Start to generate video...")
        logger.info(f"[BASELINE] Audio duration: {len(human_speech_array_all)/sample_rate:.2f}s, Expected chunks: {(len(human_speech_array_all)//(slice_len * sample_rate // tgt_fps))}")

    generated_list = []
    audio_embed_time = 0.0
    denoise_decode_time = 0.0

    if args.audio_encode_mode == 'once':
        # encode audio together
        torch.cuda.synchronize()
        audio_start = time.time()
        audio_embedding_all = get_audio_embedding(pipeline, human_speech_array_all)
        torch.cuda.synchronize()
        audio_embed_time = time.time() - audio_start
        if rank == 0:
            logger.info(f"[BASELINE] Audio embed (once): {audio_embed_time:.3f}s")

        audio_embedding_chunks_list = [audio_embedding_all[:, i * slice_len: i * slice_len + frame_num].contiguous() for i in range((audio_embedding_all.shape[1]-frame_num) // slice_len)]
        for chunk_idx, audio_embedding_chunk in enumerate(audio_embedding_chunks_list):
            torch.cuda.synchronize()
            start_time = time.time()

            # inference
            video = run_pipeline(pipeline, audio_embedding_chunk)

            torch.cuda.synchronize()
            end_time = time.time()
            chunk_time = end_time - start_time
            denoise_decode_time += chunk_time
            if rank == 0:
                logger.info(f"[BASELINE] Chunk-{chunk_idx} denoise+decode: {chunk_time:.3f}s")

            generated_list.append(video.cpu())

    elif args.audio_encode_mode == 'stream':
        cached_audio_length_sum = sample_rate * cached_audio_duration
        audio_end_idx = cached_audio_duration * tgt_fps
        audio_start_idx = audio_end_idx - frame_num

        audio_dq = deque([0.0] * cached_audio_length_sum, maxlen=cached_audio_length_sum)

        human_speech_array_slice_len = slice_len * sample_rate // tgt_fps
        human_speech_array_slices = human_speech_array_all[:(len(human_speech_array_all)//(human_speech_array_slice_len))*human_speech_array_slice_len].reshape(-1, human_speech_array_slice_len)

        for chunk_idx, human_speech_array in enumerate(human_speech_array_slices):
            torch.cuda.synchronize()
            start_time = time.time()

            # streaming encode audio chunks
            audio_dq.extend(human_speech_array.tolist())
            audio_array = np.array(audio_dq)
            torch.cuda.synchronize()
            audio_start = time.time()
            audio_embedding = get_audio_embedding(pipeline, audio_array, audio_start_idx, audio_end_idx)
            torch.cuda.synchronize()
            audio_embed_time += time.time() - audio_start

            # inference
            denoise_start = time.time()
            video = run_pipeline(pipeline, audio_embedding)
            torch.cuda.synchronize()
            denoise_decode_time += time.time() - denoise_start

            torch.cuda.synchronize()
            end_time = time.time()
            if rank == 0:
                logger.info(f"[BASELINE] Chunk-{chunk_idx} total: {(end_time - start_time):.3f}s (audio_embed: {time.time() - audio_start:.3f}s, denoise+decode: {time.time() - denoise_start:.3f}s)")

            generated_list.append(video.cpu())


    if rank == 0:
        output_dir = 'outputs'
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        filename = f"outputs_{timestamp}.mp4"
        filepath = os.path.join(output_dir, filename)
        args.save_file = filepath

        torch.cuda.synchronize()
        save_start = time.time()
        save_video(generated_list, args.save_file, args.audio_path, fps=tgt_fps)
        torch.cuda.synchronize()
        save_time = time.time() - save_start

        total_time = time.time() - total_start

        logger.info(f"Saving generated video to {args.save_file}")
        logger.info("=" * 60)
        logger.info("[BASELINE] Performance Summary:")
        logger.info(f"  Total time: {total_time:.3f}s")
        logger.info(f"  Audio embed: {audio_embed_time:.3f}s ({audio_embed_time/total_time*100:.1f}%)")
        logger.info(f"  Denoise+Decode: {denoise_decode_time:.3f}s ({denoise_decode_time/total_time*100:.1f}%)")
        logger.info(f"  Save video: {save_time:.3f}s ({save_time/total_time*100:.1f}%)")
        if torch.cuda.is_available():
            max_allocated = torch.cuda.max_memory_allocated() / 1024**3
            max_reserved = torch.cuda.max_memory_reserved() / 1024**3
            logger.info(f"  GPU Memory: allocated={max_allocated:.2f}GB, reserved={max_reserved:.2f}GB")
        logger.info("=" * 60)
        logger.info("Finished.")

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()

if __name__ == "__main__":
    args = _parse_args()
    generate(args)