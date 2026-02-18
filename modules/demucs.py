import os
import sys
import subprocess
import torch
import shutil
from .utils import release_vram


def extract_vocals(input_path, output_dir, high_quality, progress):
    """Demucs 실행"""
    final_vocals = os.path.join(output_dir, "processed_vocals.wav")
    final_bgm = os.path.join(output_dir, "Background_Music.wav")

    if os.path.exists(final_vocals) and os.path.exists(final_bgm):
        progress(0.3, desc="🎹 [1/3] 기존 파일 사용 (Demucs 스킵)...")
        return final_vocals

    progress(0.1, desc="🎹 [1/3] 배경음/목소리 분리 (Demucs)...")

    model = "htdemucs_ft" if high_quality else "htdemucs"
    shifts = "2" if high_quality else "0"

    cmd = [
        sys.executable, "-m", "demucs.separate",
        "--two-stems=vocals", "-n", model, "--shifts", shifts, "--overlap", "0.25",
        "-o", output_dir, "--device", "cuda" if torch.cuda.is_available() else "cpu", input_path
    ]

    try:
        startupinfo = None
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        subprocess.run(cmd, check=True, startupinfo=startupinfo)

        # 파일 이동
        fname = os.path.splitext(os.path.basename(input_path))[0]
        base = os.path.join(output_dir, model, fname)
        src_voc = os.path.join(base, "vocals.wav")
        src_bgm = os.path.join(base, "no_vocals.wav")

        if os.path.exists(src_voc) and os.path.exists(src_bgm):
            shutil.move(src_voc, final_vocals)
            shutil.move(src_bgm, final_bgm)
            return final_vocals
        return input_path
    except Exception as e:
        print(f"Demucs 실패: {e}")
        return input_path