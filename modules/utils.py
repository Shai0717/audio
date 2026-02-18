import os
import gc
import torch
import subprocess

# MoviePy 임포트 (버전 호환성 체크)
try:
    from moviepy import VideoFileClip, AudioFileClip
except ImportError:
    try:
        from moviepy.editor import VideoFileClip, AudioFileClip
    except ImportError:
        pass


def setup_env():
    """환경 설정"""
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    if torch.cuda.is_available():
        print(f"✅ GPU 가속 활성화됨: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ 경고: GPU를 찾을 수 없습니다!")


def release_vram():
    """VRAM 정리"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    gc.collect()


def convert_to_wav(input_path, _, output_path):
    """미디어 파일을 WAV로 변환 (16kHz, Mono/Stereo 유지)"""
    if not input_path or not os.path.exists(input_path):
        return False

    print(f"🔄 변환 시작: {os.path.basename(input_path)}")
    clip = None
    try:
        # 확장자 확인
        ext = os.path.splitext(input_path)[1].lower()
        if ext in ['.mp3', '.wav', '.m4a', '.flac', '.aac', '.ogg', '.wma']:
            clip = AudioFileClip(input_path)
        else:
            clip = VideoFileClip(input_path)
            if clip.audio is None: return False
            clip = clip.audio

        # 저장 (16kHz, 16bit PCM)
        clip.write_audiofile(output_path, fps=16000, nbytes=2, codec='pcm_s16le', logger=None)

        # 자원 해제
        clip.close()
        if hasattr(clip, 'reader') and clip.reader: clip.reader.close_proc()

        return True
    except Exception as e:
        print(f"❌ 변환 에러: {e}")
        if clip:
            try:
                clip.close()
            except:
                pass
        return False


# ==========================================
# 🆕 [추가된 기능] 오디오 믹싱 (합치기)
# ==========================================
def mix_audio_files(main_file, extra_file, output_path):
    """
    두 개의 오디오 파일을 하나로 믹싱합니다. (ffmpeg 사용)
    길이는 더 긴 파일에 맞춰집니다.
    """
    try:
        print(f"🎛️ 오디오 믹싱 시작: {os.path.basename(main_file)} + {os.path.basename(extra_file)}")

        # ffmpeg 명령어: 두 입력을 받아서 amix 필터로 섞음 (duration=longest: 긴 파일 기준)
        # -y: 기존 파일 덮어쓰기
        # -ac 1: 모노로 병합 (화자 분리/자막 인식에 유리)
        command = [
            "ffmpeg", "-y",
            "-i", main_file,
            "-i", extra_file,
            "-filter_complex", "amix=inputs=2:duration=longest",
            "-ar", "16000",
            "-ac", "1",
            output_path
        ]

        # subprocess로 실행 (로그 숨김)
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        if os.path.exists(output_path):
            print("✅ 오디오 믹싱 완료!")
            return True
        else:
            print("❌ 믹싱 실패: 결과 파일이 생성되지 않았습니다.")
            return False

    except Exception as e:
        print(f"❌ 믹싱 중 에러 발생: {e}")
        # ffmpeg가 없는 경우를 대비한 힌트
        if "No such file" in str(e):
            print("💡 힌트: FFmpeg가 설치되어 있는지, 환경변수(PATH)에 등록되어 있는지 확인하세요.")
        return False