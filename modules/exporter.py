import os
import torchaudio
import torch


def split_and_save_speakers(wav_path, diarization, base_dir, progress=None):
    """
    영상 편집용 멀티트랙 생성 함수
    : 각 화자별로 원본 길이와 동일한 오디오 파일(침묵 포함)을 생성합니다.
    """
    try:
        if progress: progress(0.5, desc="🔊 영상 편집용 트랙 생성 중...")

        # 1. 원본 오디오 로드
        print(f"📥 원본 오디오 로드 중... ({os.path.basename(wav_path)})")
        full_waveform, sample_rate = torchaudio.load(wav_path)
        total_samples = full_waveform.shape[1]
        channels = full_waveform.shape[0]

        # 2. 저장 폴더 생성
        output_dir = os.path.join(base_dir, "output_multitrack")
        os.makedirs(output_dir, exist_ok=True)

        # 3. 화자별 데이터 정리
        # 포장지(DiarizeOutput)가 있으면 뜯기
        if hasattr(diarization, "speaker_diarization"):
            diarization = diarization.speaker_diarization
        elif hasattr(diarization, "annotation"):
            diarization = diarization.annotation

        # 화자 목록 추출
        speakers = set()
        for _, _, speaker in diarization.itertracks(yield_label=True):
            speakers.add(speaker)

        print(f"👥 감지된 화자: {speakers}")

        # 4. 화자별 트랙 생성 (핵심 로직)
        for speaker in speakers:
            # (1) 원본과 똑같은 길이의 '빈 오디오(침묵)' 생성
            speaker_waveform = torch.zeros((channels, total_samples))

            # (2) 해당 화자가 말한 구간만 원본에서 복사해 붙여넣기
            for turn, _, spk in diarization.itertracks(yield_label=True):
                if spk == speaker:
                    start_sample = int(turn.start * sample_rate)
                    end_sample = int(turn.end * sample_rate)

                    # 범위 체크
                    if start_sample < 0: start_sample = 0
                    if end_sample > total_samples: end_sample = total_samples

                    if end_sample > start_sample:
                        # 원본 오디오의 해당 구간을 복사
                        speaker_waveform[:, start_sample:end_sample] = full_waveform[:, start_sample:end_sample]

            # (3) 파일 저장
            filename = f"Track_{speaker}.wav"
            save_path = os.path.join(output_dir, filename)

            # 16비트 PCM으로 저장 (영상 편집 호환성 좋음)
            torchaudio.save(save_path, speaker_waveform, sample_rate, bits_per_sample=16)
            print(f"💾 트랙 저장 완료: {filename}")

        print(f"✅ 영상 편집용 멀티트랙 생성 완료: {output_dir}")
        return output_dir

    except Exception as e:
        print(f"⚠️ 트랙 생성 중 오류 발생: {e}")
        return None