import os
import torch
import warnings
import pytorch_lightning as pl
from typing import List, Dict

# ==========================================
# [핵심 수정] Segmentation 작업 찾기 (만능 키)
# ==========================================
try:
    # 1. 가장 일반적인 경로 (구버전)
    from pyannote.audio.tasks import Segmentation
except ImportError:
    try:
        # 2. 하위 모듈 경로 (신버전 일부)
        from pyannote.audio.tasks.segmentation import Segmentation
    except ImportError:
        try:
            # 3. 더 깊은 경로 (완전 최신)
            from pyannote.audio.tasks.segmentation.segmentation import Segmentation
        except ImportError:
            # 4. 이름이 바뀐 경우 (SpeakerDiarization으로 대체)
            print("⚠️ 'Segmentation' 클래스를 찾을 수 없어 'SpeakerDiarization'을 대신 사용합니다.")
            from pyannote.audio.tasks import SpeakerDiarization as Segmentation

from pyannote.audio import Model
from pyannote.database import FileFinder
from pyannote.database.protocol.protocol import Protocol
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint

# 경고 무시
warnings.filterwarnings("ignore")

# ==========================================
# ⚙️ 학습 설정
# ==========================================
DATASET_DIR = "./dataset"
OUTPUT_DIR = "./my_fine_tuned_model"
EPOCHS = 20
BATCH_SIZE = 4
HF_TOKEN = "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"


def get_protocol(data_dir):
    """학습 데이터 로드"""
    files = []
    if not os.path.exists(data_dir):
        raise ValueError(f"❌ '{data_dir}' 폴더가 없습니다.")

    for filename in os.listdir(data_dir):
        if filename.endswith(".wav"):
            wav_path = os.path.join(data_dir, filename)
            rttm_path = os.path.join(data_dir, filename.replace(".wav", ".rttm"))

            if os.path.exists(rttm_path):
                files.append({
                    "uri": filename.replace(".wav", ""),
                    "audio": wav_path,
                    "annotation": rttm_path,
                    "database": "MyDataset"
                })

    if not files:
        raise ValueError("❌ 학습 데이터가 없습니다! .wav와 .rttm 파일을 짝으로 넣어주세요.")

    print(f"📚 학습 데이터 {len(files)}개 로드 완료!")
    return files


# 커스텀 프로토콜
class MyCustomProtocol(Protocol):
    def __init__(self, train_files):
        self.train_files = train_files
        super().__init__("MyDataset", {"audio": FileFinder()})

    def train_iter(self) -> List[Dict]:
        return self.train_files

    def dev_iter(self) -> List[Dict]:
        return self.train_files

    def test_iter(self) -> List[Dict]:
        return self.train_files


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 학습 장치: {device}")

    # 1. 데이터 준비
    try:
        train_files = get_protocol(DATASET_DIR)
    except ValueError as e:
        print(e)
        return

    protocol = MyCustomProtocol(train_files)

    # 2. 모델 로드
    print("⬇️ 베이스 모델(pyannote/segmentation-3.0) 다운로드 중...")
    try:
        model = Model.from_pretrained("pyannote/segmentation-3.0", use_auth_token=HF_TOKEN)
    except Exception as e:
        print(f"❌ 모델 로드 실패: {e}")
        return

    # 3. 학습 태스크 설정
    print("⚙️ 학습 태스크 설정 중...")
    try:
        task = Segmentation(
            protocol,
            duration=10.0,
            max_num_speakers=4,
            batch_size=BATCH_SIZE,
            num_workers=0,  # 윈도우 필수
            loss="bce",
            vad_loss="bce"
        )
    except TypeError:
        # 혹시 인자가 안 맞으면 기본 설정으로 재시도
        print("⚠️ 최신 옵션 호환성 조정 중...")
        task = Segmentation(
            protocol,
            duration=10.0,
            max_num_speakers=4,
            batch_size=BATCH_SIZE,
            num_workers=0
        )

    model.task = task

    # 4. 체크포인트 저장
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    checkpoint_callback = ModelCheckpoint(
        dirpath=OUTPUT_DIR,
        filename="model-{epoch:02d}-{loss:.2f}",
        monitor="loss",
        mode="min",
        save_top_k=1
    )

    # 5. 트레이너 설정
    trainer = Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=EPOCHS,
        callbacks=[checkpoint_callback],
        gradient_clip_val=0.5
    )

    # 6. 학습 시작
    print("🔥 파인 튜닝 시작! (창을 끄지 마세요)")
    try:
        trainer.fit(model)
    except Exception as e:
        print(f"❌ 학습 중 에러 발생: {e}")
        return

    # 7. 결과 저장
    best_path = checkpoint_callback.best_model_path
    if best_path:
        final_path = os.path.join(OUTPUT_DIR, "final_segmentation.ckpt")
        import shutil
        shutil.copy(best_path, final_path)
        print(f"💾 학습 완료! 모델 저장됨: {final_path}")
        print("👉 이제 app.py에서 이 모델을 선택해서 사용할 수 있습니다!")
    else:
        print("⚠️ 학습 완료 후 저장 경로를 찾지 못했습니다.")


if __name__ == "__main__":
    main()