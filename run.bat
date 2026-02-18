@echo off
chcp 65001 > nul
title AI Audio Editor Launcher

:: 내장 파이썬 경로
set "PYTHON=python\python.exe"
set "FLAG=install_checked.flag"
set "ENV_FILE=.env"

echo =================================================================
echo 🚀 AI Audio Editor - Portable Version
echo =================================================================

:: 1. 파이썬 확인
if not exist "%PYTHON%" (
    echo [오류] 'python' 폴더를 찾을 수 없습니다!
    pause
    exit
)

:: 2. 토큰 파일 확인 (파일이 있으면 바로 실행 단계로 건너뜀)
if exist "%ENV_FILE%" goto :CHECK_INSTALL

:: ---------------------------------------------------------
:: [토큰 설정 단계] 파일이 없을 때만 실행됨 (괄호 제거로 오류 해결)
:: ---------------------------------------------------------
echo.
echo [설정] Pyannote.audio 사용을 위해 Hugging Face 토큰이 필요합니다.
echo 👉 토큰 발급: https://huggingface.co/settings/tokens
echo.
set /p TOKEN_INPUT="여기에 토큰을 붙여넣고 엔터를 누르세요: "

:: 입력값 검증 (비어있으면 다시 물어봄)
if "%TOKEN_INPUT%"=="" goto :ERROR_TOKEN

:: 파일 저장 (공백 없이 저장)
echo HUGGINGFACE_TOKEN=%TOKEN_INPUT%>"%ENV_FILE%"
echo.
echo ✅ 토큰이 저장되었습니다!
goto :CHECK_INSTALL

:ERROR_TOKEN
echo.
echo ⚠️ 토큰이 입력되지 않았습니다. 다시 실행해주세요.
pause
exit

:: ---------------------------------------------------------
:: 3. 설치 여부 확인
:: ---------------------------------------------------------
:CHECK_INSTALL
if exist "%FLAG%" goto :LAUNCH

echo.
echo 🚀 최초 실행 설정을 진행합니다...
echo.

echo 1️⃣ 라이브러리 설치 중...
"%PYTHON%" -m pip install -r requirements.txt

echo.
echo 2️⃣ GPU 엔진 최적화 중...
"%PYTHON%" -m pip install torch==2.5.1+cu121 torchaudio==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121 --force-reinstall --no-deps

echo.
echo 3️⃣ 정리 작업 중...
"%PYTHON%" -m pip uninstall -y torchcodec
echo 설치 완료 > "%FLAG%"

:: ---------------------------------------------------------
:: [실행 영역]
:: ---------------------------------------------------------
:LAUNCH
echo.
echo ⚡ 프로그램을 시작합니다...
"%PYTHON%" main.py

pause