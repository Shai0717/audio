@echo off
chcp 65001 > nul
title AI Audio Editor - Force Updater

:: =================================================================
:: 👇 [설정] 여기에 본인의 깃허브 주소를 입력하세요!
:: =================================================================
#set "REPO_URL=https://github.com/본인아이디/레포지토리이름.git"
:: =================================================================

set "PYTHON=python\python.exe"

echo =================================================================
echo 🔄 AI Audio Editor - 강력 업데이트 모드
echo =================================================================

:: 1. 파이썬 확인
if not exist "%PYTHON%" (
    echo [오류] 'python' 폴더를 찾을 수 없습니다!
    pause
    exit
)

:: 2. 소스 코드 강제 동기화 (Git)
echo.
echo 📡 1단계: 최신 소스 코드 연결 및 다운로드...

if not exist ".git" (
    echo ⚠️ Git 설정이 없어 새로 초기화합니다... (ZIP 다운로드 사용자용)
    git init
    git remote add origin %REPO_URL%
)

:: 원격 저장소 정보 갱신
git remote set-url origin %REPO_URL%
git fetch origin

:: 강제로 최신 코드로 덮어씌우기 (main 브랜치 기준)
:: 혹시 브랜치 이름이 master라면 origin/master로 고쳐주세요.
git reset --hard origin/main

:: 3. 라이브러리 강제 업데이트
echo.
echo 🛠️ 2단계: 라이브러리 강제 업데이트 중...
echo (깃허브 라이브러리도 최신 버전으로 덮어씌웁니다)
echo.

"%PYTHON%" -m pip install --upgrade --force-reinstall -r requirements.txt

:: 4. GPU 엔진 복구
echo.
echo ⚡ 3단계: GPU 가속 엔진 무결성 점검...
"%PYTHON%" -m pip install torch==2.5.1+cu121 torchaudio==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121 --force-reinstall --no-deps

echo.
echo 🧹 4단계: 불필요한 파일 정리...
if exist "install_checked.flag" del "install_checked.flag"
"%PYTHON%" -m pip uninstall -y torchcodec

echo.
echo =================================================================
echo ✅ 모든 업데이트가 완료되었습니다!
echo 이제 'run.bat'을 실행하세요.
echo =================================================================
pause