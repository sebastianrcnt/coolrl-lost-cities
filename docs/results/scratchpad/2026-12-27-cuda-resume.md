# CUDA 학습 재개 검증

## 기존 PPO1000

기존 [PPO1000 대전](2026-12-27-cuda-ppo1000.md)에 사용한 `runs/tmp/cuda-5bGKM5/state.bin`에는 가중치와 Adam 상태만 있었다. 같은 RTX 3090과 CUDA 13.0.1 Docker, 시드 0으로 처음부터 다시 학습했다. 500회에 중간 저장을 하고 누적 1,000회까지 연속 실행했다.

- 재개용 PPO1000은 `runs/tmp/cuda-dD9GNZ/state.bin`이다. 헤더 다음의 20,479,120바이트가 구형 파일과 일치했다. 새로 포함한 게임·난수 상태는 이 재실행에서 얻었다. 옛 파일에 이 부분은 없으므로 직접 비교할 수 없다.
- 중간 PPO500은 `runs/tmp/cuda-dD9GNZ/state.bin.update500`이다.
- 구형 파일의 SHA-256은 `847e48bdd9bb2dca9e85e4e2a5f3732f15142ec4feeac94412ff33a7e552c5f8`로 유지됐다.
- 대전 로더는 두 형식을 모두 읽었다. PPO500과 기존 PPO1000으로 CPU Docker에서 네 경기만 실행해 로딩 경로를 확인했다.

## 500회에서 재개한 결과

새 컨테이너에서 `bash cuda/run.sh --resume runs/tmp/cuda-dD9GNZ/state.bin.update500 500`으로 누적 1,000회까지 학습했다. 501~1,000회 로그의 스텝, 완료 대국 수와 손실이 연속 실행과 모두 같았다. 최종 `runs/tmp/cuda-Ox0j7C/state.bin`을 연속 실행 파일과 직접 비교했다. 가중치, Adam, 대국과 난수 상태를 포함한 전체 21,083,867바이트가 일치했다. 두 파일의 SHA-256은 `cd72cf6706dd595e530beb637369ef22ac2a7f322a9d8fa2b84c81699bfd57b2`다.

## 별도 검사

- `cuda/test_resume.sh`를 실행했다. 시드 17에서 연속 5회와 2회 후 재개 3회의 상태 파일이 동일했다. 헤더를 포함한 첫 64바이트만 남긴 입력은 오류로 종료했다.
- 구형 PPO1000에서 `--warm-start`로 한 번 더 학습해 누적 1,001회, Adam 128,128스텝을 확인했다. 새로 대국을 시작한 별도 시험으로, 재개용 PPO1000과 구분한다.
- 검증 로그는 `runs/tmp/resume-fYNPu9/`에 있다. [사용법](../../../cuda/README.md)을 참고한다.
