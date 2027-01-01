# 머신 부하 대시보드

두 컴퓨터의 GPU와 CPU 부하를 에어버스 ECAM 계기 모양으로 보여준다.

```bash
bash monitor/install.sh nvdaboxts   # 설치와 갱신
# http://localhost:8642
systemctl --user status ecam        # 두 컴퓨터 모두 같은 서비스 이름
systemctl --user disable --now ecam # 중지
```

- 원격 수집기는 systemd 사용자 서비스로 돌며 SSH 세션과 무관하다. SSH는 설치할 때만 쓴다.
- 수집기는 1초 간격 기록을 6시간 동안 메모리에 둔다. 네트워크가 끊기면 화면의 값은 `XX`가 되고,
  다시 연결되면 빠진 구간을 받아 그래프를 채운다. 수집기를 재시작하면 그 컴퓨터의 기록은 사라진다.
- 원격 수집기는 SSH 설정의 주소에서만 인증 없이 읽기 전용으로 응답한다. 신뢰하는 사설망 주소여야 한다.
- 온도 주의선과 경고선은 NVIDIA에서는 드라이버의 최대 작동 온도와 감속 온도, 라데온에서는
  핫스팟 한계보다 10도 낮은 값과 한계, CPU에서는 Tjmax보다 5도 낮은 값과 Tjmax다.
- 긴 범위의 선은 구간 평균이고 띠는 그 구간의 최솟값과 최댓값이다.

글꼴 B612 Mono는 [SIL Open Font License](b612-mono.OFL.txt)를 따른다.
