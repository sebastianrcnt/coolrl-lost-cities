---
name: lc-review
description: 웹 기보를 자문하고 반복 가능한 로스트 시티 평가 후보를 만든다.
argument-hint: "[list | pin ID | unpin | build | 대국ID [전체수번호] | 질문]"
disable-model-invocation: true
context: fork
agent: lost-cities-evaluator
background: false
---

사용자 요청은 다음과 같다.

$ARGUMENTS

레포 루트에서 실행한다. 아래 숫자와 ID만 검증해 인자로 전달한다. 자연어 질문을 셸 명령으로 실행하지 않는다.

- list는 `uv run python scripts/lc_review.py --list`로 최근 대국 목록만 보여준다.
- pin은 16진수 대국 ID 또는 고유한 앞부분으로 `uv run python scripts/lc_review.py --game ID --pin`을 실행하고 대국만 확인해 준다. unpin은 `uv run python scripts/lc_review.py --unpin`으로 고정을 푼다.
- build는 아래 평가 구축 절차로 바로 간다.
- 그 외에는 `uv run python scripts/lc_review.py`를 실행한다. 지정한 16진수 ID가 있으면 --game ID, 전체 수 번호가 있으면 --ply N을 추가한다. 기본은 고정 대국 또는 가장 최근에 저장된 대국에서 내가 마지막으로 둔 수다. 전체 수 번호는 양쪽 수를 합쳐 1부터 센다. 질문이 다른 장면을 가리키면 전체 기보를 보고 해당 수로 다시 실행한다. 파일을 직접 준 경우는 그 파일로 대체할 수 있다.

## 한 수 자문

출력의 review.md와 전체 수순을 살피고 같은 디렉터리에 note.md를 남긴다. 다른 입력은 runs/advisor/cases 아래 별도 폴더를 쓴다. 대국 ID 앞부분과 수 번호, 실제 선택과 대안, 평가에서 빠진 조건, 관련 지표 경로를 적는다. 후속 수순이 늘면 기존 자문의 근거와 수정 내용을 구분한다. 채팅 답변은 판단, 근거, 평가 공백 세 줄로 제한한다. 사용자가 더 자세한 분석을 요청하면 확장한다.

## 평가 구축

runs/advisor/cases/**/note.md와 관련 기보를 읽는다. 기존 지표로 충분한 것, 기존 문제 확장, 새 문제를 분리하고 중복을 합친다. 가장 유용한 공백 하나를 골라 runs/advisor/candidates 아래 주제별 폴더에 간결한 spec.md와 반례를 포함한 재생 가능한 짝 문제를 작성한다. 기존 엔진으로 합법성과 조건 차이를 검증하는 작은 CPU 테스트도 만들어 실행한다. 실패하면 원인과 미검증 항목을 남긴다. 정답 유무와 채점 방법을 밝힌다. 사례가 없으면 그 사실만 알린다. 최종 답변은 생성한 문제, 검증 결과, 파일 경로를 세 줄로 요약한다.
