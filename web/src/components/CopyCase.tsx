import { useRef, useState } from "react";
import { caseReport } from "../game/caseReport";
import type { SavedFrame } from "../game/persistence";

export function CopyCase({ frames, index }: { frames: SavedFrame[]; index: number }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const field = useRef<HTMLTextAreaElement>(null);
  const [snapshot, setSnapshot] = useState({ frames, index });
  const [status, setStatus] = useState("");
  const [manual, setManual] = useState(false);

  async function copy(full: boolean) {
    const text = caseReport(snapshot.frames, snapshot.index, full);
    const area = field.current!;
    const success = full ? "전체 기보 복사 완료" : "국면 복사 완료";
    setManual(false);
    try {
      await navigator.clipboard.writeText(text);
      setStatus(success);
    } catch {
      // Tailscale over HTTP has no secure-context clipboard API.
      area.value = text;
      area.hidden = false;
      area.focus();
      area.select();
      try {
        if (document.execCommand("copy")) {
          area.hidden = true;
          setStatus(success);
          return;
        }
      } catch { /* Leave the selected text available for manual copying. */ }
      setManual(true);
      setStatus("아래 내용을 직접 복사해 주세요.");
    }
  }

  return <>
    <button className="menu-button copy-case" onClick={() => {
      setSnapshot({ frames, index });
      setStatus("");
      setManual(false);
      dialog.current?.showModal();
    }}>국면 복사</button>
    <dialog ref={dialog} className="case-dialog" aria-label="대국 복사" onKeyDown={e => e.stopPropagation()}>
      <header>대국 복사 <button onClick={() => dialog.current?.close()}>닫기</button></header>
      <p>{snapshot.frames[snapshot.index].state.roundIdx + 1}라운드 · {snapshot.frames[snapshot.index].state.round.stepCount}수 후</p>
      <p>두 형식 모두 <strong>상대 손패와 덱 순서</strong>가 포함됩니다.</p>
      <button onClick={() => void copy(false)}>국면 복사 · 선택한 수까지</button>
      <button onClick={() => void copy(true)}>전체 기보 복사 · 이후 수 포함</button>
      <div role="status">{status}</div>
      <textarea aria-label="직접 복사" ref={field} hidden={!manual} readOnly onFocus={e => e.target.select()} />
    </dialog>
  </>;
}
