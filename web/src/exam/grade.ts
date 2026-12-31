export interface Option {
  card: number;
  play: boolean;
  draw: number;
  text: string;
  value: number;
  why: string;
}

export interface Question {
  id: string;
  set: number;
  area: string;
  grade: "A" | "B";
  deck: number[];
  first: number;
  actions: number[];
  deck_left: number;
  options: Option[];
  answer: number;
  note: string;
}

export interface Tally {
  items: number;
  right: number;
  sets: number;
  setsRight: number;
}

/** Items and twin sets answered correctly. An open question counts as wrong. */
export function grade(questions: Question[], answers: (number | null)[]): Tally {
  const sets = new Map<number, boolean>();
  let right = 0;
  questions.forEach((q, i) => {
    const hit = answers[i] === q.answer;
    right += Number(hit);
    sets.set(q.set, (sets.get(q.set) ?? true) && hit);
  });
  return {
    items: questions.length, right,
    sets: sets.size, setsRight: [...sets.values()].filter(Boolean).length,
  };
}

/** Only the questions of one group, with their answers. */
export function subset(questions: Question[], answers: (number | null)[], keep: (q: Question) => boolean) {
  const at = questions.flatMap((q, i) => (keep(q) ? [i] : []));
  return grade(at.map(i => questions[i]), at.map(i => answers[i]));
}
