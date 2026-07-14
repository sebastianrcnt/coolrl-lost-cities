import { COLOR_HEX, COLOR_NAMES, cardColor, cardValue } from "../game/cards";

interface CardProps {
  card: number;
  compact?: boolean;
  selected?: boolean;
  disabled?: boolean;
  onClick?: () => void;
}

export function Card({ card, compact = false, selected = false, disabled = false, onClick }: CardProps) {
  const color = cardColor(card);
  return (
    <button
      type="button"
      className={`card ${compact ? "card--compact" : ""} ${selected ? "card--selected" : ""}`}
      style={{ "--card-color": COLOR_HEX[color] } as React.CSSProperties}
      onClick={onClick}
      disabled={disabled || !onClick}
      aria-label={`${COLOR_NAMES[color]} ${cardValue(card)}`}
    >
      <span className="card__color">{COLOR_NAMES[color]}</span>
      <span className="card__value">{cardValue(card)}</span>
      <span className="card__mark">{cardValue(card)}</span>
    </button>
  );
}

export function CardBack({ count }: { count?: number }) {
  return (
    <div className="card card--back" aria-label={count === undefined ? "Hidden card" : `${count} cards`}>
      <span className="card__back-mark">LC</span>
      {count !== undefined && <span className="card__count">{count}</span>}
    </div>
  );
}
