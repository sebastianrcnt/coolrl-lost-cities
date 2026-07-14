import {
  COLOR_GLYPHS,
  COLOR_HEX,
  COLOR_NAMES,
  cardColor,
  cardValue,
  isHandshake,
} from "../game/cards";

interface CardProps {
  card: number;
  compact?: boolean;
  selected?: boolean;
  disabled?: boolean;
  onClick?: () => void;
  style?: React.CSSProperties;
}

export function Card({ card, compact = false, selected = false, disabled = false, onClick, style: styleOverride }: CardProps) {
  const color = cardColor(card);
  const value = cardValue(card);
  const handshake = isHandshake(card);
  const className = `card ${compact ? "card--compact" : ""} ${selected ? "card--selected" : ""}`;
  const style = { "--card-color": COLOR_HEX[color], ...styleOverride } as React.CSSProperties;
  const content = (
    <>
      <span className="card__corner card__corner--top">
        <b>{value}</b><i>{COLOR_GLYPHS[color]}</i>
      </span>
      <span className={`card__center ${handshake ? "card__center--handshake" : ""}`}>
        {handshake ? (
          <><i>{COLOR_GLYPHS[color]}</i><small>HANDSHAKE</small></>
        ) : (
          <><b>{value}</b><i>{COLOR_GLYPHS[color]}</i></>
        )}
      </span>
      <span className="card__corner card__corner--bottom">
        <b>{value}</b><i>{COLOR_GLYPHS[color]}</i>
      </span>
    </>
  );
  if (!onClick) {
    return <div className={className} style={style} aria-label={`${COLOR_NAMES[color]} ${value}`}>{content}</div>;
  }
  return <button type="button" className={className} style={style} onClick={onClick} disabled={disabled} aria-label={`${COLOR_NAMES[color]} ${value}`}>{content}</button>;
}

export function CardBack({ count }: { count?: number }) {
  return (
    <div className="card card--back" aria-label={count === undefined ? "Hidden card" : `${count} cards`}>
      <span className="card__back-frame"><i>✦</i></span>
      {count !== undefined && <span className="card__count">{count}</span>}
    </div>
  );
}
