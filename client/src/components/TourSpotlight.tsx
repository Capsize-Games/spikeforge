import { useEffect, useState } from "react";

import { findTarget } from "../tour/highlight";

interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

const PAD = 4;
const EDGE = 2;
const POLL_MS = 120;

function measure(selector: string): Rect | null {
  const el = findTarget(selector);
  if (el === null) return null;
  const raw = el.getBoundingClientRect();
  if (raw.width === 0 || raw.height === 0) return null;
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const x = Math.max(EDGE, raw.left - PAD);
  const y = Math.max(EDGE, raw.top - PAD);
  const right = Math.min(vw - EDGE, raw.right + PAD);
  const bottom = Math.min(vh - EDGE, raw.bottom + PAD);
  if (right <= x || bottom <= y) return null;
  return { x, y, width: right - x, height: bottom - y };
}

interface Props {
  target: string | null;
}

/**
 * Fixed SVG spotlight overlay that dims everything outside the active tour
 * target and renders an unclipped pulsing border around the cutout.
 */
export function TourSpotlight({ target }: Props) {
  const [rect, setRect] = useState<Rect | null>(null);

  useEffect(() => {
    if (target === null) {
      setRect(null);
      return;
    }

    const update = (): void => setRect(measure(target));
    update();
    const timer = window.setInterval(update, POLL_MS);
    window.addEventListener("resize", update);
    window.addEventListener("scroll", update, { capture: true, passive: true });
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("resize", update);
      window.removeEventListener("scroll", update, true);
    };
  }, [target]);

  return (
    <svg className="tour-spotlight" aria-hidden="true">
      <defs>
        <mask id="tour-spotlight-mask">
          <rect width="100%" height="100%" fill="#fff" />
          {rect && (
            <rect
              x={rect.x}
              y={rect.y}
              width={rect.width}
              height={rect.height}
              rx={8}
              fill="#000"
            />
          )}
        </mask>
      </defs>
      <rect
        className="tour-spotlight-dim"
        width="100%"
        height="100%"
        mask="url(#tour-spotlight-mask)"
      />
      {rect && (
        <rect
          className="tour-spotlight-ring"
          x={rect.x}
          y={rect.y}
          width={rect.width}
          height={rect.height}
          rx={8}
          fill="none"
        />
      )}
    </svg>
  );
}
