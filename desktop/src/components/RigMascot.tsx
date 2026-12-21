import type { ReactElement } from "react";

export interface RigMascotProps {
  readonly variant: "compact" | "hero";
}

export function RigMascot({ variant }: RigMascotProps): ReactElement {
  const ariaLabel = variant === "hero" ? "Mascote Rig do myhns" : "Mascote Rig";

  return (
    <svg
      className={`rig-svg rig-svg--${variant}`}
      viewBox="0 0 22 10"
      shapeRendering="crispEdges"
      role="img"
      aria-label={ariaLabel}
    >
      <rect className="rig-antenna" x="10" y="1" width="2" height="1" />
      <g className="rig-chassis">
        <rect x="4" y="3" width="2" height="1" />
        <rect x="6" y="2" width="10" height="2" />
        <rect x="16" y="3" width="2" height="1" />
        <rect x="3" y="4" width="3" height="2" />
        <rect x="8" y="4" width="2" height="1" />
        <rect x="12" y="4" width="2" height="1" />
        <rect x="16" y="4" width="3" height="2" />
        <rect x="4" y="6" width="14" height="2" />
        <rect x="4" y="8" width="2" height="1" />
        <rect x="6" y="8" width="2" height="2" />
        <rect x="14" y="8" width="2" height="2" />
        <rect x="16" y="8" width="2" height="1" />
      </g>
    </svg>
  );
}
