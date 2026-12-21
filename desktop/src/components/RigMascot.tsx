import type { ReactElement } from "react";
import mascotOriginalUrl from "../assets/mascot-original.png";

export interface RigMascotProps {
  readonly variant: "header" | "avatar" | "hero";
}

export function RigMascot({ variant }: RigMascotProps): ReactElement {
  const altText = variant === "hero" ? "Mascote my-harness" : "my-harness";

  return (
    <span className={`rig-avatar rig-avatar--${variant}`}>
      <img
        src={mascotOriginalUrl}
        alt={altText}
        className="rig-avatar-img"
        draggable={false}
      />
    </span>
  );
}
