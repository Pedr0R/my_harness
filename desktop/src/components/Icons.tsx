import type { ReactElement, ReactNode } from "react";

export interface IconProps {
  readonly size?: number;
  readonly className?: string;
}

interface SvgIconProps extends IconProps {
  readonly children: ReactNode;
}

function SvgIcon({ size = 14, className, children }: SvgIconProps): ReactElement {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className ? `ui-icon ${className}` : "ui-icon"}
    >
      {children}
    </svg>
  );
}

export function IconFolder(props: IconProps): ReactElement {
  return <SvgIcon {...props}><path d="M1.75 4.25A1.25 1.25 0 0 1 3 3h3.1l1.4 1.5H13A1.25 1.25 0 0 1 14.25 5.75v6A1.25 1.25 0 0 1 13 13H3A1.25 1.25 0 0 1 1.75 11.75Z" /></SvgIcon>;
}

export function IconFolderOpen(props: IconProps): ReactElement {
  return (
    <SvgIcon {...props}>
      <path d="M1.75 11.75V4.25A1.25 1.25 0 0 1 3 3h2.9l1.3 1.4H12.5A1.1 1.1 0 0 1 13.6 5.5v1" />
      <path d="M1.75 11.75 3.2 7.25A1 1 0 0 1 4.15 6.5h9.35a.85.85 0 0 1 .82 1.08l-1.15 4.4A1.25 1.25 0 0 1 11.96 13H3a1.25 1.25 0 0 1-1.25-1.25Z" />
    </SvgIcon>
  );
}

export function IconFile(props: IconProps): ReactElement {
  return (
    <SvgIcon {...props}>
      <path d="M4 2h5.2L13 5.8V13a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V3a1 1 0 0 1 1-1Z" />
      <path d="M9 2v4h4" />
    </SvgIcon>
  );
}

export function IconTerminal(props: IconProps): ReactElement {
  return (
    <SvgIcon {...props}>
      <polyline points="3 5 6.5 8 3 11" />
      <line x1="8" y1="11.5" x2="13.5" y2="11.5" />
    </SvgIcon>
  );
}

export function IconEdit(props: IconProps): ReactElement {
  return (
    <SvgIcon {...props}>
      <path d="M11.2 2.4a1.5 1.5 0 0 1 2.12 2.12L6 11.85 2.75 12.75l.9-3.25Z" />
      <path d="M9.8 3.8 11.9 5.9" />
    </SvgIcon>
  );
}

export function IconSearch(props: IconProps): ReactElement {
  return (
    <SvgIcon {...props}>
      <circle cx="7" cy="7" r="4.5" />
      <line x1="10.4" y1="10.4" x2="14" y2="14" />
    </SvgIcon>
  );
}

export function IconLayers(props: IconProps): ReactElement {
  return (
    <SvgIcon {...props}>
      <polygon points="8 2 14 5.5 8 9 2 5.5 8 2" />
      <polyline points="2 8.75 8 12.25 14 8.75" />
      <polyline points="2 11.75 8 14.75 14 11.75" />
    </SvgIcon>
  );
}

export function IconWrench(props: IconProps): ReactElement {
  return <SvgIcon {...props}><path d="M10.8 2.4a3.4 3.4 0 0 0-3.85 4.5L2.6 11.25a1.2 1.2 0 1 0 1.7 1.7L8.65 8.6a3.4 3.4 0 0 0 4.5-3.85l-2 2-1.9-1.9Z" /></SvgIcon>;
}

export function IconBolt(props: IconProps): ReactElement {
  return <SvgIcon {...props}><polygon points="9 1.75 3.25 8.75 7.75 8.75 7 14.25 12.75 7.25 8.25 7.25 9 1.75" /></SvgIcon>;
}

export function IconCheck(props: IconProps): ReactElement {
  return <SvgIcon {...props}><polyline points="3 8.5 6.5 12 13.25 4.5" /></SvgIcon>;
}

export function IconClose(props: IconProps): ReactElement {
  return (
    <SvgIcon {...props}>
      <line x1="4" y1="4" x2="12" y2="12" />
      <line x1="12" y1="4" x2="4" y2="12" />
    </SvgIcon>
  );
}

export function IconAlert(props: IconProps): ReactElement {
  return (
    <SvgIcon {...props}>
      <path d="M8 2.25 14.25 13.25H1.75Z" />
      <line x1="8" y1="6.25" x2="8" y2="9.25" />
      <circle cx="8" cy="11.35" r="0.65" fill="currentColor" stroke="none" />
    </SvgIcon>
  );
}

export function IconUndo(props: IconProps): ReactElement {
  return (
    <SvgIcon {...props}>
      <polyline points="5.5 3.5 2.25 6.5 5.5 9.5" />
      <path d="M2.5 6.5H9.5a3.5 3.5 0 0 1 0 7H6.5" />
    </SvgIcon>
  );
}

export function IconSend(props: IconProps): ReactElement {
  return (
    <SvgIcon {...props}>
      <path d="M14 2.25 7.25 9" />
      <polygon points="14 2.25 9.75 14 7.25 9 2.25 6.5 14 2.25" />
    </SvgIcon>
  );
}

export function IconStop(props: IconProps): ReactElement {
  return <SvgIcon {...props}><rect x="3.5" y="3.5" width="9" height="9" rx="1.5" /></SvgIcon>;
}

export function IconRefresh(props: IconProps): ReactElement {
  return (
    <SvgIcon {...props}>
      <path d="M13.5 8a5.5 5.5 0 1 1-1.45-3.75" />
      <polyline points="13.5 2.5 13.5 5.75 10.25 5.75" />
    </SvgIcon>
  );
}

export function IconMenu(props: IconProps): ReactElement {
  return (
    <SvgIcon {...props}>
      <line x1="2.5" y1="4.25" x2="13.5" y2="4.25" />
      <line x1="2.5" y1="8" x2="13.5" y2="8" />
      <line x1="2.5" y1="11.75" x2="13.5" y2="11.75" />
    </SvgIcon>
  );
}

export function IconPanelRight(props: IconProps): ReactElement {
  return (
    <SvgIcon {...props}>
      <rect x="2" y="2.5" width="12" height="11" rx="1.5" />
      <line x1="10" y1="2.5" x2="10" y2="13.5" />
    </SvgIcon>
  );
}

export function IconShield(props: IconProps): ReactElement {
  return <SvgIcon {...props}><path d="M8 1.75 13.25 4v4c0 3.1-2.2 5.4-5.25 6.25C4.95 13.4 2.75 11.1 2.75 8V4Z" /></SvgIcon>;
}

export function IconChevronRight(props: IconProps): ReactElement {
  return <SvgIcon {...props}><polyline points="6 3.5 10.5 8 6 12.5" /></SvgIcon>;
}

export function IconChevronDown(props: IconProps): ReactElement {
  return <SvgIcon {...props}><polyline points="3.5 6 8 10.5 12.5 6" /></SvgIcon>;
}

export function IconUser(props: IconProps): ReactElement {
  return (
    <SvgIcon {...props}>
      <circle cx="8" cy="5.25" r="2.75" />
      <path d="M3 13.5a5 5 0 0 1 10 0" />
    </SvgIcon>
  );
}

export function IconPlus(props: IconProps): ReactElement {
  return (
    <SvgIcon {...props}>
      <line x1="8" y1="3" x2="8" y2="13" />
      <line x1="3" y1="8" x2="13" y2="8" />
    </SvgIcon>
  );
}

export function IconArrowRight(props: IconProps): ReactElement {
  return (
    <SvgIcon {...props}>
      <line x1="3" y1="8" x2="13" y2="8" />
      <polyline points="9 4 13 8 9 12" />
    </SvgIcon>
  );
}
