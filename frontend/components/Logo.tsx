export interface LogoProps {
  className?: string;
}

export default function Logo({ className = "w-7 h-7" }: LogoProps) {
  return (
    <svg
      viewBox="0 0 40 40"
      fill="none"
      aria-hidden="true"
      focusable="false"
      className={className}
    >
      <g
        stroke="#E65C00"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeOpacity="0.65"
      >
        <line x1="13.5" y1="23" x2="13.5" y2="14.8" />
        <line x1="13.5" y1="23" x2="7.7" y2="17.2" />
        <line x1="13.5" y1="23" x2="5.3" y2="23" />
        <line x1="13.5" y1="23" x2="7.7" y2="28.8" />
        <line x1="13.5" y1="23" x2="13.5" y2="31.2" />
      </g>
      <path
        d="M 18.9 15.8 A 9 9 0 1 0 20.7 28.4 L 25.5 22 L 29.5 24.8 L 34.5 9.5"
        stroke="#E65C00"
        strokeWidth="2.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle
        cx="13.5"
        cy="23"
        r="2.4"
        fill="#FFB380"
        stroke="#E65C00"
        strokeWidth="2"
      />
      <circle
        cx="34.5"
        cy="9.5"
        r="2.4"
        fill="#FFB380"
        stroke="#E65C00"
        strokeWidth="2.2"
      />
    </svg>
  );
}
