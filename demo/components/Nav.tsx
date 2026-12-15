"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const links = [
  { href: "/", label: "Home" },
  { href: "/task-01", label: "Task 01 · Classification" },
  { href: "/task-02", label: "Task 02 · Regression" },
  { href: "/task-03", label: "Task 03 · Churn" },
  { href: "/task-04", label: "Task 04 · NLP" },
];

export default function Nav() {
  const pathname = usePathname();
  return (
    <header className="site-header">
      <div className="inner">
        <Link href="/" className="brand">
          Datheon <span>ML Studio</span>
        </Link>
        <nav className="nav" aria-label="Main navigation">
          {links.map((link) => (
            <Link
              key={link.href}
              href={link.href}
              aria-current={pathname === link.href ? "page" : undefined}
            >
              {link.label}
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}
